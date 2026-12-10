// moe-trace: record which routed Experts the router picks, per MoE layer, per token.
//
// Runs a GGUF model on the CPU through libllama (pinned commit in LLAMA_CPP_COMMIT) and
// appends one .rtrace row per token (docs/TRACE-FORMAT.md). The header is written
// beforehand by tools/record_traces.py; this program only appends rows, so the two agree
// on the format by construction.
//
// Capture: the backend scheduler's eval callback sees every named graph node. In
// llama.cpp's build_moe_ffn, the router's choice is "ffn_moe_topk-<il>" (I32,
// [k, n_tokens]) and the mixing weights are the last of "ffn_moe_weights",
// "_softmax", "_norm", "_scaled" (same layer). ffn_moe_topk is a VIEW of the full
// argsort: reading it as a flat block returns the whole permutation (every Expert,
// evenly), so every read here honours the tensor's strides.
//
// Progress: after each prompt, a JSON line goes to <out>.done with the file offset where
// that prompt's rows end; record_traces.py truncates to the last one to resume.

#include "ggml-backend.h"
#include "ggml.h"
#include "llama.h"

#include <chrono>
#include <clocale>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace {

enum WeightRank { W_NONE = -1, W_RAW = 0, W_SOFTMAX = 1, W_NORM = 2, W_SCALED = 3 };

struct LayerCapture {
    std::vector<int32_t> experts;  // committed, [token][k]
    std::vector<float> weights;    // committed, [token][k]
    std::vector<float> pending_w;  // weights of the current ubatch, best rank so far
    int pending_rank = W_NONE;
    std::vector<float> probs;      // committed router probabilities, [token][n_expert]
};

struct Capture {
    int top_k = 0;
    int n_expert = 0;
    bool want_probs = false;
    std::map<int, int> slot_of_il;  // model layer -> row layer index
    std::vector<LayerCapture> layers;
    std::string error;

    void reset() {
        for (auto & l : layers) {
            l.experts.clear();
            l.weights.clear();
            l.pending_w.clear();
            l.pending_rank = W_NONE;
            l.probs.clear();
        }
    }
    void flush(LayerCapture & l) {
        if (l.pending_rank != W_NONE) {
            l.weights.insert(l.weights.end(), l.pending_w.begin(), l.pending_w.end());
        }
        l.pending_w.clear();
        l.pending_rank = W_NONE;
    }
    void flush_all() {
        for (auto & l : layers) flush(l);
    }
};

// Copy a tensor's elements in logical order (ne0 fastest), honouring its strides and
// wherever its buffer lives.
template <typename T> std::vector<T> read_strided(const ggml_tensor * t) {
    const int64_t n = ggml_nelements(t);
    std::vector<T> out;
    out.reserve((size_t) n);
    const bool host = t->buffer == nullptr || ggml_backend_buffer_is_host(t->buffer);
    std::vector<uint8_t> staged;
    const uint8_t * base = (const uint8_t *) t->data;
    if (!host) {
        staged.resize(ggml_nbytes(t));
        ggml_backend_tensor_get(t, staged.data(), 0, staged.size());
        base = staged.data();
    }
    for (int64_t i3 = 0; i3 < t->ne[3]; i3++)
        for (int64_t i2 = 0; i2 < t->ne[2]; i2++)
            for (int64_t i1 = 0; i1 < t->ne[1]; i1++)
                for (int64_t i0 = 0; i0 < t->ne[0]; i0++) {
                    const size_t off = i3 * t->nb[3] + i2 * t->nb[2] + i1 * t->nb[1] + i0 * t->nb[0];
                    T v;
                    std::memcpy(&v, base + off, sizeof v);
                    out.push_back(v);
                }
    return out;
}

// "ffn_moe_topk-17" -> ("ffn_moe_topk", 17); false when there is no layer suffix.
bool split_name(const char * full, std::string & name, int & il) {
    const char * dash = std::strrchr(full, '-');
    if (!dash || !dash[1]) return false;
    char * end = nullptr;
    const long v = std::strtol(dash + 1, &end, 10);
    if (*end) return false;
    name.assign(full, dash - full);
    il = (int) v;
    return true;
}

int weight_rank(const std::string & n) {
    if (n == "ffn_moe_weights") return W_RAW;
    if (n == "ffn_moe_weights_softmax") return W_SOFTMAX;
    if (n == "ffn_moe_weights_norm") return W_NORM;
    if (n == "ffn_moe_weights_scaled") return W_SCALED;
    return W_NONE;
}

bool eval_cb(struct ggml_tensor * t, bool ask, void * ud) {
    auto * cap = (Capture *) ud;
    std::string name;
    int il = -1;
    if (!split_name(t->name, name, il)) return false;
    const bool topk = name == "ffn_moe_topk";
    const int rank = weight_rank(name);
    const bool probs = cap->want_probs && name == "ffn_moe_probs";
    if (!topk && rank == W_NONE && !probs) return false;
    auto it = cap->slot_of_il.find(il);
    if (it == cap->slot_of_il.end()) return false;
    if (ask) return true;

    LayerCapture & l = cap->layers[it->second];
    if (topk) {
        if (t->type != GGML_TYPE_I32 || t->ne[0] != cap->top_k) {
            cap->error = std::string("unexpected shape/type for ") + t->name;
            return true;
        }
        cap->flush(l);  // the previous ubatch's weights are final now
        auto v = read_strided<int32_t>(t);
        l.experts.insert(l.experts.end(), v.begin(), v.end());
    } else if (rank != W_NONE) {
        if (t->type != GGML_TYPE_F32 || ggml_nelements(t) % cap->top_k) {
            cap->error = std::string("unexpected shape/type for ") + t->name;
            return true;
        }
        if (rank >= l.pending_rank) {
            l.pending_w = read_strided<float>(t);
            l.pending_rank = rank;
        }
    } else if (probs) {
        auto v = read_strided<float>(t);
        l.probs.insert(l.probs.end(), v.begin(), v.end());
    }
    return true;
}

struct Args {
    std::string model, prompts, out, probs_out;
    std::vector<int> moe_layers, only;
    int top_k = 0, n_expert = 0, threads = 6, ctx = 4096, max_new = 256, ngl = 0;
    float temp = 0.0f;
    uint32_t seed = 1234;
};

std::vector<int> parse_ints(const std::string & s) {
    std::vector<int> v;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) v.push_back(std::atoi(item.c_str()));
    }
    return v;
}

[[noreturn]] void usage() {
    std::fprintf(stderr,
        "usage: moe-trace -m model.gguf --prompts formatted.jsonl --out trace.rtrace\n"
        "                 --moe-layers 0,1,.. --top-k K --n-expert E\n"
        "                 [--max-new 256] [--temp 0] [--seed N] [--threads 6] [--ctx 4096]\n"
        "                 [--only 0,3,7] [--probs-out probs.f32] [--ngl 0]\n"
        "The .rtrace header must already exist (tools/record_traces.py writes it).\n");
    std::exit(2);
}

Args parse(int argc, char ** argv) {
    Args a;
    for (int i = 1; i < argc; i++) {
        std::string k = argv[i];
        auto val = [&]() -> std::string {
            if (i + 1 >= argc) usage();
            return argv[++i];
        };
        if (k == "-m") a.model = val();
        else if (k == "--prompts") a.prompts = val();
        else if (k == "--out") a.out = val();
        else if (k == "--probs-out") a.probs_out = val();
        else if (k == "--moe-layers") a.moe_layers = parse_ints(val());
        else if (k == "--only") a.only = parse_ints(val());
        else if (k == "--top-k") a.top_k = std::atoi(val().c_str());
        else if (k == "--n-expert") a.n_expert = std::atoi(val().c_str());
        else if (k == "--max-new") a.max_new = std::atoi(val().c_str());
        else if (k == "--temp") a.temp = (float) std::atof(val().c_str());
        else if (k == "--seed") a.seed = (uint32_t) std::strtoul(val().c_str(), nullptr, 10);
        else if (k == "--threads") a.threads = std::atoi(val().c_str());
        else if (k == "--ngl") a.ngl = std::atoi(val().c_str());
        else if (k == "--ctx") a.ctx = std::atoi(val().c_str());
        else usage();
    }
    if (a.model.empty() || a.prompts.empty() || a.out.empty() || a.moe_layers.empty() ||
        a.top_k <= 0 || a.n_expert <= 0) {
        usage();
    }
    return a;
}

// Minimal reader for the lines record_traces.py writes: {"index": N, "text": "..."}.
// The text is JSON-escaped; only the escapes json.dumps(ensure_ascii=True) emits appear.
bool parse_prompt_line(const std::string & line, int & index, std::string & text) {
    auto ip = line.find("\"index\":");
    auto tp = line.find("\"text\":");
    if (ip == std::string::npos || tp == std::string::npos) return false;
    index = std::atoi(line.c_str() + ip + 8);
    size_t i = line.find('"', tp + 7);
    if (i == std::string::npos) return false;
    text.clear();
    for (i++; i < line.size(); i++) {
        char c = line[i];
        if (c == '"') return true;
        if (c != '\\') { text.push_back(c); continue; }
        if (++i >= line.size()) return false;
        char e = line[i];
        switch (e) {
            case 'n': text.push_back('\n'); break;
            case 't': text.push_back('\t'); break;
            case 'r': text.push_back('\r'); break;
            case 'b': text.push_back('\b'); break;
            case 'f': text.push_back('\f'); break;
            case '/': case '\\': case '"': text.push_back(e); break;
            case 'u': {
                if (i + 4 >= line.size()) return false;
                unsigned cp = (unsigned) std::strtoul(line.substr(i + 1, 4).c_str(), nullptr, 16);
                i += 4;
                if (cp >= 0xD800 && cp <= 0xDBFF && i + 6 < line.size() && line[i + 1] == '\\' &&
                    line[i + 2] == 'u') {
                    unsigned lo = (unsigned) std::strtoul(line.substr(i + 3, 4).c_str(), nullptr, 16);
                    cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                    i += 6;
                }
                if (cp < 0x80) text.push_back((char) cp);
                else if (cp < 0x800) { text.push_back((char) (0xC0 | (cp >> 6))); text.push_back((char) (0x80 | (cp & 0x3F))); }
                else if (cp < 0x10000) { text.push_back((char) (0xE0 | (cp >> 12))); text.push_back((char) (0x80 | ((cp >> 6) & 0x3F))); text.push_back((char) (0x80 | (cp & 0x3F))); }
                else { text.push_back((char) (0xF0 | (cp >> 18))); text.push_back((char) (0x80 | ((cp >> 12) & 0x3F))); text.push_back((char) (0x80 | ((cp >> 6) & 0x3F))); text.push_back((char) (0x80 | (cp & 0x3F))); }
                break;
            }
            default: return false;
        }
    }
    return false;
}

std::string json_escape(const std::string & s) {
    std::string o;
    for (unsigned char c : s) {
        switch (c) {
            case '"': o += "\\\""; break;
            case '\\': o += "\\\\"; break;
            case '\n': o += "\\n"; break;
            case '\r': o += "\\r"; break;
            case '\t': o += "\\t"; break;
            default:
                if (c < 0x20) { char b[8]; std::snprintf(b, sizeof b, "\\u%04x", c); o += b; }
                else o.push_back((char) c);
        }
    }
    return o;
}

// One .rtrace row: prompt u32 | pos u32 | token u32 | phase u8 | pad 3 | experts u16[L][k] | weights f32[L][k]
void write_row(std::FILE * f, uint32_t prompt, uint32_t pos, uint32_t token, uint8_t phase,
               const Capture & cap, size_t t) {
    const int L = (int) cap.layers.size(), k = cap.top_k;
    std::vector<uint8_t> row(16 + (size_t) L * k * 6, 0);
    std::memcpy(&row[0], &prompt, 4);
    std::memcpy(&row[4], &pos, 4);
    std::memcpy(&row[8], &token, 4);
    row[12] = phase;
    uint8_t * ex = &row[16];
    uint8_t * wt = &row[16 + (size_t) L * k * 2];
    for (int l = 0; l < L; l++) {
        for (int j = 0; j < k; j++) {
            const uint16_t e = (uint16_t) cap.layers[l].experts[t * k + j];
            const float w = cap.layers[l].weights[t * k + j];
            std::memcpy(ex + ((size_t) l * k + j) * 2, &e, 2);
            std::memcpy(wt + ((size_t) l * k + j) * 4, &w, 4);
        }
    }
    std::fwrite(row.data(), 1, row.size(), f);
}

}  // namespace

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");
    const Args a = parse(argc, argv);

    Capture cap;
    cap.top_k = a.top_k;
    cap.n_expert = a.n_expert;
    cap.want_probs = !a.probs_out.empty();
    for (size_t i = 0; i < a.moe_layers.size(); i++) cap.slot_of_il[a.moe_layers[i]] = (int) i;
    cap.layers.resize(a.moe_layers.size());

    std::FILE * out = std::fopen(a.out.c_str(), "ab");
    if (!out) { std::fprintf(stderr, "moe-trace: cannot open %s\n", a.out.c_str()); return 1; }
    std::FILE * done = std::fopen((a.out + ".done").c_str(), "ab");
    std::FILE * probs_f = cap.want_probs ? std::fopen(a.probs_out.c_str(), "ab") : nullptr;

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = a.ngl;  // 0 = CPU only (decision 1); >0 only to record faster
    llama_model * model = llama_model_load_from_file(a.model.c_str(), mp);
    if (!model) { std::fprintf(stderr, "moe-trace: cannot load %s\n", a.model.c_str()); return 1; }
    const llama_vocab * vocab = llama_model_get_vocab(model);

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = (uint32_t) a.ctx;
    cp.n_batch = (uint32_t) a.ctx;
    cp.n_ubatch = (uint32_t) a.ctx;  // a whole prompt in one ubatch
    cp.n_threads = a.threads;
    cp.n_threads_batch = a.threads;
    cp.cb_eval = eval_cb;
    cp.cb_eval_user_data = &cap;
    cp.no_perf = true;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) { std::fprintf(stderr, "moe-trace: cannot create context\n"); return 1; }

    llama_sampler * smpl = llama_sampler_chain_init(llama_sampler_chain_default_params());
    if (a.temp <= 0.0f) {
        llama_sampler_chain_add(smpl, llama_sampler_init_greedy());
    } else {
        llama_sampler_chain_add(smpl, llama_sampler_init_temp(a.temp));
        llama_sampler_chain_add(smpl, llama_sampler_init_dist(a.seed));
    }
    llama_batch_ext * batch = llama_batch_ext_init(ctx);

    std::ifstream pin(a.prompts);
    std::string line;
    int rc = 0;
    while (std::getline(pin, line)) {
        int index = -1;
        std::string text;
        if (line.empty()) continue;
        if (!parse_prompt_line(line, index, text)) {
            std::fprintf(stderr, "moe-trace: bad prompt line: %.80s\n", line.c_str());
            rc = 1;
            break;
        }
        if (!a.only.empty()) {
            bool keep = false;
            for (int o : a.only) keep |= o == index;
            if (!keep) continue;
        }
        const auto t0 = std::chrono::steady_clock::now();
        llama_memory_clear(llama_get_memory(ctx), true);
        llama_sampler_reset(smpl);

        const int n = -llama_tokenize(vocab, text.c_str(), (int32_t) text.size(), nullptr, 0, true, true);
        std::vector<llama_token> toks(n);
        llama_tokenize(vocab, text.c_str(), (int32_t) text.size(), toks.data(), n, true, true);
        if (n + a.max_new > a.ctx) {
            std::fprintf(stderr, "moe-trace: prompt %d has %d tokens, too long for --ctx\n", index, n);
            rc = 1;
            break;
        }

        // prefill
        cap.reset();
        llama_batch_ext_clear(batch);
        for (int i = 0; i < n; i++) {
            const int32_t idx = llama_batch_ext_add_token(batch, 0, toks[i]);
            const llama_pos pos = i;
            llama_batch_ext_set_pos(batch, idx, &pos);
        }
        // Every prefill token is an output: otherwise llama.cpp keeps only the
        // output rows (inp_out_ids) before the last layer's FFN, and that layer's
        // router would run for the final token alone. Sampling (-1) still reads
        // the last token's logits.
        for (int i = 0; i < n; i++) llama_batch_ext_set_output_logits(batch, i, true);
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) { rc = 1; break; }
        cap.flush_all();
        if (!cap.error.empty()) { std::fprintf(stderr, "moe-trace: %s\n", cap.error.c_str()); rc = 1; break; }
        for (auto & l : cap.layers) {
            if (l.experts.size() != (size_t) n * a.top_k || l.weights.size() != (size_t) n * a.top_k) {
                std::fprintf(stderr, "moe-trace: prompt %d: a layer captured %zu experts / %zu weights for %d tokens\n",
                             index, l.experts.size(), l.weights.size(), n);
                rc = 1;
            }
        }
        if (rc) break;
        for (int i = 0; i < n; i++) write_row(out, (uint32_t) index, (uint32_t) i, (uint32_t) toks[i], 0, cap, (size_t) i);
        if (probs_f) for (auto & l : cap.layers) std::fwrite(l.probs.data(), sizeof(float), l.probs.size(), probs_f);

        // decode, one token per step
        std::string gen;
        int n_gen = 0;
        const char * stop = "length";
        llama_pos pos = n;
        for (int step = 0; step < a.max_new; step++) {
            const llama_token tok = llama_sampler_sample(smpl, ctx, -1);
            if (llama_vocab_is_eog(vocab, tok)) { stop = "eog"; break; }
            char buf[256];
            const int m = llama_token_to_piece(vocab, tok, buf, sizeof buf, 0, true);
            if (m > 0) gen.append(buf, m);
            n_gen++;

            cap.reset();
            llama_batch_ext_clear(batch);
            const int32_t idx = llama_batch_ext_add_token(batch, 0, tok);
            llama_batch_ext_set_pos(batch, idx, &pos);
            llama_batch_ext_set_output_logits(batch, idx, true);
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) { rc = 1; break; }
            cap.flush_all();
            if (!cap.error.empty()) { std::fprintf(stderr, "moe-trace: %s\n", cap.error.c_str()); rc = 1; break; }
            for (auto & l : cap.layers) {
                if (l.experts.size() != (size_t) a.top_k || l.weights.size() != (size_t) a.top_k) {
                    std::fprintf(stderr, "moe-trace: decode step captured %zu experts\n", l.experts.size());
                    rc = 1;
                }
            }
            if (rc) break;
            write_row(out, (uint32_t) index, (uint32_t) pos, (uint32_t) tok, 1, cap, 0);
            if (probs_f) for (auto & l : cap.layers) std::fwrite(l.probs.data(), sizeof(float), l.probs.size(), probs_f);
            pos++;
        }
        if (rc) break;
        std::fflush(out);
        if (probs_f) std::fflush(probs_f);
        const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
#ifdef _WIN32
        const long long end = (long long) _ftelli64(out);
#else
        const long long end = (long long) ftello(out);
#endif
        std::fprintf(done,
                     "{\"prompt\": %d, \"end\": %lld, \"n_prompt\": %d, \"n_gen\": %d, \"stop\": \"%s\", "
                     "\"seconds\": %.3f, \"text\": \"%s\"}\n",
                     index, end, n, n_gen, stop, secs, json_escape(gen).c_str());
        std::fflush(done);
        std::fprintf(stderr, "moe-trace: prompt %d: %d prompt + %d generated tokens in %.1f s\n", index, n, n_gen, secs);
    }

    llama_batch_ext_free(batch);
    llama_sampler_free(smpl);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    std::fclose(out);
    std::fclose(done);
    if (probs_f) std::fclose(probs_f);
    return rc;
}
