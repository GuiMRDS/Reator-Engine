# Roadmap

Each phase ends with a written result. The next phase's prompt is written from it, not before.

## Phase 1 — Study, Traces and simulator (current)

**Question:** does a co-activation graph predict the next Experts well enough to beat LRU and static policies, at budgets that fit this machine?

Deliverables:

1. **Study notes** (`docs/study/`): how kimi-k3-in-c streams weights and caches Experts; routing details of the candidate models (Experts per layer, top-k, shared Experts, Expert size, quantization formats available).
2. **Target model choice** (ADR): an MoE larger than 15.4 GB RAM that fits the 1 TB NVMe and whose router we can record (candidates to evaluate: Qwen3-30B-A3B, Qwen3-235B-A22B, gpt-oss-120b, DeepSeek-V2-Lite, OLMoE, Mixtral). Start with a small one to build the tools, then validate on a big one.
3. **Trace recorder**: (layer, token, chosen Experts, router scores) from real incremental decoding, with the prompt's task type. Format documented; Traces outside git.
4. **Simulator**: replays Traces against LRU, LFU, static-by-frequency, graph-based prefetch (layer → layer, token → token), and Belady; for budgets from ~4 to ~14 GB. Reports hit rate, bytes read per token, and estimated disk stall per token using the measured NVMe throughput.
5. **Results** (`docs/phase1-results.md`): numbers, charts, and a go / no-go for the graph, with what Phase 2 should build.

Also measure: NVMe read throughput for Expert-sized reads (buffered vs. unbuffered, queue depth), and how much prediction accuracy changes per task type (feeds Phase 3).

## Phase 2 — Cache and prefetch in the engine

The engine itself: load the target model's weights from disk under a memory budget, Expert cache, and the prefetch policy Phase 1 chose. Output identical with and without prefetch. Prompt written after Phase 1.

## Phase 3 — Knowledge profiles

Per task type, the set of Experts to warm before the first token; detect or receive the task type; measure first-token latency and early hit rate with and without warming.

## Phase 4 — Integration with the Reator

The Engine becomes a new Runtime in Reator LLM Local: a `RuntimeProvider` (process-per-model, like llama.cpp), an OpenAI-compatible local API so the Teste de modelo and the Gateway work, and its memory/hit metrics on the Desempenho tab. Follows the Reator's invariants and gets its own ADR there.
