# Architecture — Phase 1

Phase 1 builds no engine. It builds the measuring chain that decides whether the engine's central idea, the **Grafo de ligações** (expert link graph), is worth building. Decisions behind this design are in `docs/PLANO-fase-1.md`; the final verdict will be ADR 0001.

```
 prompts (docs/data/prompts/*.jsonl)
        │
        ▼
 tools/moe-trace  ── C++ on libllama (pinned llama.cpp commit), CPU only
        │            eval callback reads ffn_moe_topk-<L> / ffn_moe_weights-<L>
        ▼            per decoded token
 *.rtrace  (D:\reator-engine-data\traces\, hashes in docs/data/traces/)
        │
        ▼
 reator_engine.trace  ── reader (numpy memmap) → experts[T,L,k], weights[T,L,k], meta
        │
        ├──► reator_engine.policies  ── LRU · Belady · popularity · graph (L→L+1, L→L+2,
        │                               token→token, normalized) · graph + task profile
        ▼
 reator_engine.sim  ── replays decode tokens against a policy, a cache budget and a cost
        │              model (measured disk + measured compute)
        ▼
 docs/data/simulacoes/*.csv  ──► tools/report.py ──► PNG + tables in docs/RESULTADOS-fase-1.md
```

Side measurements, each a script whose output and command land in `docs/data/`:

- `tools/disk_bench.py` — reads real expert byte ranges of a GGUF, unbuffered
  (`FILE_FLAG_NO_BUFFERING`), queue depth 1..32, on the NVMe (`D:`) and the SATA SSD (`C:`,
  4 GB temporary file).
- `llama-bench` on Qwen3-30B-A3B **Q3_K_S** (fits in RAM), CPU only: compute time per token.
- llama.cpp with mmap on Qwen3-30B-A3B **Q4_K_M**, CPU only: the real tokens/s of today, the
  anchor the simulator's estimates are compared with.

## Modules

| Module | Responsibility | Interface |
|---|---|---|
| `tools/moe-trace/` | Run a GGUF model greedily over the prompts and record the router's choice per layer per token. | CLI: model, prompts, output path, `--resume`. Writes `.rtrace`. |
| `reator_engine.trace` | Read and write `.rtrace` (format in `docs/TRACE-FORMAT.md`). | `read_trace(path) -> Trace` |
| `reator_engine.gguf_sizes` | Bytes of each expert per layer (gate + up + down) from a GGUF header. | `expert_bytes(path) -> list[int]` |
| `reator_engine.policies` | One class per policy; all see the same events. | `fit(train_traces)`, `on_prompt_start(task)`, `on_layer(token, layer, chosen) -> prefetch list` |
| `reator_engine.sim` | Cache state, disk queue, time per layer, metrics. | `simulate(trace, policy, budget, cost_model) -> Metrics` |
| `tools/simulate.py` | Sweep: models × budgets × policies × folds → CSV. | CLI |
| `tools/report.py` | CSV → charts and markdown tables. No number is typed by hand. | CLI |

## Simulation model

- **Unit**: a routed Expert `(layer, index)` with its real bytes from the GGUF. Trunk and shared Experts are pinned and outside the budget; the report shows each budget in GB and whether trunk + budget fits ~15 GB.
- **Budgets**: 5, 10, 15, 20, 30, 40 and 50 % of the routed Experts.
- **Events**: prefill rows move the cache and the clock but metrics count decode tokens only. At each layer the router's set is requested (hits are free; a late hit waits for a pre-load already being read; a miss issues a demand read), then the policy names its pre-loads, which overlap that layer's compute.
- **Disk queue**: demand reads go before queued pre-loads; a started read is never interrupted. A pre-load has a deadline, the step where its target layer runs: one still queued after it is cancelled and frees its slot, and one still queued when its Expert is requested becomes a plain miss. Pre-load bytes count when the read starts.
- **Cost of a read**: 3 reads per Expert (gate, up and down live in three separate GGUF tensors); a variant assumes Experts repacked contiguously (1 read).
- **Time**: per layer, compute (measured, swept 0.5×–2×) overlaps the disk queue (measured bandwidth and latency per queue depth). Useless prefetches occupy the disk too.
- **Prefetch space**: prefetched Experts take room in the same budget from the moment they are queued and enter as most recent; a slot being read cannot be evicted. A variant reserves 5 % of the budget as a prefetch area.
- **Hidden read fraction** = 1 − stall ÷ (time of the reads the decode used). It is negative when pre-loads delay demand reads more than they hide.
- **Metrics**: hit rate, bytes read per token, estimated time per token, share of read time hidden behind compute, prefetch precision and coverage, wasted bytes.

## Evaluation

- 5-fold cross-validation split by prompt and stratified by task; policies learn on 4 folds and are measured on the 5th. Results are mean ± standard deviation across folds; that deviation is the "variation between runs" of the decision criterion.
- Extra: train on one task, test on another.
- Robustness: 20 % of prompts also recorded at temperature 0.7.

## Testing layers

- **Unit (CI)**: trace round-trip and corruption; each policy on hand-made Traces with known answers; Belady never below LRU; time model on toy cases.
- **Cross-check**: our LRU equals kimi-k3-in-c's `tools/sim_cache.py` on its converted fixture (only as a check; that fixture is batched recompute and never enters a result).
- **Capture validation** (manual, recorded in `docs/data/`): on OLMoE, recorded Experts are the top-k of the captured `ffn_moe_probs`; weights match the model's normalization; generated text equals `llama-cli`'s; the distribution is not "every Expert exactly k times".
