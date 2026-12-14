# ADR 0001 — The link graph as a pre-load predictor: not the core of the engine

Status: accepted (2026-12-14)

## Context

Phase 1 asked whether pre-loading Experts predicted by a Grafo de ligações (link graph) cuts disk reads or hides them behind compute enough to justify the engine. The criterion was fixed in `docs/PLANO-fase-1.md`. On Qwen3-30B-A3B, reading from NVMe, compared with LRU at the same budget, the best graph had to deliver either:

- ≥ 20 % fewer bytes per token, or
- ≥ 30 % of read time hidden behind compute,

with a margin above 2σ across 5 folds split by prompt.

Data: `docs/RESULTADOS-fase-1.md`, `docs/data/simulacoes/` (3,150 simulations on the Q3_K_S Trace, 200 prompts).

## Decision

Pre-loading with the link graph is **not** the core of the engine.

- It passes the letter of the criterion only on NVMe, through hidden read time (35–41 %), and never through bytes. It always reads 25–70 % more than LRU.
- The real speed-up is +7 % to +21 %, and only at budgets of 5–20 %. It shrinks to almost nothing when compute is 2–4× faster. It is negative on SATA (down to −10 %) and on HD (down to −15 %).
- Belady, cache only with no pre-load, beats the best graph in every scenario: +40 % to +55 % on SATA and HD.

The open room is in **what stays in memory**. Phase 1.5 (`docs/PLANO-fase-1-5.md`) tests realizable eviction policies, including the graph deciding eviction, in the simulator, before Phase 2 is specified. The graph may come back as a confidence-gated pre-load on top of the chosen cache, but only if Phase 1.5 shows it does not hurt slow disks.

## Consequences

- Phase 2 is not specified yet; it waits for the Phase 1.5 result and its ADR.
- The proposed Phase 2 base (a llama.cpp fork, reusing kimi-k3-in-c's read design) is recorded in RESULTADOS but decided only in the Phase 1.5 ADR.
- The simulator gains a generic eviction interface, an mmap calibration mode and a clean compute cost. The Phase 1 numbers stay valid as they are, and are labelled with their upper-bound compute.
