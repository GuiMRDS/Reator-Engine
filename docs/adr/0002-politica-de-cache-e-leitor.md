# ADR 0002 — No prediction policy at the core; an own Expert reader is the Phase 2 candidate

Status: proposed (2027-01-01), waits for the user's review

## Context

Phase 1.5 asked whether a realizable cache policy, with or without the Grafo de ligações (link graph), beats LRU by enough to be the base of the engine. The criterion was fixed in `docs/PLANO-fase-1-5.md` before any data. It needs one policy with, among other conditions, a gain of at least 15 % on NVMe in two budgets out of 5, 10, 15, 20 and 30 %.

Data: `docs/RESULTADOS-fase-1.md` (section "Resultados da Fase 1.5"), `docs/data/simulacoes/fase-1-5/`.

- None of the 19 policies passes. All but ARC reach 15 % at the 5 % budget only.
- The best cache, `per-layer:prop:lfu`, gains 26.1 % at the 5 % budget and 5.4 % to 2.1 % from 10 % to 30 %. It was never worse than LRU in the 63 scenarios of the criterion.
- The graph deciding eviction loses to LRU from the 20 % budget up. Confidence-gated pre-load adds at most 1.7 points on NVMe and hurts SATA and HD whenever it acts often.
- The best predictor finds 53 % of the next token's Experts; repeating the previous token finds 47 %.
- Exploratory, outside the criterion: with the same LRU, direct batched reads save 45.5 %, 37.2 % and 32.8 % of the time per token over mmap at budgets of 5, 10 and 15 % on NVMe, and 5.9 % at 50 %. These are simulated times with measured bandwidths.

## Decision

1. The engine is **not** built around prediction. The link graph and Expert pre-load leave the initial design, for eviction and for reading.
2. If the engine has an Expert cache, its policy is `per-layer:prop:lfu`: a byte budget per layer set from training miss curves, and LFU with decay inside the layer.
3. The main Phase 2 candidate is an **own Expert reader for llama.cpp**: unbuffered reads, one batch per layer sorted by file offset.
4. That reader starts as a prototype with a stop rule, measured against mmap on a model whose Experts are far larger than RAM. No engine is written before that measurement.

## Consequences

- The gain depends on the target model. Qwen3-30B Q4_K_M on the reference machine spends about 25 of 185 ms per token reading, so the reader can save at most about 13 % there.
- Phase 2 needs a target model and a stop rule from the user before its plan is approved.
- The proportional budget needs a miss curve per layer, so the engine has to record one per model or fall back to equal shares. Equal shares lost up to 2.6 % to LRU on Qwen3.6-35B, on NVMe.
- Aggressive pre-load (Phase 1: +13 % at the 10 % budget on NVMe, down to −10 % on SATA) can come back only as an NVMe option measured on top of the new reader.
