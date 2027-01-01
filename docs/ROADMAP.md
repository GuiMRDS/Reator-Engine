# Roadmap

Each phase ends with a written result. The next phase's prompt is written from it, not before.

## Phase 1 — Study, Traces and simulator (done: `docs/RESULTADOS-fase-1.md`, ADR 0001)

**Question:** does an expert link graph (Grafo de ligações) predict the next Experts well enough to cut disk reads, compared with LRU and static policies, at budgets that fit this machine?

Decisions and pull requests: `docs/PLANO-fase-1.md`. Design: `docs/ARCHITECTURE.md`. Deliverables:

1. `docs/ESTUDO-kimi-k3-in-c.md` — how kimi-k3-in-c reads weights, why its LRU barely helps, trunk vs. Expert time per token, what is reusable.
2. Trace recorder on llama.cpp, `.rtrace` format and reader, validated on OLMoE.
3. Traces of OLMoE-1B-7B, Qwen3-30B-A3B and Qwen3.6-35B-A3B over 200 labelled prompts.
4. Simulator with five policies, measured disk and compute costs.
5. `docs/RESULTADOS-fase-1.md`, ADR `docs/adr/0001-grafo-de-ligacoes.md`, and a recommended base for Phase 2.

## Phase 1.5 — What stays in memory (done: `docs/RESULTADOS-fase-1.md`, ADR 0002)

**Question:** does a realizable cache (eviction) policy, possibly driven by the link graph, beat LRU by enough to be the base of the engine? Simulator only, with the Traces already recorded. Plan and fixed criterion: `docs/PLANO-fase-1-5.md`.

**Answer:** no. None of the 19 policies passes. Direct batched reads promise more than any policy, but only for models far larger than RAM.

## Phase 2 — Cache and prefetch in the engine

CPU-only engine: load the target model's weights from disk under a memory budget, Expert cache, and the policy Phase 1 chose. Output identical with and without prefetch. Prompt written after Phase 1.

**After Phase 1.5 (proposed, ADR 0002):** starts with a prototype of an own Expert reader for llama.cpp, measured against mmap with a stop rule. Waits for the user to choose the target model.

## Phase 3 — Knowledge profiles

Per task type, the set of Experts to warm before the first token; detect or receive the task type; measure first-token latency and early hit rate with and without warming.

## Phase 4 — Integration with the Reator

The Engine becomes a new Runtime in Reator LLM Local: a `RuntimeProvider` (process-per-model, like llama.cpp), an OpenAI-compatible local API so the Teste de modelo and the Gateway work, and its memory/hit metrics on the Desempenho tab. Follows the Reator's invariants and gets its own ADR there.
