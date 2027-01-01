# Docs

- `ROADMAP.md` — the four phases and what each one delivers.
- `PLANO-fase-1.md` — the 21 decisions of Phase 1, the decision criterion and the pull requests.
- `RESULTADOS-fase-1.md` — Phase 1 and Phase 1.5 results: graph pre-load is modest and fragile, and no cache policy passes the criterion (pt-BR).
- `PLANO-fase-1-5.md` — Phase 1.5: cache (eviction) policies in the simulator, with the criterion fixed before data (pt-BR).
- `ESTUDO-kimi-k3-in-c.md` — study of kimi-k3-in-c: what it reads per token, why its LRU fails, what we reuse (pt-BR).
- `ARCHITECTURE.md` — the Phase 1 measuring chain: recorder → Trace → reader → simulator → report.
- `TRACE-FORMAT.md` — the `.rtrace` binary format, version 1.
- `data/` — every measurement behind a number in the docs, with the command that produced it.
- `adr/` — decisions that are hard to reverse, one file each (`NNNN-short-name.md`: Context, Decision, Consequences).

## ADRs

- [0001](adr/0001-grafo-de-ligacoes.md) — The link graph as a pre-load predictor is not the core of the engine; Phase 1.5 tests what stays in memory.
- [0002](adr/0002-politica-de-cache-e-leitor.md) — *Proposed.* No prediction policy at the core; an own Expert reader for llama.cpp is the Phase 2 candidate, prototype first.
