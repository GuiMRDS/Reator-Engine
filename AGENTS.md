# AGENTS.md — Reator Engine

Our own inference engine that runs **large MoE models with little memory**. Most of an MoE's weights are routed **Experts**, and a token only uses a few of them. The engine keeps the hot ones in memory and, using a **Grafo de coativação** (which Experts tend to fire together, across layers and across tokens), predicts and **pre-loads from disk** the blocks the next steps will need, so the disk read overlaps the compute instead of stalling it.

Inspired by [kimi-k3-in-c](https://github.com/FareedKhan-dev/kimi-k3-in-c) (FareedKhan-dev, Apache-2.0): a C99 CPU engine that streams Kimi K3 (2.78 T params, 896 Experts/layer, top-16) from NVMe in ~8 GB of RAM. Code copied or adapted from it keeps its license header and goes in `NOTICE`.

Read before changing things:

- `docs/ROADMAP.md` — the four phases, what each one must deliver and the question it answers.
- `docs/README.md` — every ADR with its decision in one line. A change that touches a decision starts by reading its ADR.
- `GLOSSARY.md` — domain words. Name things with them (Expert, Bloco, Trace, Grafo de coativação, Pré-carregamento, Perfil de conhecimento…).

## Status

**Phase 1 — study, Traces and simulator.** No engine code yet. Phase 1 decides, with data, whether the graph beats simpler policies; Phase 2 (cache + prefetch in the engine) is only specified after its results are written in `docs/phase1-results.md`.

## What we already know (from kimi-k3-in-c's README)

- Its routed-Expert **LRU cache hit rate is ~0 %** in steady-state decode: Kimi K3 is trained to use Experts evenly ("Quantile Balancing"), which defeats recency. On a replayed Trace, LRU stayed flat at 36 % from 8 to 64 GB while Belady (the offline oracle) reached 62 % at 64 GB. The gap between LRU and Belady is the room a predictor can win; this is the hypothesis Phase 1 tests.
- It does **not** predict Experts: it only prefetches the next dense layer (L+1). Expert reads are for the current token's top-k, fetched in parallel in disk-offset order.
- Trunk (attention + dense + shared Experts) is pinned largest-first, the rest streams through a 2-slot ring; LRU is useless there because the walk is a fixed cycle.
- Reads use `O_DIRECT` + `pread` on aligned windows, not mmap; Experts stay MXFP4 and the matmul reads the packed nibbles directly.

## Reference machine

The numbers we report are measured here; anything else is labelled.

- AMD Ryzen 5 5600GT, 6 cores / 12 threads (AVX2 + FMA, no AVX-512).
- **15.4 GB RAM** — the budget is the point: models must be bigger than this.
- AMD Radeon RX 7600 (8 GB VRAM, no CUDA; Vulkan/ROCm-on-Windows are open questions) + Radeon iGPU.
- Disks: NVMe 1 TB (X15 Lite) for models and Traces; SATA SSD 240 GB. Kimi K3 (1.56 TB) does not fit: target models are MoEs of roughly 20–250 GB.
- Windows 11. Toolchain found: `uv`, `gcc` from old `C:\MinGW` (prefer MSYS2 MinGW-w64 or clang; check the version before relying on it). `python.exe` on PATH is the Windows Store stub: run Python through `uv`.

## Invariants

- **Decisions come from measurements.** A claim about hit rate, bytes read or speed carries the Trace, the model, the budget and the command that produced it. No policy moves into the engine without beating LRU and the static baselines in the simulator.
- **The simulator is honest**: Traces are recorded from real decoding (not full-prefix recompute, which overstates reuse), training and evaluation Traces are separate prompts, and Belady is always shown as the ceiling.
- **Pre-loading never changes the output.** Prediction only decides *what is read early*; the router still decides what runs. A missed prediction costs time, never correctness. Tests compare logits with and without prefetch.
- **Model files are read-only.** The engine and tools never write to a checkpoint; repacked layouts are new files in their own folder.
- **Memory budget is a hard limit**, passed explicitly; the engine fails clearly instead of swapping.

## Language

- Everything the user reads is **Brazilian Portuguese**: README, GLOSSARY, reports, CLI messages.
- Code, comments, identifiers, commit messages, ADRs and design docs are in **English**.

## Workflow

- Git, default branch `main`, remote `origin` = github.com/GuiMRDS/Reator-Engine (private). One branch per change → commits → PR. The user decides commits, pushes and merges; ask when they haven't said.
- Commit messages: `type(scope): summary` (`feat`, `fix`, `perf`, `docs`, `chore`, `exp`) with a body that says why.
- A decision that is hard to reverse (model format, language, cache layout, graph representation) gets an ADR in `docs/adr/` (next number) and a line in `docs/README.md`; new domain words go to `GLOSSARY.md`.
- Experiments live in `experiments/<date>-<name>/` with the command, the config and the result; big Traces stay out of git.

## Related

- **Reator LLM Local** (`D:\Projetos\Repositorios\IA\LLM-Local`) — the panel this engine will plug into in Phase 4, as a new **Runtime** behind its `RuntimeProvider` seam (`packages/core/src/provider.ts`). Its llama.cpp Provider (ADR-0014 there) is the closest model: process-per-model, started through `CommandRunner.spawn`. Read its `AGENTS.md` invariants before Phase 4: the Engine must fit them, not bend them.
