"""Sweep policies x budgets x folds over a Trace and write one CSV row per run.

    uv run python tools/simulate.py TRACE.rtrace --disk docs/data/disco/X-nvme.json \
        --compute docs/data/calculo/X.json --out docs/data/simulacoes/X.csv

Policies (comma-separated, --policies):
    lru | belady | belady-bypass | pop | pop50 | oracle
    graph:<links>:k<K>[:norm][:w]         links = next, skip, token, joined by '+'
    profile:<links>:k<K>[...]             graph + task profile from the prompt's label
    profile-detect:<links>:k<K>[...]      graph + task profile detected from the prefill
  Phase 1.5 cache policies (docs/PLANO-fase-1-5.md):
    lfu-decay:h<H> | lfu-decay:tune       H = half-life in tokens (tune: 8, 32, 128)
    arc
    per-layer:<fixed|prop>:<lru|lfu>
    cycle
    graph-evict:w<W> | graph-evict:tune   W = weight of the training frequency (0.1, 0.2, 0.4)
    graph-cycle:w<W> | graph-cycle:tune
    preload:t<THETA>[:queued] | preload:k<K>[:queued]   Part 3, on per-layer:prop:lfu
  A ':tune' policy picks its parameter by simulating a quarter of the fold's training
  prompts (same budget, disk and compute) and is then measured on the test prompts.
Folds: 5, split by prompt, stratified by task (prompt i of a task goes to fold i % 5).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from reator_engine.cache_policies import (
    ARC,
    ConfidentPreload,
    CycleAware,
    GraphEvict,
    LFUDecay,
    PerLayer,
)
from reator_engine.policies import LRU, Belady, Graph, GraphProfile, OracleNext, Policy, Popularity
from reator_engine.sim import CostModel, PromptRun, simulate
from reator_engine.trace import PHASE_DECODE, PHASE_PREFILL, read_trace

DEFAULT_POLICIES = (
    "lru,belady,belady-bypass,pop,pop50,oracle,"
    "graph:next:k4,graph:next:k8,graph:next:k16,graph:next:k32,"
    "graph:skip:k8,graph:token:k8,graph:next:k8:norm,graph:next:k8:w,"
    "graph:next+token:k8,graph:next+skip+token:k8,"
    "profile:next:k8,profile-detect:next:k8"
)


TUNE_GRID = {
    "lfu-decay": ["h8", "h32", "h128"],
    "graph-evict": ["w0.1", "w0.2", "w0.4"],
    "graph-cycle": ["w0.1", "w0.2", "w0.4"],
}


def candidates(spec: str) -> list[str]:
    """The specs a ':tune' policy chooses from (just the spec itself otherwise)."""
    head, _, rest = spec.partition(":")
    if rest == "tune":
        return [f"{head}:{v}" for v in TUNE_GRID[head]]
    return [spec]


def make_policy(spec: str) -> Policy:
    parts = spec.split(":")
    head = parts[0]
    if head == "lfu-decay":
        return LFUDecay(float(parts[1][1:]))
    if head == "arc":
        return ARC()
    if head == "per-layer":
        return PerLayer(split=parts[1], inner=parts[2])
    if head == "preload":
        rule, strict = parts[1], "queued" not in parts
        if rule[0] == "t":
            return ConfidentPreload(theta=float(rule[1:]), strict=strict)
        return ConfidentPreload(k=int(rule[1:]), strict=strict)
    if head == "cycle":
        return CycleAware()
    if head in ("graph-evict", "graph-cycle"):
        return GraphEvict(w=float(parts[1][1:]), cycle=head == "graph-cycle")
    if head == "lru":
        return LRU()
    if head == "belady":
        return Belady()
    if head == "belady-bypass":
        return Belady(bypass=True)
    if head == "pop":
        return Popularity(1.0)
    if head == "pop50":
        return Popularity(0.5)
    if head == "oracle":
        return OracleNext()
    if head in ("graph", "profile", "profile-detect"):
        links = parts[1].split("+")
        k = int(next(p for p in parts[2:] if p.startswith("k"))[1:])
        kw = dict(k=k, links=links, normalized="norm" in parts, weighted="w" in parts)
        if head == "graph":
            return Graph(**kw)
        return GraphProfile(**kw, detect=head == "profile-detect")
    raise ValueError(f"unknown policy {spec!r}")


def prompt_runs(path: Path) -> tuple[dict, list[PromptRun]]:
    t = read_trace(path)
    runs = []
    for p, sl in sorted(t.prompt_slices().items()):
        ph = t.phase[sl]
        ex, w = t.experts[sl], t.weights[sl]
        runs.append(
            PromptRun(
                task=t.task_of(p),
                prefill=ex[ph == PHASE_PREFILL].copy(),
                decode=ex[ph == PHASE_DECODE].copy(),
                decode_weights=w[ph == PHASE_DECODE].copy(),
            )
        )
    return t.meta, runs


def fold_of(meta: dict, n_folds: int) -> list[int]:
    seen: dict[str, int] = {}
    out = []
    for p in meta["prompts"]:
        i = seen.get(p["task"], 0)
        seen[p["task"]] = i + 1
        out.append(i % n_folds)
    return out


@dataclass(frozen=True)
class Job:
    trace: str
    policy: str
    budget_pct: float
    fold: int
    n_folds: int
    bandwidth_bps: float
    compute_s_per_layer: float
    disk: str
    pattern: str
    compute_scale: float
    prefetch_area: float
    reset_per_prompt: bool


def job_key(job: Job) -> tuple:
    return (job.policy, job.budget_pct, job.fold, job.compute_scale)


_CACHE: dict[str, tuple[dict, list[PromptRun]]] = {}
_FITTED: dict[tuple, ConfidentPreload] = {}  # (trace, fold) -> a fitted Part 3 policy


def run_job(job: Job) -> dict | None:
    if job.trace not in _CACHE:
        _CACHE[job.trace] = prompt_runs(Path(job.trace))
    meta, runs = _CACHE[job.trace]
    folds = fold_of(meta, job.n_folds)
    present = list(range(len(runs)))  # prompt_slices order == prompt index order
    train = [runs[i] for i in present if folds[i] != job.fold]
    test = [runs[i] for i in present if folds[i] == job.fold]
    if not test or not train:
        return None  # a Trace with fewer prompts per task than folds
    eb = [int(b) for b in meta["expert_bytes"]]
    n_e = int(meta["n_experts"])
    routed = sum(eb) * n_e
    budget = int(routed * job.budget_pct / 100)
    cost = CostModel(job.bandwidth_bps, job.compute_s_per_layer * job.compute_scale, job.disk)

    def run(spec: str, prompts: list[PromptRun]):
        pol = make_policy(spec)
        key = (job.trace, job.n_folds, job.fold)
        if isinstance(pol, ConfidentPreload) and key in _FITTED:
            pol.adopt_fit(_FITTED[key])
        else:
            pol.fit(train, len(eb), n_e)
            if isinstance(pol, ConfidentPreload):
                _FITTED[key] = pol
        m = simulate(
            prompts,
            pol,
            n_experts=n_e,
            expert_bytes=eb,
            budget_bytes=budget,
            cost=cost,
            prefetch_area_fraction=job.prefetch_area,
            reset_per_prompt=job.reset_per_prompt,
        )
        return pol, m

    specs = candidates(job.policy)
    chosen = specs[0]
    if len(specs) > 1:  # tuned on training prompts only, never on the test fold
        seen: dict[str, int] = {}
        tune = []
        for r in train:
            i = seen.get(r.task, 0)
            seen[r.task] = i + 1
            if i % 4 == 0:
                tune.append(r)
        chosen = min(specs, key=lambda sp: run(sp, tune)[1].summary()["seconds_per_token"])
    pol, m = run(chosen, test)
    row = {
        "model": meta["model"]["name"],
        "trace": Path(job.trace).name,
        "fold": job.fold,
        "policy": job.policy,
        "policy_name": pol.name,
        "tuned_spec": chosen,
        "budget_pct": job.budget_pct,
        "budget_gb": budget / 1e9,
        "trunk_gb": meta.get("trunk_bytes", 0) / 1e9,
        "disk": job.disk,
        "pattern": job.pattern,
        "bandwidth_mbps": job.bandwidth_bps / 1e6,
        "compute_ms_per_token": job.compute_s_per_layer * job.compute_scale * len(eb) * 1e3,
        "compute_scale": job.compute_scale,
        "prefetch_area": job.prefetch_area,
        "reset_per_prompt": job.reset_per_prompt,
        "test_prompts": len(test),
    }
    row.update(m.summary())
    if isinstance(pol, GraphProfile) and pol.detect:
        row["detected_last"] = pol.last_detected
    return row


def bandwidth_from(disk_json: Path, pattern: str, qd: int) -> tuple[str, float]:
    d = json.loads(disk_json.read_text(encoding="utf-8"))
    for r in d["results"]:
        if r["pattern"] == pattern and r["queue_depth"] == qd:
            return d["disk_label"], r["mb_per_s"] * 1e6
    raise SystemExit(f"{disk_json}: no {pattern} result at queue depth {qd}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("trace", type=Path)
    ap.add_argument("--disk", type=Path, help="disk_bench.py JSON")
    ap.add_argument(
        "--mmap",
        type=Path,
        help="mmap_bench.py JSON: reads at the page-fault speed of 6 processes (Phase 1.5)",
    )
    ap.add_argument("--pattern", default="gguf", choices=["gguf", "contiguous"])
    ap.add_argument("--qd", type=int, default=8, help="queue depth whose bandwidth to use")
    ap.add_argument("--assume-disk", help="LABEL:MBPS for a disk this machine lacks (assumption)")
    ap.add_argument("--compute", type=Path, help="JSON with compute_ms_per_token")
    ap.add_argument("--compute-ms-per-token", type=float)
    ap.add_argument("--compute-scales", default="1")
    ap.add_argument("--budgets", default="5,10,15,20,30,40,50")
    ap.add_argument("--policies", default=DEFAULT_POLICIES)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--prefetch-area", type=float, default=0.0)
    ap.add_argument("--reset-per-prompt", action="store_true")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    if a.mmap:
        d = json.loads(a.mmap.read_text(encoding="utf-8"))
        r = next(r for r in d["results"] if r["processes"] == 6)
        where = "sata" if d.get("scratch") else "nvme"
        disk, bw = f"mmap-{where}", r["mb_per_s_all"] * 1e6
    elif a.assume_disk:
        label, mbps = a.assume_disk.split(":")
        disk, bw = f"{label} (suposição)", float(mbps) * 1e6
    elif a.disk:
        disk, bw = bandwidth_from(a.disk, a.pattern, a.qd)
    else:
        ap.error("--disk, --mmap or --assume-disk")
    if a.compute:
        ms = json.loads(a.compute.read_text(encoding="utf-8"))["compute_ms_per_token"]
    elif a.compute_ms_per_token:
        ms = a.compute_ms_per_token
    else:
        ap.error("--compute or --compute-ms-per-token")
    meta = read_trace(a.trace).meta
    per_layer = ms / 1e3 / int(meta["n_layers"])

    jobs = [
        Job(
            str(a.trace), pol, float(b), f, a.folds, bw, per_layer, disk, a.pattern,
            float(sc), a.prefetch_area, a.reset_per_prompt,
        )
        for pol in a.policies.split(",")
        for b in a.budgets.split(",")
        for sc in a.compute_scales.split(",")
        for f in range(a.folds)
    ]  # fmt: skip
    a.out.parent.mkdir(parents=True, exist_ok=True)
    # Each finished job is appended to a partial file, so a run that is stopped (or a
    # machine that is switched off) resumes where it was instead of starting over.
    partial = a.out.with_suffix(".partial.jsonl")
    rows: list[dict] = []
    done: set[tuple] = set()
    if partial.exists():
        for line in partial.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                done.add(tuple(rec["job"]))
                if rec["row"] is not None:
                    rows.append(rec["row"])
        print(f"Retomando: {len(done)} simulações já feitas.", flush=True)
    todo = [j for j in jobs if job_key(j) not in done]
    with ProcessPoolExecutor(max_workers=a.jobs) as ex, partial.open("a", encoding="utf-8") as pf:
        for i, (job, row) in enumerate(
            zip(todo, ex.map(run_job, todo, chunksize=1), strict=True), 1
        ):
            pf.write(json.dumps({"job": list(job_key(job)), "row": row}) + "\n")
            pf.flush()
            if row is not None:
                rows.append(row)
            n = len(done) + i
            if n % 10 == 0 or i == len(todo):
                print(f"{n}/{len(jobs)} simulações", flush=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with a.out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    cmd = a.out.with_suffix(".command.txt")
    cmd.write_text("uv run python " + " ".join(sys.argv) + "\n", encoding="utf-8")
    partial.unlink()
    print(f"{len(rows)} linhas em {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
