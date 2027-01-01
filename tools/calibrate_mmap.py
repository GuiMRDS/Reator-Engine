"""Calibrate the Simulator against llama.cpp with mmap (docs/PLANO-fase-1-5.md, Part 1.3).

    uv run python tools/calibrate_mmap.py \
        --trace D:/reator-engine-data/traces/qwen3-30b-q4km-20.rtrace \
        --measured docs/data/calculo/2026-12-11-qwen3-30b-q4km-mmap.json \
        --mmap docs/data/disco/2026-12-14-mmap-qwen3-30b-q4km.json \
        [--compute docs/data/calculo/<clean compute, Q4_K_M>.json] \
        --out docs/data/calibracao/2026-12-14-mmap-q4km.json

Simulates llama.cpp's mmap path (whole file through an LRU page cache the size of the RAM
that was free when 282.6 ms/token was measured, minus the process's own buffers) on the
Q4_K_M Trace, and reports the simulated read stall per token. Two starts: "warm" replays
the 20 prompts one after another through one cache; "cold" starts every prompt from an
empty cache and keeps its first 127 decode tokens, like the measured run (one prompt, 127
tokens, right after loading). With a clean compute time
it also reports simulated = compute + stall against the measured time, and the gap. The
page cache size is swept around the estimate, since the free RAM was read once.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

from reator_engine.sim import simulate_page_cache

sys.path.insert(0, str(Path(__file__).parent))
from simulate import prompt_runs

PROCESS_GB = 0.5  # KV cache (-c 2048, ~0.2 GB) + compute buffers: an estimate


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--trace", type=Path, required=True)
    ap.add_argument("--measured", type=Path, required=True)
    ap.add_argument("--mmap", type=Path, required=True, help="tools/mmap_bench.py JSON")
    ap.add_argument("--procs", type=int, default=6, help="mmap_bench row = llama.cpp threads")
    ap.add_argument("--compute", type=Path, help="JSON with the clean compute_ms_per_token")
    ap.add_argument("--compute-ms", type=float, help="clean compute, ms/token, Q4_K_M")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    meas = json.loads(a.measured.read_text(encoding="utf-8"))
    run0 = meas["runs"][0]
    measured_ms = run0["decode_ms_per_token"]
    free_gb = run0["free_ram_gb_before"]
    bench = json.loads(a.mmap.read_text(encoding="utf-8"))
    row = next(r for r in bench["results"] if r["processes"] == a.procs)
    bw = row["mb_per_s_all"] * 1e6

    compute_ms = a.compute_ms
    if a.compute:
        compute_ms = json.loads(a.compute.read_text(encoding="utf-8"))["compute_ms_per_token"]

    meta, runs = prompt_runs(a.trace)
    eb = [int(b) for b in meta["expert_bytes"]]
    L = len(eb)
    n_dec = int(run0["decode_tokens"])
    cold = [type(r)(r.task, r.prefill, r.decode[:n_dec], r.decode_weights[:n_dec]) for r in runs]

    def sim(prompts, cache_gb):
        return simulate_page_cache(
            prompts,
            n_experts=int(meta["n_experts"]),
            expert_bytes=eb,
            trunk_bytes=int(meta["trunk_bytes"]),
            cache_bytes=int(cache_gb * 2**30),
            bandwidth_bps=bw,
            compute_s_per_layer=(compute_ms or 0.0) / 1e3 / L,
        )

    out_rows = []
    for start, delta in [(st, d) for st in ("warm", "cold") for d in (-1.0, 0.0, 1.0)]:
        cache_gb = free_gb - PROCESS_GB + delta
        if start == "warm":
            m = sim(runs, cache_gb)
        else:  # every prompt alone, from an empty cache; summed over prompts
            m = sim([cold[0]], cache_gb)
            for r in cold[1:]:
                mi = sim([r], cache_gb)
                for f in ("tokens", "accesses", "hits", "misses", "bytes_demand"):
                    setattr(m, f, getattr(m, f) + getattr(mi, f))
                for f in ("stall_s", "wall_s", "used_read_s"):
                    setattr(m, f, getattr(m, f) + getattr(mi, f))
        s = m.summary()
        stall_ms = s["stall_seconds_per_token"] * 1e3
        r = {
            "start": start,
            "page_cache_gb": cache_gb,
            "hit_rate": s["hit_rate"],
            "read_mb_per_token": s["bytes_per_token"] / 1e6,
            "stall_ms_per_token": stall_ms,
            "implied_compute_ms": measured_ms - stall_ms,
        }
        if compute_ms is not None:
            simulated = compute_ms + stall_ms
            r["simulated_ms_per_token"] = simulated
            r["gap"] = simulated / measured_ms - 1
        out_rows.append(r)
        print(
            f"{start} cache {cache_gb:.1f} GB: acerto {r['hit_rate']:.3f}, "
            f"{r['read_mb_per_token']:.0f} MB/token, espera {stall_ms:.1f} ms/token"
            + (
                f", simulado {r['simulated_ms_per_token']:.1f} vs {measured_ms} ms "
                f"({r['gap']:+.1%})"
                if compute_ms is not None
                else ""
            )
        )
    res = {
        "measured_ms_per_token": measured_ms,
        "measured_free_ram_gb": free_gb,
        "process_gb_assumed": PROCESS_GB,
        "mmap_mb_per_s": bw / 1e6,
        "mmap_processes": a.procs,
        "clean_compute_ms_per_token": compute_ms,
        "trace": a.trace.name,
        "note": "the measured run used one fixed prompt, the Trace has 20 other prompts",
        "rows": out_rows,
        "command": "uv run python " + " ".join(sys.argv),
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
