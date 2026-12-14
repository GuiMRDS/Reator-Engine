"""Measure how fast Experts come in through mmap page faults (Phase 1.5 calibration).

    uv run python tools/mmap_bench.py --gguf D:/reator-engine-data/models/X.gguf \
        --out docs/data/disco/2026-12-14-mmap-qwen3-30b-q4km.json

llama.cpp maps the model file and lets Windows fault pages in as the matmul touches them.
This tool does the same: it maps the GGUF read-only and touches one byte per 4 KiB page of
the 3 tensors (gate, up, down) of random Experts, in 1 process or in N processes at once
(llama.cpp's threads fault concurrently). It reports the throughput and the time per
Expert. Experts are drawn at random from a file larger than the free RAM, so most are cold.
An Expert that comes back in under 0.2 ms was already cached; those are counted and left
out of the cold numbers.
"""

from __future__ import annotations

import argparse
import json
import mmap
import random
import statistics
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import psutil

from reator_engine.gguf_sizes import read_layout

PAGE = 4096
WARM_S = 0.0002


def touch(args: tuple[str, list[list[tuple[int, int]]]]) -> list[tuple[int, float]]:
    """Touch every page of each Expert's ranges; return (bytes, seconds) per Expert."""
    path, jobs = args
    out = []
    with open(path, "rb") as f:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        buf = np.frombuffer(mm, dtype=np.uint8)
        acc = 0
        for parts in jobs:
            t0 = time.perf_counter()
            n = 0
            for off, ln in parts:
                acc += int(buf[off : off + ln : PAGE].sum())
                n += ln
            out.append((n, time.perf_counter() - t0))
        del buf
        mm.close()
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--gguf", type=Path, required=True)
    ap.add_argument("--experts", type=int, default=600, help="Experts per process count")
    ap.add_argument("--procs", default="1,6")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    lay = read_layout(a.gguf)
    rng = random.Random(a.seed)
    used: set[tuple[int, int]] = set()

    def draw(n: int) -> list[list[tuple[int, int]]]:
        jobs = []
        while len(jobs) < n:
            layer = rng.choice(lay.moe_layers)
            e = rng.randrange(lay.n_experts)
            if (layer, e) in used:
                continue
            used.add((layer, e))
            jobs.append([p.range_of(e) for p in lay.parts[layer]])
        return jobs

    results = []
    for procs in [int(x) for x in a.procs.split(",")]:
        jobs = draw(a.experts)
        chunks = [jobs[i::procs] for i in range(procs)]
        free = psutil.virtual_memory().available
        t0 = time.perf_counter()
        with ProcessPoolExecutor(max_workers=procs) as ex:
            per = [x for part in ex.map(touch, [(str(a.gguf), c) for c in chunks]) for x in part]
        wall = time.perf_counter() - t0
        cold = [(n, s) for n, s in per if s >= WARM_S]
        cold_bytes = sum(n for n, _ in cold)
        r = {
            "processes": procs,
            "experts": len(per),
            "warm_experts": len(per) - len(cold),
            "bytes": sum(n for n, _ in per),
            "seconds": wall,
            "mb_per_s_all": sum(n for n, _ in per) / wall / 1e6,
            "expert_ms_cold_mean": statistics.fmean(s for _, s in cold) * 1e3 if cold else None,
            "expert_ms_cold_p50": statistics.median(s for _, s in cold) * 1e3 if cold else None,
            "mb_per_s_cold_one_process": cold_bytes / sum(s for _, s in cold) / 1e6
            if cold
            else None,
            "free_ram_gb_before": free / 2**30,
        }
        results.append(r)
        print(
            f"{procs} processo(s): {r['mb_per_s_all']:.0f} MB/s no total, "
            f"{r['expert_ms_cold_mean'] or 0:.2f} ms por Expert frio, "
            f"{r['warm_experts']} já em cache"
        )
    res = {
        "file": a.gguf.name,
        "file_bytes": a.gguf.stat().st_size,
        "method": "mmap read-only, one byte touched per 4 KiB page of the 3 tensors per Expert",
        "results": results,
        "command": "uv run python " + " ".join(sys.argv),
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
