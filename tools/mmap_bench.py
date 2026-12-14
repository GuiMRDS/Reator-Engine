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

--scratch FILE --like X.gguf tests another disk (the SATA, which cannot hold the model): it
writes a temporary file with unbuffered writes (so none of it sits in the system cache),
maps it, touches Expert-sized ranges with X's sizes at random aligned places, and deletes it.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import mmap
import os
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
GB = 1 << 30


def write_unbuffered(path: Path, size: int) -> None:
    """Fill `path` with random bytes, bypassing the Windows file cache."""
    from ctypes import wintypes

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateFileW.restype = wintypes.HANDLE
    k32.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
                                ctypes.c_void_p, wintypes.DWORD, wintypes.DWORD,
                                wintypes.HANDLE]  # fmt: skip
    k32.WriteFile.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD,
                              ctypes.POINTER(wintypes.DWORD), ctypes.c_void_p]  # fmt: skip
    k32.VirtualAlloc.restype = ctypes.c_void_p
    k32.VirtualAlloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t, wintypes.DWORD,
                                 wintypes.DWORD]  # fmt: skip
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    chunk = 64 << 20
    h = k32.CreateFileW(str(path), 0x40000000, 0, None, 2, 0x20000000 | 0x80000000, None)
    if h in (None, wintypes.HANDLE(-1).value):
        raise OSError(ctypes.get_last_error(), f"cannot create {path}")
    buf = k32.VirtualAlloc(None, chunk, 0x3000, 0x04)
    ctypes.memmove(buf, os.urandom(chunk), chunk)
    done = wintypes.DWORD(0)
    try:
        for _ in range(size // chunk):
            if not k32.WriteFile(h, buf, chunk, ctypes.byref(done), None):
                raise OSError(ctypes.get_last_error(), "WriteFile")
    finally:
        k32.CloseHandle(h)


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
    ap.add_argument("--gguf", type=Path, required=True, help="model (or, with --scratch, sizes)")
    ap.add_argument("--scratch", type=Path, help="temporary file on another disk to test")
    ap.add_argument("--scratch-gb", type=float, default=4.0)
    ap.add_argument("--experts", type=int, default=600, help="Experts per process count")
    ap.add_argument("--procs", default="1,6")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    lay = read_layout(a.gguf)
    rng = random.Random(a.seed)
    used: set[tuple[int, int]] = set()
    target = a.gguf
    size = 0
    if a.scratch:
        size = int(a.scratch_gb * GB)
        write_unbuffered(a.scratch, size)
        target = a.scratch

    def draw(n: int) -> list[list[tuple[int, int]]]:
        jobs = []
        while len(jobs) < n:
            layer = rng.choice(lay.moe_layers)
            e = rng.randrange(lay.n_experts)
            if (layer, e) in used:
                continue
            used.add((layer, e))
            parts = [p.range_of(e) for p in lay.parts[layer]]
            if a.scratch:  # same sizes, random aligned places in the scratch file
                parts = [(rng.randrange(0, (size - n) // PAGE) * PAGE, n) for _, n in parts]
            jobs.append(parts)
        return jobs

    results = []
    for procs in [int(x) for x in a.procs.split(",")]:
        jobs = draw(a.experts)
        chunks = [jobs[i::procs] for i in range(procs)]
        free = psutil.virtual_memory().available
        t0 = time.perf_counter()
        with ProcessPoolExecutor(max_workers=procs) as ex:
            per = [x for part in ex.map(touch, [(str(target), c) for c in chunks]) for x in part]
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
    if a.scratch:
        a.scratch.unlink()
    res = {
        "file": a.gguf.name,
        "scratch": str(a.scratch) if a.scratch else None,
        "file_bytes": size or a.gguf.stat().st_size,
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
