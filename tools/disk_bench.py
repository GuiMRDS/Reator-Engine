"""Measure how fast this machine reads Experts from disk (decisions 10, 14, 18).

    uv run python tools/disk_bench.py --gguf D:/reator-engine-data/models/X.gguf --label nvme
    uv run python tools/disk_bench.py --scratch C:/reator-bench.tmp --like X.gguf --label sata

Reads bypass the Windows file cache (FILE_FLAG_NO_BUFFERING), so they measure the disk,
not RAM. Two patterns, at queue depths 1..32 (one thread per outstanding read):

  gguf        an Expert as the GGUF stores it: 3 reads (gate, up, down) at their real
              offsets, each widened to 4 KiB alignment;
  contiguous  an Expert repacked as one block: 1 read of the same total size.

--gguf reads random Experts of a real model file. --scratch writes a temporary file
(default 4 GB) on the disk to test, reads the same sizes from it, and deletes it; it
refuses to start with less than 5 GB free on that disk.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import platform
import random
import shutil
import statistics
import sys
import threading
import time
from ctypes import wintypes
from datetime import UTC, datetime
from pathlib import Path

from reator_engine.gguf_sizes import read_layout

ALIGN = 4096
GB = 1 << 30

if sys.platform != "win32":  # pragma: no cover - the reference machine is Windows
    raise SystemExit("disk_bench.py uses Windows unbuffered I/O")

k32 = ctypes.WinDLL("kernel32", use_last_error=True)
GENERIC_READ = 0x80000000
FILE_SHARE_READ = 0x1
OPEN_EXISTING = 3
FILE_FLAG_NO_BUFFERING = 0x20000000
MEM_COMMIT_RESERVE = 0x3000
PAGE_READWRITE = 0x04
MEM_RELEASE = 0x8000


class OVERLAPPED(ctypes.Structure):
    _fields_ = [
        ("Internal", ctypes.c_void_p),
        ("InternalHigh", ctypes.c_void_p),
        ("Offset", wintypes.DWORD),
        ("OffsetHigh", wintypes.DWORD),
        ("hEvent", wintypes.HANDLE),
    ]


k32.CreateFileW.restype = wintypes.HANDLE
k32.CreateFileW.argtypes = [
    wintypes.LPCWSTR,
    wintypes.DWORD,
    wintypes.DWORD,
    ctypes.c_void_p,
    wintypes.DWORD,
    wintypes.DWORD,
    wintypes.HANDLE,
]
k32.ReadFile.argtypes = [
    wintypes.HANDLE,
    ctypes.c_void_p,
    wintypes.DWORD,
    ctypes.POINTER(wintypes.DWORD),
    ctypes.POINTER(OVERLAPPED),
]
k32.VirtualAlloc.restype = ctypes.c_void_p
k32.VirtualAlloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t, wintypes.DWORD, wintypes.DWORD]
k32.VirtualFree.argtypes = [ctypes.c_void_p, ctypes.c_size_t, wintypes.DWORD]
k32.CloseHandle.argtypes = [wintypes.HANDLE]


class UnbufferedFile:
    def __init__(self, path: Path) -> None:
        h = k32.CreateFileW(
            str(path),
            GENERIC_READ,
            FILE_SHARE_READ,
            None,
            OPEN_EXISTING,
            FILE_FLAG_NO_BUFFERING,
            None,
        )
        if h in (None, wintypes.HANDLE(-1).value):
            raise OSError(ctypes.get_last_error(), f"cannot open {path} unbuffered")
        self.h = h

    def read(self, buf: int, offset: int, length: int) -> int:
        """Aligned read of `length` bytes at `offset` into `buf` (page-aligned)."""
        ov = OVERLAPPED(0, 0, offset & 0xFFFFFFFF, offset >> 32, None)
        got = wintypes.DWORD(0)
        if not k32.ReadFile(self.h, buf, length, ctypes.byref(got), ctypes.byref(ov)):
            raise OSError(ctypes.get_last_error(), f"ReadFile at {offset}")
        return got.value

    def close(self) -> None:
        k32.CloseHandle(self.h)


def widen(offset: int, length: int) -> tuple[int, int]:
    lo = offset // ALIGN * ALIGN
    hi = (offset + length + ALIGN - 1) // ALIGN * ALIGN
    return lo, hi - lo


def run_pattern(path: Path, jobs: list[list[tuple[int, int]]], depth: int) -> dict:
    """Each job is one Expert = a list of (offset, length) reads done in sequence by one
    worker; `depth` workers run at once."""
    lock = threading.Lock()
    queue = list(jobs)
    lat_read: list[float] = []
    lat_expert: list[float] = []
    total = [0]
    maxlen = max(widen(o, n)[1] for j in jobs for o, n in j)

    # Opening the file and allocating happen before the clock starts: on Windows the first
    # open of a large file can be slowed by the antivirus scan, which is not disk speed.
    gate = threading.Barrier(depth + 1)

    def worker() -> None:
        f = UnbufferedFile(path)
        buf = k32.VirtualAlloc(None, maxlen, MEM_COMMIT_RESERVE, PAGE_READWRITE)
        gate.wait()
        try:
            while True:
                with lock:
                    if not queue:
                        return
                    job = queue.pop()
                t_e = time.perf_counter()
                mine = []
                for off, n in job:
                    lo, ln = widen(off, n)
                    t0 = time.perf_counter()
                    got = f.read(buf, lo, ln)
                    mine.append(time.perf_counter() - t0)
                    with lock:
                        total[0] += got
                with lock:
                    lat_read.extend(mine)
                    lat_expert.append(time.perf_counter() - t_e)
        finally:
            k32.VirtualFree(buf, 0, MEM_RELEASE)
            f.close()

    threads = [threading.Thread(target=worker) for _ in range(depth)]
    for t in threads:
        t.start()
    gate.wait()
    t0 = time.perf_counter()
    for t in threads:
        t.join()
    wall = time.perf_counter() - t0

    def pct(xs: list[float], q: float) -> float:
        xs = sorted(xs)
        return xs[min(len(xs) - 1, int(q * len(xs)))]

    return {
        "queue_depth": depth,
        "experts": len(jobs),
        "reads": len(lat_read),
        "bytes": total[0],
        "seconds": wall,
        "mb_per_s": total[0] / wall / 1e6,
        "read_ms_mean": statistics.fmean(lat_read) * 1e3,
        "read_ms_p50": pct(lat_read, 0.5) * 1e3,
        "read_ms_p95": pct(lat_read, 0.95) * 1e3,
        "expert_ms_mean": statistics.fmean(lat_expert) * 1e3,
        "expert_ms_p95": pct(lat_expert, 0.95) * 1e3,
    }


def make_scratch(path: Path, size: int) -> None:
    free = shutil.disk_usage(path.parent).free
    if free < 5 * GB:
        raise SystemExit(f"{path.parent}: only {free / GB:.1f} GB free; need 5 GB (decision 18)")
    chunk = os.urandom(64 << 20)
    with path.open("wb") as f:
        for _ in range(size // len(chunk)):
            f.write(chunk)
        f.flush()
        os.fsync(f.fileno())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--gguf", type=Path, help="read random Experts of this model file")
    src.add_argument("--scratch", type=Path, help="temporary file on the disk to test")
    ap.add_argument("--like", type=Path, help="with --scratch: GGUF whose Expert sizes to use")
    ap.add_argument("--scratch-gb", type=float, default=4.0)
    ap.add_argument("--label", required=True, help="disk name in the output (nvme, sata)")
    ap.add_argument("--experts", type=int, default=400, help="Experts per queue depth")
    ap.add_argument("--depths", default="1,2,4,8,16,32")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", type=Path, default=Path("docs/data/disco"))
    a = ap.parse_args()

    model = a.gguf or a.like
    if model is None:
        ap.error("--scratch needs --like to know the Expert sizes")
    lay = read_layout(model)
    rng = random.Random(a.seed)

    created = False
    target = a.gguf
    if a.scratch:
        make_scratch(a.scratch, int(a.scratch_gb * GB))
        created = True
        target = a.scratch
    size = target.stat().st_size
    try:
        results = []
        for depth in [int(d) for d in a.depths.split(",")]:
            for pattern in ("gguf", "contiguous"):
                jobs = []
                for _ in range(a.experts):
                    layer = rng.choice(lay.moe_layers)
                    e = rng.randrange(lay.n_experts)
                    parts = [p.range_of(e) for p in lay.parts[layer]]
                    if a.scratch:  # same sizes, random places in the scratch file
                        parts = [(rng.randrange(0, size - n - ALIGN), n) for _, n in parts]
                    if pattern == "contiguous":
                        total = sum(n for _, n in parts)
                        parts = [(rng.randrange(0, size - total - ALIGN), total)]
                    jobs.append(parts)
                r = run_pattern(target, jobs, depth)
                r["pattern"] = pattern
                results.append(r)
                print(
                    f"{a.label} {pattern:10s} QD {depth:2d}: {r['mb_per_s']:8.1f} MB/s, "
                    f"Expert {r['expert_ms_mean']:6.2f} ms (p95 {r['expert_ms_p95']:6.2f})"
                )
    finally:
        if created:
            a.scratch.unlink(missing_ok=True)

    a.out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y-%m-%d")
    out = a.out / f"{stamp}-{a.label}.json"
    doc = {
        "command": " ".join([Path(sys.executable).name, *sys.argv]),
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "machine": {"platform": platform.platform(), "cpu": platform.processor()},
        "disk_label": a.label,
        "target": str(target),
        "model_for_sizes": model.name,
        "expert_bytes_by_layer": lay.expert_bytes(),
        "reads_per_expert": lay.reads_per_expert(lay.moe_layers[0]),
        "unbuffered": True,
        "results": results,
    }
    out.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    print(f"Resultado em {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
