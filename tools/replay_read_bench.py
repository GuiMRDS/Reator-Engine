"""Direct reads with the access pattern an Expert reader would really have.

    uv run python tools/replay_read_bench.py \
        --gguf D:/reator-engine-data/models/Qwen_Qwen3-30B-A3B-Instruct-2507-Q3_K_S.gguf \
        --trace D:/reator-engine-data/traces/qwen3-30b-q3ks.rtrace --out docs/data/disco/X.json

tools/disk_bench.py keeps the queue full; a real engine cannot: a layer's missing Experts
are known only when it routes, and it waits for all of them. This replays the misses of an
LRU Expert cache on the Trace, one batch per (token, layer): the parts of the missing
Experts sorted by file offset, read unbuffered by 8 workers, then a barrier. The result is
bytes / time spent in the batches, i.e. the bandwidth to put in the simulator.
"""

from __future__ import annotations

import argparse
import json
import queue
import statistics
import sys
import threading
import time
from collections import OrderedDict
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from disk_bench import (
    MEM_COMMIT_RESERVE,
    MEM_RELEASE,
    PAGE_READWRITE,
    UnbufferedFile,
    k32,
    widen,
)
from reator_engine.gguf_sizes import read_layout
from simulate import prompt_runs


def lru_miss_batches(runs, sizes, budget: int, n_batches: int) -> list[tuple[int, list[int]]]:
    """(layer index, missing Experts) of decode steps, once the cache is warm."""
    lru: OrderedDict[tuple[int, int], None] = OrderedDict()
    used, out, warm = 0, [], False
    for r in runs:
        for rows, decode in ((r.prefill, False), (r.decode, True)):
            for row in rows:
                for layer, chosen in enumerate(row):
                    miss = []
                    for e in chosen:
                        k = (layer, int(e))
                        if k in lru:
                            lru.move_to_end(k)
                            continue
                        miss.append(int(e))
                        while used + sizes[layer] > budget:
                            old, _ = lru.popitem(last=False)
                            used -= sizes[old[0]]
                            warm = True
                        lru[k] = None
                        used += sizes[layer]
                    if warm and decode and miss:
                        out.append((layer, miss))
                        if len(out) == n_batches:
                            return out
    return out


def replay(path: Path, batches: list[list[tuple[int, int]]], workers: int) -> dict:
    todo: queue.SimpleQueue = queue.SimpleQueue()
    done: queue.SimpleQueue = queue.SimpleQueue()
    maxlen = max(n for b in batches for _, n in b)

    def worker() -> None:
        f = UnbufferedFile(path)
        buf = k32.VirtualAlloc(None, maxlen, MEM_COMMIT_RESERVE, PAGE_READWRITE)
        done.put(0)
        while (job := todo.get()) is not None:
            done.put(f.read(buf, *job))
        k32.VirtualFree(buf, 0, MEM_RELEASE)
        f.close()

    threads = [threading.Thread(target=worker) for _ in range(workers)]
    for t in threads:
        t.start()
    for _ in threads:
        done.get()
    total, secs = 0, []
    for b in batches:
        t0 = time.perf_counter()
        for job in b:
            todo.put(job)
        for _ in b:
            total += done.get()
        secs.append(time.perf_counter() - t0)
    for _ in threads:
        todo.put(None)
    for t in threads:
        t.join()
    return {
        "bytes": total,
        "seconds": sum(secs),
        "mb_per_s": total / sum(secs) / 1e6,
        "batch_ms_mean": statistics.fmean(secs) * 1e3,
        "batch_ms_p95": sorted(secs)[int(0.95 * len(secs))] * 1e3,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--gguf", type=Path, required=True)
    ap.add_argument("--trace", type=Path, required=True)
    ap.add_argument("--budgets", default="5,10,15,20,30,40,50")
    ap.add_argument("--batches", type=int, default=1200)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    lay = read_layout(a.gguf)
    sizes = lay.expert_bytes()
    _, runs = prompt_runs(a.trace)
    rows = []
    for pct in [float(b) for b in a.budgets.split(",")]:
        budget = int(sum(sizes) * lay.n_experts * pct / 100)
        steps = lru_miss_batches(runs, sizes, budget, a.batches)
        batches = [
            sorted(widen(*p.range_of(e)) for e in miss for p in lay.parts[lay.moe_layers[layer]])
            for layer, miss in steps
        ]
        r = replay(a.gguf, batches, a.workers)
        r.update(
            budget_pct=pct,
            batches=len(batches),
            experts_per_batch=statistics.fmean(len(m) for _, m in steps),
        )
        rows.append(r)
        print(
            f"{pct:g}%: {r['mb_per_s']:.0f} MB/s, {r['experts_per_batch']:.1f} Experts por lote, "
            f"{r['batch_ms_mean']:.2f} ms por lote",
            flush=True,
        )
    res = {
        "file": a.gguf.name,
        "trace": a.trace.name,
        "workers": a.workers,
        "pattern": "unbuffered, one batch per (token, layer), sorted by offset, LRU misses",
        "rows": rows,
        "command": "uv run python " + " ".join(sys.argv),
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    a.out.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
