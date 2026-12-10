"""Overlap of the routed Experts between two Traces of the same prompts (e.g. two quants).

    uv run python tools/compare_traces.py A.rtrace B.rtrace --json docs/data/traces/X.json

For every prompt in both Traces, positions are compared only while both runs saw the same
tokens: the whole prompt, then the generation up to the first token where the two outputs
differ (after that the contexts differ and so would any router). At each compared
(position, layer) the overlap is |A ∩ B| / k. Reports the mean overall, for decode
positions only, per layer, and how far the generations stayed identical.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from reator_engine.trace import PHASE_DECODE, Trace, read_trace


def same_context_rows(a: Trace, b: Trace, pa: slice, pb: slice) -> tuple[np.ndarray, int]:
    """Row offsets (within the prompt) where both runs had seen identical tokens."""
    ta, tb = a.rows["token"][pa], b.rows["token"][pb]
    n = min(len(ta), len(tb))
    differ = np.nonzero(ta[:n] != tb[:n])[0]
    # Row i is the routing of token i, computed from tokens 0..i: rows before the first
    # differing token saw identical inputs in both runs.
    stop = int(differ[0]) if differ.size else n
    return np.arange(stop), stop


def overlap(a: Trace, b: Trace) -> dict:
    if (a.n_layers, a.top_k) != (b.n_layers, b.top_k):
        raise SystemExit("the two Traces have different layers or top-k")
    ida = {p["id"]: i for i, p in enumerate(a.meta["prompts"])}
    idb = {p["id"]: i for i, p in enumerate(b.meta["prompts"])}
    sa, sb = a.prompt_slices(), b.prompt_slices()
    k = a.top_k
    per_layer_sum = np.zeros(a.n_layers)
    per_layer_n = 0
    dec_sum = np.zeros(a.n_layers)
    dec_n = 0
    prompts = []
    for pid in sorted(set(ida) & set(idb)):
        ia, ib = ida[pid], idb[pid]
        if ia not in sa or ib not in sb:
            continue
        pa, pb = sa[ia], sb[ib]
        rows, stop = same_context_rows(a, b, pa, pb)
        ea = np.sort(a.experts[pa][rows].astype(np.int64), axis=2)
        eb = np.sort(b.experts[pb][rows].astype(np.int64), axis=2)
        # |A ∩ B| per (row, layer): count matches between the two sorted sets
        inter = (ea[:, :, :, None] == eb[:, :, None, :]).any(axis=3).sum(axis=2)
        ov = inter / k  # (rows, layers)
        dec = a.rows["phase"][pa][rows] == PHASE_DECODE
        per_layer_sum += ov.sum(axis=0)
        per_layer_n += len(rows)
        dec_sum += ov[dec].sum(axis=0)
        dec_n += int(dec.sum())
        n_dec_a = int((a.rows["phase"][pa] == PHASE_DECODE).sum())
        prompts.append(
            {
                "id": pid,
                "compared_rows": len(rows),
                "decode_rows_compared": int(dec.sum()),
                "decode_rows_a": n_dec_a,
                "generation_identical": stop == min(pa.stop - pa.start, pb.stop - pb.start),
                "overlap": float(ov.mean()) if len(rows) else None,
                "overlap_decode": float(ov[dec].mean()) if dec.any() else None,
            }
        )
    return {
        "prompts_compared": len(prompts),
        "rows_compared": per_layer_n,
        "decode_rows_compared": dec_n,
        "overlap": float(per_layer_sum.sum() / (per_layer_n * a.n_layers)) if per_layer_n else None,
        "overlap_decode": float(dec_sum.sum() / (dec_n * a.n_layers)) if dec_n else None,
        "overlap_per_layer": [float(x) for x in per_layer_sum / max(per_layer_n, 1)],
        "overlap_decode_per_layer": [float(x) for x in dec_sum / max(dec_n, 1)],
        "generations_identical": sum(p["generation_identical"] for p in prompts),
        "prompts": prompts,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("a", type=Path)
    ap.add_argument("b", type=Path)
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    ta, tb = read_trace(a.a), read_trace(a.b)
    res = {
        "a": {"trace": a.a.name, "model": ta.meta["model"]},
        "b": {"trace": a.b.name, "model": tb.meta["model"]},
        **overlap(ta, tb),
    }
    text = json.dumps(res, indent=2, ensure_ascii=False)
    print(json.dumps({k: v for k, v in res.items() if k != "prompts"}, indent=2))
    if a.json:
        a.json.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
