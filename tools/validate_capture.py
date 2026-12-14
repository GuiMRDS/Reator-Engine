"""Check that a recorded Trace captured the router correctly (docs/ARCHITECTURE.md).

    uv run python tools/validate_capture.py TRACE.rtrace --probs PROBS.f32 \
        [--reference REF.txt --prompt-index 0] [--json OUT.json]

Checks, on every recorded row:
  1. the k Experts of each layer are distinct;
  2. they are the top-k of the router probabilities captured next to them (ffn_moe_probs);
  3. their weights are those probabilities, either raw or normalized to sum 1;
  4. usage is not "every Expert exactly the same number of times" (the strided-view bug);
and, with --reference, that the generated text equals llama.cpp's own greedy output.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from reator_engine.trace import read_trace


def probs_by_row(trace, probs_path: Path, done: list[dict]) -> np.ndarray:
    """Reorder the probs dump ([L][n][E] per llama_process call) into [row][L][E]."""
    L, E = trace.n_layers, trace.n_experts
    raw = np.fromfile(probs_path, dtype="<f4")
    out = np.empty((len(trace.rows), L, E), dtype=np.float32)
    at = 0
    row = 0
    for d in done:
        calls = [d["n_prompt"]] + [1] * d["n_gen"]
        for n in calls:
            block = raw[at : at + L * n * E].reshape(L, n, E)
            out[row : row + n] = block.transpose(1, 0, 2)
            at += L * n * E
            row += n
    if at != raw.size or row != len(trace.rows):
        raise ValueError(f"probs dump has {raw.size} floats, expected {at}; rows {row}")
    return out


def normalize_reference(text: str) -> str:
    """Undo how llama-completion prints a generation (`--no-display-prompt`, Windows).

    It writes stdout in text mode (CRLF), prints a newline before the first
    generated piece, appends " [end of text]" at an end-of-generation token and
    stops one token before -n. The captured text has none of these, so the
    comparison runs over the shorter of the two.
    """
    text = text.replace("\r\n", "\n")
    text = text.removeprefix("\n")
    text = text.rstrip()
    return text.removesuffix("[end of text]").rstrip()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("trace", type=Path)
    ap.add_argument("--probs", type=Path, required=True)
    ap.add_argument("--reference", type=Path, action="append", default=[])
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()

    t = read_trace(a.trace)
    done = [
        json.loads(x)
        for x in Path(str(a.trace) + ".done").read_bytes().decode("utf-8", "replace").splitlines()
        if x.strip()
    ]
    probs = probs_by_row(t, a.probs, done)
    ex = t.experts.astype(np.int64)
    w = t.weights
    k = t.top_k
    res: dict = {"trace": a.trace.name, "rows": len(t.rows), "layers": t.n_layers, "top_k": k}

    distinct = np.array([[len(set(r)) == k for r in tok] for tok in ex])
    res["distinct_experts_ok"] = bool(distinct.all())

    order = np.argsort(-probs, axis=2, kind="stable")[:, :, :k]
    same_set = np.sort(order, axis=2) == np.sort(ex, axis=2)
    res["topk_matches_probs_rows"] = float(same_set.all(axis=(1, 2)).mean())
    picked = np.take_along_axis(probs, ex, axis=2)
    kth = np.sort(probs, axis=2)[:, :, -k][..., None]
    res["chosen_are_at_least_kth"] = bool((picked >= kth - 1e-6).all())

    raw_err = float(np.abs(w - picked).max())
    norm = picked / picked.sum(axis=2, keepdims=True)
    norm_err = float(np.abs(w - norm).max())
    res["weights_max_err_raw"] = raw_err
    res["weights_max_err_normalized"] = norm_err
    res["weights_mode"] = "raw" if raw_err <= norm_err else "normalized"
    res["weights_ok"] = min(raw_err, norm_err) < 1e-4

    counts = np.stack(
        [np.bincount(ex[:, layer].ravel(), minlength=t.n_experts) for layer in range(t.n_layers)]
    )
    res["uniform_usage_layers"] = int((counts.min(axis=1) == counts.max(axis=1)).sum())
    res["usage_cv_mean"] = float((counts.std(axis=1) / counts.mean(axis=1)).mean())

    refs = []
    for ref, d in zip(a.reference, done, strict=False):
        want = normalize_reference(ref.read_bytes().decode("utf-8"))
        got = d["text"]
        n = min(len(want), len(got))
        refs.append(
            {
                "prompt": d["prompt"],
                "reference_chars": len(want),
                "captured_chars": len(got),
                "compared_chars": n,
                "match": n > 0 and want[:n] == got[:n],
            }
        )
    res["reference"] = refs

    ok = (
        res["distinct_experts_ok"]
        and res["topk_matches_probs_rows"] == 1.0
        and res["chosen_are_at_least_kth"]
        and res["weights_ok"]
        and res["uniform_usage_layers"] == 0
        and all(r["match"] for r in refs)
    )
    res["ok"] = bool(ok)
    text = json.dumps(res, indent=2, ensure_ascii=False)
    print(text)
    if a.json:
        a.json.write_text(text + "\n", encoding="utf-8")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
