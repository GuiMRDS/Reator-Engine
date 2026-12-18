"""How much each source predicts the next token's Experts (docs/PLANO-fase-1-5.md).

    uv run python tools/predictability.py D:/reator-engine-data/traces/qwen3-30b-q3ks.rtrace \
        --out docs/data/simulacoes/fase-1-5/previsibilidade.json

For every decode token t+1 of the test prompts and every layer l, each source ranks the
Experts and its top-k is compared with the router's k choices; the score is the fraction
of the k found (recall@k). Sources use only the past and the training prompts:

  previous token      the Experts layer l chose on token t (what LRU keeps)
  frequency           layer l's most used Experts in training
  graph token         mean over a chosen at (l, t) of P(e at l, t+1 | a)
  graph next          mean over a chosen at (l-1, t+1) of P(e at l | a), same token
  graph token+next    the mean of the two
  previous + graph    graph token+next + a * [e was chosen on token t], a = 0.1 or 0.3
  previous + freq     frequency + a * [e was chosen on token t], a = 0.1 or 0.3
(with a large a the previous token's k Experts always win and the mix equals "previous")

Measured on each of the 5 folds (graph and frequency trained on the other 4).
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from reator_engine.cache_policies import GraphEvict

sys.path.insert(0, str(Path(__file__).parent))
from simulate import fold_of, prompt_runs

SOURCES = (
    "previous token",
    "frequency",
    "graph token",
    "graph next",
    "graph token+next",
    "previous 0.1 + graph",
    "previous 0.3 + graph",
    "previous 0.1 + freq",
    "previous 0.3 + freq",
)


def recall_fold(train, test, L: int, E: int) -> dict[str, float]:
    g = GraphEvict()
    g.fit(train, L, E)
    hit = dict.fromkeys(SOURCES, 0)
    total = 0
    for r in test:
        d = r.decode.astype(np.int64)
        k = d.shape[2]
        for t in range(1, d.shape[0]):
            for layer in range(L):
                truth = d[t, layer]
                prev = np.zeros(E)
                prev[d[t - 1, layer]] = 1.0
                tok = g.trans["token"][layer][d[t - 1, layer]].mean(axis=0)
                if layer:
                    nxt = g.trans["next"][layer - 1][d[t, layer - 1]].mean(axis=0)
                    both = 0.5 * (tok + nxt)
                else:  # layer 0 has no previous layer in the same token
                    nxt, both = tok, tok
                freq = g.freq[layer]
                scores = {
                    "previous token": prev + 1e-9 * freq,
                    "frequency": freq,
                    "graph token": tok,
                    "graph next": nxt,
                    "graph token+next": both,
                    "previous 0.1 + graph": both + 0.1 * prev,
                    "previous 0.3 + graph": both + 0.3 * prev,
                    "previous 0.1 + freq": freq + 0.1 * prev,
                    "previous 0.3 + freq": freq + 0.3 * prev,
                }
                for name, s in scores.items():
                    top = np.argpartition(-s, k)[:k]
                    hit[name] += np.isin(truth, top).sum()
                total += k
    return {name: hit[name] / total for name in SOURCES}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("trace", type=Path)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    meta, runs = prompt_runs(a.trace)
    folds = fold_of(meta, a.folds)
    L, E = len(meta["expert_bytes"]), int(meta["n_experts"])
    per_fold = []
    for f in range(a.folds):
        train = [r for r, x in zip(runs, folds, strict=True) if x != f]
        test = [r for r, x in zip(runs, folds, strict=True) if x == f]
        rec = recall_fold(train, test, L, E)
        per_fold.append(rec)
        print(f"parte {f}: " + ", ".join(f"{k} {v:.3f}" for k, v in rec.items()))
    summary = {
        s: {
            "mean": statistics.fmean(x[s] for x in per_fold),
            "std": statistics.stdev(x[s] for x in per_fold),
        }
        for s in SOURCES
    }
    res = {
        "trace": a.trace.name,
        "metric": "recall@k of the next token's Experts, every layer, decode only",
        "per_fold": per_fold,
        "summary": summary,
        "command": "uv run python " + " ".join(sys.argv),
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
