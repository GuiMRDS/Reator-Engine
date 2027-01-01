"""Compute per token of a model that does not fit in RAM, from runs that did read a little.

    uv run python tools/fit_compute.py --out docs/data/calculo/2027-01-01-calculo-calibrado.json

Scaling the clean OLMoE time by active bytes (tools/scale_compute.py) predicts too little
for Qwen3-30B. Here the compute comes from Qwen3-30B itself: every measured llama.cpp run
gives decode ms/token and the bytes read from the model's disk while decoding, so
compute = measured - bytes / (page-fault bandwidth of tools/mmap_bench.py).

Q3_K_S gives the calibrated compute. Q4_K_M is the check: its compute is predicted as
Q3_K_S's times the ratio of active bytes (same architecture, same Experts per token), and
tools/calibrate_mmap.py adds the simulated stall and compares with its measured time.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from datetime import UTC, datetime
from pathlib import Path

C = Path("docs/data/calculo")


def load(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8"))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--q3", type=Path, default=C / "2027-01-01-qwen3-30b-Q3_K_S-mmap-decode.json")
    ap.add_argument("--q4", type=Path, default=C / "2027-01-01-qwen3-30b-Q4_K_M-mmap-decode.json")
    ap.add_argument("--scale", type=Path, default=C / "2027-01-01-escala-limpo.json")
    ap.add_argument(
        "--mmap", type=Path, default=Path("docs/data/disco/2026-12-14-mmap-qwen3-30b-q4km.json")
    )
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    bw = next(r for r in load(a.mmap)["results"] if r["processes"] == 6)["mb_per_s_all"] * 1e6

    def split(path: Path) -> list[dict]:
        rows = []
        for r in load(path)["runs"]:
            per_token = r["decode_read_bytes_model_disk"] / r["decode_tokens"]
            rows.append(
                {
                    "measured_ms": r["decode_ms_per_token"],
                    "read_mb_per_token": per_token / 1e6,
                    "read_ms": per_token / bw * 1e3,
                    "compute_ms": r["decode_ms_per_token"] - per_token / bw * 1e3,
                }
            )
        return rows

    scale = {t["file"]: t for t in load(a.scale)["targets"]}
    s3 = scale[load(a.q3)["model_file"]]
    s4 = scale[load(a.q4)["model_file"]]
    q3, q4 = split(a.q3), split(a.q4)
    c3 = statistics.fmean(r["compute_ms"] for r in q3)
    ratio = s4["active_bytes_per_token"] / s3["active_bytes_per_token"]
    res = {
        "compute_ms_per_token": c3,
        "q3_k_s_runs": q3,
        "q4_k_m_runs": q4,
        "q4_k_m_compute_implied_ms": statistics.fmean(r["compute_ms"] for r in q4),
        "q4_k_m_compute_predicted_ms": c3 * ratio,
        "active_bytes_ratio_q4_q3": ratio,
        "olmoe_scaled_by_bytes_ms": s3["compute_ms_per_token"],
        "olmoe_scaled_by_params_ms": s3["compute_ms_per_token_by_params"],
        "page_fault_mb_per_s": bw / 1e6,
        "command": "uv run python " + " ".join(sys.argv),
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    a.out.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "command"}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
