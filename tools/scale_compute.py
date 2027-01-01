"""Scale a clean compute time from one MoE GGUF to another (docs/PLANO-fase-1-5.md, 1.1).

    uv run python tools/scale_compute.py --measured docs/data/calculo/<olmoe clean>.json \
        --from D:/reator-engine-data/models/OLMoE-1B-7B-0125-Instruct-Q8_0.gguf \
        --to D:/reator-engine-data/models/Qwen_Qwen3-30B-A3B-Instruct-2507-Q3_K_S.gguf \
        --to D:/reator-engine-data/models/Qwen_Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf \
        --out docs/data/calculo/<date>-escala.json

Decode on a CPU reads every active weight once per token, and on this machine it is
limited by memory bandwidth, so the main scale is the ratio of **active bytes per token**:
every tensor except the token embedding (only one row of it is read) plus top-k Experts per
MoE layer, at each file's own quantization. The ratio of **active parameters** is given as
a sensitivity: it ignores that Q3_K_S and Q4_K_M are smaller per weight than Q8_0.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from gguf import GGUFReader

from reator_engine.gguf_sizes import read_layout

_EXPS = re.compile(r"^blk\.(\d+)\..+_exps\.(weight|bias)$")


def active(path: Path) -> dict:
    lay = read_layout(path)
    r = GGUFReader(path)
    k = lay.top_k
    act_bytes = act_params = tot_bytes = 0
    n_vocab = d_model = 0
    for t in r.tensors:
        n_b, n_p = int(t.n_bytes), int(np.prod(t.shape))
        tot_bytes += n_b
        if not lay.runs(t.name):  # MTP block: in the file, not in the decode
            continue
        if t.name == "token_embd.weight":  # a lookup: one row per token
            d_model, n_vocab = int(t.shape[0]), int(t.shape[1])
            act_bytes += n_b // n_vocab
            act_params += d_model
            continue
        if _EXPS.match(t.name):
            act_bytes += n_b // lay.n_experts * k
            act_params += n_p // lay.n_experts * k
            continue
        act_bytes += n_b
        act_params += n_p
    return {
        "file": path.name,
        "file_bytes": tot_bytes,
        "top_k": k,
        "n_experts": lay.n_experts,
        "active_bytes_per_token": act_bytes,
        "active_params_per_token": act_params,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--measured", type=Path, required=True, help="measure_compute.py JSON")
    ap.add_argument("--from", dest="src", type=Path, required=True)
    ap.add_argument("--to", type=Path, action="append", required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    meas = json.loads(a.measured.read_text(encoding="utf-8"))
    if meas.get("compute_is_upper_bound"):
        raise SystemExit("a medição de origem não é limpa (leu do disco); não dá para escalar")
    base_ms = meas["compute_ms_per_token"]
    src = active(a.src)
    targets = []
    for path in a.to:
        dst = active(path)
        by_bytes = base_ms * dst["active_bytes_per_token"] / src["active_bytes_per_token"]
        by_params = base_ms * dst["active_params_per_token"] / src["active_params_per_token"]
        dst |= {
            "compute_ms_per_token": by_bytes,
            "compute_ms_per_token_by_params": by_params,
            "bytes_ratio": dst["active_bytes_per_token"] / src["active_bytes_per_token"],
            "params_ratio": dst["active_params_per_token"] / src["active_params_per_token"],
        }
        targets.append(dst)
        print(
            f"{path.name}: {by_bytes:.1f} ms/token por bytes ativos "
            f"(x{dst['bytes_ratio']:.2f}), {by_params:.1f} por parametros "
            f"(x{dst['params_ratio']:.2f})"
        )
    res = {
        "measured": a.measured.as_posix(),
        "measured_ms_per_token": base_ms,
        "source": src,
        "targets": targets,
        "main_scale": "active bytes per token (decode on CPU is memory-bandwidth bound)",
        "command": "uv run python " + " ".join(sys.argv),
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
