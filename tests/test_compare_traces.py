import importlib.util
from pathlib import Path

import numpy as np
import pytest

from reator_engine.trace import PHASE_DECODE, PHASE_PREFILL, TraceWriter, read_trace

_spec = importlib.util.spec_from_file_location(
    "compare_traces", Path(__file__).parents[1] / "tools" / "compare_traces.py"
)
ct = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ct)

L, K, E = 2, 2, 8


def write(path: Path, prompts, rows) -> None:
    meta = {
        "model": {"name": path.stem},
        "n_layers": L,
        "n_experts": E,
        "top_k": K,
        "expert_bytes": [100] * L,
        "prompts": prompts,
    }
    with TraceWriter(path, meta) as w:
        for r in rows:
            w.write(*r)


def row(p, pos, token, phase, ex):
    return (p, pos, token, phase, np.array(ex, np.uint16), np.ones((L, K), np.float32))


def test_overlap_stops_at_the_first_different_token(tmp_path: Path) -> None:
    prompts = [{"id": "x", "task": "codigo"}]
    same = [[0, 1], [2, 3]]
    a = [
        row(0, 0, 10, PHASE_PREFILL, same),
        row(0, 1, 11, PHASE_DECODE, same),  # identical context: overlap 1
        row(0, 2, 12, PHASE_DECODE, [[0, 5], [2, 3]]),  # identical context: layer 0 = 0.5
        row(0, 3, 13, PHASE_DECODE, same),  # token differs from here: not compared
    ]
    b = [
        row(0, 0, 10, PHASE_PREFILL, same),
        row(0, 1, 11, PHASE_DECODE, same),
        row(0, 2, 12, PHASE_DECODE, same),
        row(0, 3, 99, PHASE_DECODE, [[6, 7], [6, 7]]),
    ]
    write(tmp_path / "a.rtrace", prompts, a)
    write(tmp_path / "b.rtrace", prompts, b)
    r = ct.overlap(read_trace(tmp_path / "a.rtrace"), read_trace(tmp_path / "b.rtrace"))
    assert r["rows_compared"] == 3 and r["decode_rows_compared"] == 2
    assert r["overlap"] == pytest.approx((6 - 0.5) / 6)
    assert r["overlap_decode"] == pytest.approx((4 - 0.5) / 4)
    assert r["overlap_per_layer"] == pytest.approx([(3 - 0.5) / 3, 1.0])
    assert r["generations_identical"] == 0


def test_prompts_are_matched_by_id_not_by_index(tmp_path: Path) -> None:
    ex = [[0, 1], [2, 3]]
    write(
        tmp_path / "a.rtrace",
        [{"id": "x", "task": "codigo"}, {"id": "y", "task": "conversa"}],
        [row(0, 0, 1, PHASE_PREFILL, ex), row(1, 0, 2, PHASE_PREFILL, [[4, 5], [6, 7]])],
    )
    write(
        tmp_path / "b.rtrace",
        [{"id": "y", "task": "conversa"}],
        [row(0, 0, 2, PHASE_PREFILL, [[5, 4], [7, 6]])],
    )
    r = ct.overlap(read_trace(tmp_path / "a.rtrace"), read_trace(tmp_path / "b.rtrace"))
    assert r["prompts_compared"] == 1
    assert r["overlap"] == pytest.approx(1.0)
    assert r["generations_identical"] == 1
