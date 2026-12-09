import json
import struct
from pathlib import Path

import numpy as np
import pytest

from reator_engine.trace import (
    PHASE_DECODE,
    PHASE_PREFILL,
    TraceFormatError,
    TraceWriter,
    read_trace,
    row_dtype,
)

L, K, E = 3, 2, 8


def meta(**over):
    m = {
        "model": {"name": "toy"},
        "n_layers": L,
        "n_experts": E,
        "top_k": K,
        "expert_bytes": [100, 100, 120],
        "prompts": [{"id": "p0", "task": "codigo"}, {"id": "p1", "task": "conversa"}],
    }
    m.update(over)
    return m


def write_toy(path: Path, rows) -> None:
    with TraceWriter(path, meta()) as w:
        for r in rows:
            w.write(*r)


def toy_rows():
    rng = np.random.default_rng(0)
    out = []
    for p, n in ((0, 4), (1, 3)):
        for pos in range(n):
            ex = np.stack([rng.choice(E, K, replace=False) for _ in range(L)])
            wt = rng.random((L, K), dtype=np.float32)
            out.append((p, pos, 1000 + pos, PHASE_PREFILL if pos == 0 else PHASE_DECODE, ex, wt))
    return out


def test_round_trip_keeps_every_field(tmp_path: Path) -> None:
    rows = toy_rows()
    write_toy(tmp_path / "t.rtrace", rows)
    t = read_trace(tmp_path / "t.rtrace")
    assert t.experts.shape == (7, L, K)
    for i, (p, pos, tok, ph, ex, wt) in enumerate(rows):
        assert (t.prompt[i], t.rows["pos"][i], t.rows["token"][i], t.phase[i]) == (p, pos, tok, ph)
        np.testing.assert_array_equal(t.experts[i], ex)
        np.testing.assert_array_equal(t.weights[i], wt)
    assert t.expert_bytes == [100, 100, 120]
    assert t.task_of(1) == "conversa"
    assert t.prompt_slices() == {0: slice(0, 4), 1: slice(4, 7)}
    assert int(t.decode_mask().sum()) == 5


def test_rows_start_on_an_8_byte_boundary(tmp_path: Path) -> None:
    write_toy(tmp_path / "t.rtrace", toy_rows())
    raw = (tmp_path / "t.rtrace").read_bytes()
    metalen = struct.unpack_from("<I", raw, 8)[0]
    start = (12 + metalen + 7) // 8 * 8
    assert (len(raw) - start) % row_dtype(L, K).itemsize == 0
    assert start % 8 == 0


def test_empty_trace_reads_as_zero_rows(tmp_path: Path) -> None:
    write_toy(tmp_path / "t.rtrace", [])
    t = read_trace(tmp_path / "t.rtrace")
    assert len(t.rows) == 0
    assert t.prompt_slices() == {}


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda b: b"XXXX" + b[4:], "bad magic"),
        (lambda b: b[:4] + struct.pack("<H", 9) + b[6:], "version 9"),
        (lambda b: b[:-5], "whole number"),
        (lambda b: b[:10], "shorter than the header"),
    ],
)
def test_damaged_files_are_refused(tmp_path: Path, mutate, message) -> None:
    write_toy(tmp_path / "t.rtrace", toy_rows())
    p = tmp_path / "t.rtrace"
    p.write_bytes(mutate(p.read_bytes()))
    with pytest.raises(TraceFormatError, match=message):
        read_trace(p)


def test_out_of_range_expert_is_refused(tmp_path: Path) -> None:
    rows = toy_rows()
    rows[2] = (*rows[2][:4], np.full((L, K), E, dtype=np.uint16), rows[2][5])
    write_toy(tmp_path / "t.rtrace", rows)
    with pytest.raises(TraceFormatError, match="expert id"):
        read_trace(tmp_path / "t.rtrace")


def test_prompt_split_in_two_runs_is_refused(tmp_path: Path) -> None:
    rows = toy_rows()
    rows.append(rows[0])
    write_toy(tmp_path / "t.rtrace", rows)
    with pytest.raises(TraceFormatError, match="two separate runs"):
        read_trace(tmp_path / "t.rtrace").prompt_slices()


@pytest.mark.parametrize(
    "bad",
    [
        {"expert_bytes": [1, 2]},
        {"top_k": 0},
        {"top_k": 9},
        {"n_experts": 70000},
        {"prompts": [{"id": "x"}]},
    ],
)
def test_bad_metadata_is_refused(tmp_path: Path, bad) -> None:
    with pytest.raises(TraceFormatError):
        TraceWriter(tmp_path / "t.rtrace", meta(**bad))


def test_metadata_must_be_json(tmp_path: Path) -> None:
    raw = b"{not json"
    p = tmp_path / "t.rtrace"
    p.write_bytes(struct.pack("<4sHHI", b"RTRC", 1, 0, len(raw)) + raw)
    with pytest.raises(TraceFormatError, match="JSON"):
        read_trace(p)


def test_unknown_metadata_keys_are_kept(tmp_path: Path) -> None:
    m = meta(llama_cpp_commit="abc123", sampling={"temperature": 0})
    with TraceWriter(tmp_path / "t.rtrace", m):
        pass
    t = read_trace(tmp_path / "t.rtrace")
    assert t.meta["llama_cpp_commit"] == "abc123"
    assert json.loads(json.dumps(t.meta)) == t.meta
