from pathlib import Path

import numpy as np
from gguf import GGUFWriter

from reator_engine.gguf_sizes import read_layout

N_EXP, ROWS, COLS = 4, 3, 8


def make_gguf(path: Path) -> dict[str, np.ndarray]:
    """Toy qwen3moe: layer 0 dense, layer 1 routed (gate/up/down), plus trunk tensors."""
    rng = np.random.default_rng(1)
    w = GGUFWriter(str(path), "qwen3moe")
    w.add_block_count(2)
    w.add_expert_count(N_EXP)
    w.add_expert_used_count(2)
    tensors = {
        "token_embd.weight": rng.random((10, COLS), dtype=np.float32),
        "blk.0.ffn_up.weight": rng.random((ROWS, COLS), dtype=np.float32),
        "blk.1.ffn_gate_exps.weight": rng.random((N_EXP, ROWS, COLS), dtype=np.float32),
        "blk.1.ffn_up_exps.weight": rng.random((N_EXP, ROWS, COLS), dtype=np.float32),
        "blk.1.ffn_down_exps.weight": rng.random((N_EXP, COLS, ROWS), dtype=np.float32),
    }
    for name, arr in tensors.items():
        w.add_tensor(name, arr)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return tensors


def test_layout_finds_routed_layers_and_sizes(tmp_path: Path) -> None:
    make_gguf(tmp_path / "m.gguf")
    lay = read_layout(tmp_path / "m.gguf")
    assert (lay.arch, lay.n_blocks, lay.n_experts, lay.top_k, lay.n_shared) == (
        "qwen3moe",
        2,
        N_EXP,
        2,
        0,
    )
    assert lay.moe_layers == [1]
    assert lay.reads_per_expert(1) == 3
    one_part = ROWS * COLS * 4
    assert lay.expert_bytes() == [3 * one_part]
    assert lay.routed_bytes() == 3 * one_part * N_EXP
    assert lay.trunk_bytes == (10 * COLS + ROWS * COLS) * 4


def test_ranges_point_at_each_experts_own_bytes(tmp_path: Path) -> None:
    tensors = make_gguf(tmp_path / "m.gguf")
    lay = read_layout(tmp_path / "m.gguf")
    raw = (tmp_path / "m.gguf").read_bytes()
    for part in lay.parts[1]:
        for e in range(N_EXP):
            off, n = part.range_of(e)
            got = np.frombuffer(raw[off : off + n], dtype=np.float32)
            np.testing.assert_array_equal(got, tensors[part.tensor][e].ravel())
