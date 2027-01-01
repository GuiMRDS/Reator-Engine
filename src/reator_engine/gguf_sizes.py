"""Where each routed Expert lives in a GGUF file, and how many bytes it takes.

In a GGUF, the routed Experts of layer L are stored as 3-D tensors
`blk.L.ffn_{gate,up,down}_exps.weight` whose outermost dimension is the Expert index, so
one Expert is one slice of each tensor: three reads at three distant offsets. Some
architectures add per-Expert biases (`*_exps.bias`) or fuse gate and up; every
`blk.L.*_exps.*` tensor counts.

The last `nextn_predict_layers` blocks are multi-token-prediction (MTP) heads: they have
Experts too, but ordinary decoding never runs them, so they are left out of the layout.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from gguf import GGUFReader

_BLOCK = re.compile(r"^blk\.(\d+)\.")
_EXPS = re.compile(r"^blk\.(\d+)\.(.+_exps)\.(weight|bias)$")


@dataclass(frozen=True)
class ExpertSlice:
    """One part (gate, up, down, ...) of every Expert of one layer."""

    tensor: str
    offset: int  # absolute file offset of Expert 0
    bytes_per_expert: int
    ggml_type: str

    def range_of(self, expert: int) -> tuple[int, int]:
        """(file offset, length) of this part of `expert`."""
        return self.offset + expert * self.bytes_per_expert, self.bytes_per_expert


@dataclass(frozen=True)
class MoeLayout:
    arch: str
    n_blocks: int  # as declared, MTP blocks included
    n_experts: int
    top_k: int
    n_shared: int
    moe_layers: list[int]  # model layer indices that route, ascending
    parts: dict[int, list[ExpertSlice]]  # model layer -> its Expert tensors
    trunk_bytes: int  # every tensor decoding uses that is not a routed-Expert tensor
    n_mtp_blocks: int = 0  # trailing blocks ordinary decoding skips

    def runs(self, tensor: str) -> bool:
        """Whether ordinary decoding uses `tensor` (False for the MTP blocks')."""
        m = _BLOCK.match(tensor)
        return m is None or int(m.group(1)) < self.n_blocks - self.n_mtp_blocks

    def expert_bytes(self) -> list[int]:
        """Bytes of one Expert in each MoE layer, in `moe_layers` order."""
        return [sum(p.bytes_per_expert for p in self.parts[L]) for L in self.moe_layers]

    def reads_per_expert(self, layer: int) -> int:
        return len(self.parts[layer])

    def routed_bytes(self) -> int:
        return sum(b * self.n_experts for b in self.expert_bytes())


def _field(reader: GGUFReader, key: str, default: int | None = None) -> int:
    f = reader.get_field(key)
    if f is None:
        if default is None:
            raise KeyError(f"GGUF has no {key}")
        return default
    return int(f.contents())


def read_layout(path: str | Path) -> MoeLayout:
    """Parse the GGUF header (tensor data is memory-mapped, never read)."""
    r = GGUFReader(path)
    arch = str(r.get_field("general.architecture").contents())
    n_experts = _field(r, f"{arch}.expert_count")
    n_blocks = _field(r, f"{arch}.block_count")
    n_mtp = _field(r, f"{arch}.nextn_predict_layers", 0)
    parts: dict[int, list[ExpertSlice]] = {}
    trunk = 0
    for t in r.tensors:
        b = _BLOCK.match(t.name)
        if b and int(b.group(1)) >= n_blocks - n_mtp:
            continue
        m = _EXPS.match(t.name)
        if not m:
            trunk += int(t.n_bytes)
            continue
        layer = int(m.group(1))
        outer = int(t.shape[-1])
        if outer != n_experts:
            raise ValueError(f"{t.name}: outer dimension {outer} != expert_count {n_experts}")
        if t.n_bytes % n_experts:
            raise ValueError(f"{t.name}: {t.n_bytes} bytes do not split into {n_experts}")
        parts.setdefault(layer, []).append(
            ExpertSlice(
                tensor=t.name,
                offset=int(t.data_offset),
                bytes_per_expert=int(t.n_bytes) // n_experts,
                ggml_type=t.tensor_type.name,
            )
        )
    if not parts:
        raise ValueError("no routed-Expert tensors (blk.N.*_exps.*) in this GGUF")
    for layer in parts:
        parts[layer].sort(key=lambda p: p.offset)
    return MoeLayout(
        arch=arch,
        n_blocks=n_blocks,
        n_experts=n_experts,
        top_k=_field(r, f"{arch}.expert_used_count"),
        n_shared=_field(r, f"{arch}.expert_shared_count", 0),
        moe_layers=sorted(parts),
        parts=parts,
        trunk_bytes=trunk,
        n_mtp_blocks=n_mtp,
    )
