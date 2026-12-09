"""Read and write `.rtrace` files: the router's choice per MoE layer per token.

Format (version 1, little-endian), documented in docs/TRACE-FORMAT.md:

    magic   4 bytes  b"RTRC"
    version u16      1
    flags   u16      0 (reserved)
    metalen u32      length of the JSON metadata block
    meta    metalen  UTF-8 JSON
    pad     0..7     zero bytes up to an 8-byte boundary
    rows    n * row  one fixed-size row per token, appended as tokens are generated

    row = prompt u32 | pos u32 | token u32 | phase u8 | pad 3 bytes
          | experts u16[L][k] | weights f32[L][k]

Rows carry no count in the header so a recorder can append and resume; the file length
must still be a whole number of rows.
"""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

MAGIC = b"RTRC"
VERSION = 1
PHASE_PREFILL = 0
PHASE_DECODE = 1
TASKS = ("codigo", "portugues", "ingles", "matematica", "conversa")

_HEADER = struct.Struct("<4sHHI")
_REQUIRED_META = ("model", "n_layers", "n_experts", "top_k", "expert_bytes", "prompts")


class TraceFormatError(ValueError):
    """The file is not a valid `.rtrace` this reader understands."""


def row_dtype(n_layers: int, top_k: int) -> np.dtype:
    """The packed numpy dtype of one row; shared by the reader, the writer and the tests."""
    return np.dtype(
        [
            ("prompt", "<u4"),
            ("pos", "<u4"),
            ("token", "<u4"),
            ("phase", "u1"),
            ("_pad", "u1", (3,)),
            ("experts", "<u2", (n_layers, top_k)),
            ("weights", "<f4", (n_layers, top_k)),
        ]
    )


def _data_start(metalen: int) -> int:
    end = _HEADER.size + metalen
    return (end + 7) // 8 * 8


@dataclass(frozen=True)
class Trace:
    """A read Trace. Arrays share the file through a read-only memmap."""

    meta: dict[str, Any]
    rows: np.ndarray

    @property
    def n_layers(self) -> int:
        return int(self.meta["n_layers"])

    @property
    def n_experts(self) -> int:
        return int(self.meta["n_experts"])

    @property
    def top_k(self) -> int:
        return int(self.meta["top_k"])

    @property
    def expert_bytes(self) -> list[int]:
        """Bytes of one routed Expert in each MoE layer (gate + up + down)."""
        return [int(b) for b in self.meta["expert_bytes"]]

    @property
    def experts(self) -> np.ndarray:
        """Chosen Experts, shape (tokens, layers, top_k)."""
        return self.rows["experts"]

    @property
    def weights(self) -> np.ndarray:
        """Router weights of the chosen Experts, shape (tokens, layers, top_k)."""
        return self.rows["weights"]

    @property
    def prompt(self) -> np.ndarray:
        return self.rows["prompt"]

    @property
    def phase(self) -> np.ndarray:
        return self.rows["phase"]

    def task_of(self, prompt_index: int) -> str:
        return str(self.meta["prompts"][prompt_index]["task"])

    def prompt_ids(self) -> list[str]:
        return [str(p["id"]) for p in self.meta["prompts"]]

    def decode_mask(self) -> np.ndarray:
        return self.rows["phase"] == PHASE_DECODE

    def prompt_slices(self) -> dict[int, slice]:
        """Row range of each prompt present in the file, in file order."""
        idx = self.rows["prompt"]
        out: dict[int, slice] = {}
        if idx.size == 0:
            return out
        starts = np.flatnonzero(np.r_[True, idx[1:] != idx[:-1]])
        ends = np.r_[starts[1:], idx.size]
        for s, e in zip(starts, ends, strict=True):
            p = int(idx[s])
            if p in out:
                raise TraceFormatError(f"prompt {p} appears in two separate runs of rows")
            out[p] = slice(int(s), int(e))
        return out


def _validate_meta(meta: Any) -> dict[str, Any]:
    if not isinstance(meta, dict):
        raise TraceFormatError("metadata is not a JSON object")
    missing = [k for k in _REQUIRED_META if k not in meta]
    if missing:
        raise TraceFormatError(f"metadata misses {', '.join(missing)}")
    n_layers, n_experts, top_k = meta["n_layers"], meta["n_experts"], meta["top_k"]
    for name, v in (("n_layers", n_layers), ("n_experts", n_experts), ("top_k", top_k)):
        if not isinstance(v, int) or v <= 0:
            raise TraceFormatError(f"{name} must be a positive integer, got {v!r}")
    if n_experts > 65535:
        raise TraceFormatError("n_experts above 65535 does not fit the u16 expert ids")
    if top_k > n_experts:
        raise TraceFormatError("top_k is larger than n_experts")
    eb = meta["expert_bytes"]
    if not isinstance(eb, list) or len(eb) != n_layers:
        raise TraceFormatError("expert_bytes must list one size per MoE layer")
    if any(not isinstance(b, int) or b <= 0 for b in eb):
        raise TraceFormatError("expert_bytes must be positive integers")
    prompts = meta["prompts"]
    if not isinstance(prompts, list) or any(
        not isinstance(p, dict) or "id" not in p or "task" not in p for p in prompts
    ):
        raise TraceFormatError("prompts must be a list of objects with id and task")
    return meta


def read_trace(path: str | Path, *, check_ids: bool = True) -> Trace:
    """Open a `.rtrace`. Raises TraceFormatError on anything it can't trust."""
    path = Path(path)
    size = path.stat().st_size
    with path.open("rb") as f:
        head = f.read(_HEADER.size)
        if len(head) < _HEADER.size:
            raise TraceFormatError("file is shorter than the header")
        magic, version, _flags, metalen = _HEADER.unpack(head)
        if magic != MAGIC:
            raise TraceFormatError("not an .rtrace file (bad magic)")
        if version != VERSION:
            raise TraceFormatError(f"unsupported .rtrace version {version} (reader: {VERSION})")
        raw = f.read(metalen)
    if len(raw) < metalen:
        raise TraceFormatError("metadata block is truncated")
    try:
        meta = _validate_meta(json.loads(raw.decode("utf-8")))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise TraceFormatError(f"metadata is not valid UTF-8 JSON: {e}") from e

    dt = row_dtype(meta["n_layers"], meta["top_k"])
    start = _data_start(metalen)
    body = size - start
    if body < 0 or body % dt.itemsize:
        raise TraceFormatError(
            f"rows section is {body} bytes, not a whole number of {dt.itemsize}-byte rows"
        )
    n = body // dt.itemsize
    if n == 0:
        rows = np.zeros(0, dtype=dt)
    else:
        rows = np.memmap(path, dtype=dt, mode="r", offset=start, shape=(n,))

    if check_ids and n:
        if int(rows["experts"].max()) >= meta["n_experts"]:
            raise TraceFormatError("an expert id is out of range")
        if int(rows["prompt"].max()) >= len(meta["prompts"]):
            raise TraceFormatError("a row points to a prompt the metadata does not list")
        if not np.isin(rows["phase"], (PHASE_PREFILL, PHASE_DECODE)).all():
            raise TraceFormatError("a row has an unknown phase")
    return Trace(meta=meta, rows=rows)


class TraceWriter:
    """Writes an `.rtrace`. Used by tests and converters; the C++ recorder writes the same
    bytes (tools/moe-trace)."""

    def __init__(self, path: str | Path, meta: dict[str, Any]) -> None:
        self.meta = _validate_meta(meta)
        self.dtype = row_dtype(meta["n_layers"], meta["top_k"])
        raw = json.dumps(meta, ensure_ascii=False, sort_keys=True).encode("utf-8")
        start = _data_start(len(raw))
        self._f = Path(path).open("wb")  # noqa: SIM115 - closed by close()/__exit__
        self._f.write(_HEADER.pack(MAGIC, VERSION, 0, len(raw)))
        self._f.write(raw)
        self._f.write(b"\0" * (start - _HEADER.size - len(raw)))

    def write(
        self,
        prompt: int,
        pos: int,
        token: int,
        phase: int,
        experts: np.ndarray,
        weights: np.ndarray,
    ) -> None:
        row = np.zeros(1, dtype=self.dtype)
        row["prompt"], row["pos"], row["token"], row["phase"] = prompt, pos, token, phase
        row["experts"][0] = experts
        row["weights"][0] = weights
        self._f.write(row.tobytes())

    def close(self) -> None:
        self._f.close()

    def __enter__(self) -> TraceWriter:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
