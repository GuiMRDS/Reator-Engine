"""Labelled prompts (docs/data/prompts/*.jsonl) and their chat-template formatting."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from gguf import GGUFReader
from jinja2.sandbox import ImmutableSandboxedEnvironment

from reator_engine.trace import TASKS


@dataclass(frozen=True)
class Prompt:
    id: str
    task: str
    text: str


def load_prompts(folder: str | Path) -> list[Prompt]:
    """Every prompt in `folder`, tasks in TASKS order, file order within a task."""
    out: list[Prompt] = []
    seen: set[str] = set()
    for task in TASKS:
        path = Path(folder) / f"{task}.jsonl"
        if not path.exists():
            continue
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            d = json.loads(line)
            if d.get("task") != task:
                raise ValueError(f"{path}:{n}: task {d.get('task')!r} in the {task} file")
            if not d.get("id") or not d.get("text"):
                raise ValueError(f"{path}:{n}: needs id and text")
            if d["id"] in seen:
                raise ValueError(f"{path}:{n}: duplicate id {d['id']}")
            seen.add(d["id"])
            out.append(Prompt(id=d["id"], task=task, text=d["text"]))
    return out


@dataclass(frozen=True)
class ChatFormat:
    template: str
    bos: str
    eos: str
    adds_bos: bool  # the tokenizer prepends BOS by itself


def chat_format(gguf_path: str | Path) -> ChatFormat:
    r = GGUFReader(gguf_path)

    def field(key: str):
        f = r.get_field(key)
        return None if f is None else f.contents()

    tokens = field("tokenizer.ggml.tokens")
    template = field("tokenizer.chat_template")
    if not template:
        raise ValueError("this GGUF has no tokenizer.chat_template")
    bos_id, eos_id = field("tokenizer.ggml.bos_token_id"), field("tokenizer.ggml.eos_token_id")
    add_bos = field("tokenizer.ggml.add_bos_token")
    return ChatFormat(
        template=str(template),
        bos=tokens[bos_id] if bos_id is not None else "",
        eos=tokens[eos_id] if eos_id is not None else "",
        adds_bos=bool(add_bos),
    )


def _raise(msg: str) -> None:
    raise ValueError(msg)


def format_prompt(fmt: ChatFormat, text: str) -> str:
    """One user turn, rendered with the model's own template, ready for the assistant."""
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    env.globals["raise_exception"] = _raise
    env.globals["strftime_now"] = lambda f: datetime.now().strftime(f)
    out = env.from_string(fmt.template).render(
        messages=[{"role": "user", "content": text}],
        add_generation_prompt=True,
        bos_token=fmt.bos,
        eos_token=fmt.eos,
        enable_thinking=False,
    )
    # The tokenizer adds BOS itself when the model asks for it; don't add it twice.
    if fmt.adds_bos and fmt.bos and out.startswith(fmt.bos):
        out = out[len(fmt.bos) :]
    return out
