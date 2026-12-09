import json
from pathlib import Path

import pytest

from reator_engine.prompts import ChatFormat, format_prompt, load_prompts

CHATML = (
    "{{ bos_token }}{% for m in messages %}<|im_start|>{{ m['role'] }}\n"
    "{{ m['content'] }}<|im_end|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)


def write(folder: Path, task: str, rows: list[dict]) -> None:
    (folder / f"{task}.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8"
    )


def test_prompts_load_in_task_order(tmp_path: Path) -> None:
    write(tmp_path, "matematica", [{"id": "m1", "task": "matematica", "text": "2+2?"}])
    write(tmp_path, "codigo", [{"id": "c1", "task": "codigo", "text": "Escreva um loop."}])
    got = load_prompts(tmp_path)
    assert [(p.id, p.task) for p in got] == [("c1", "codigo"), ("m1", "matematica")]


@pytest.mark.parametrize(
    "row",
    [
        {"id": "x", "task": "conversa", "text": "oi"},  # wrong file
        {"id": "", "task": "codigo", "text": "oi"},
        {"id": "c1", "task": "codigo"},
    ],
)
def test_bad_prompt_lines_are_refused(tmp_path: Path, row: dict) -> None:
    write(tmp_path, "codigo", [row])
    with pytest.raises(ValueError):
        load_prompts(tmp_path)


def test_duplicate_ids_are_refused(tmp_path: Path) -> None:
    write(tmp_path, "codigo", [{"id": "a", "task": "codigo", "text": "1"}])
    write(tmp_path, "conversa", [{"id": "a", "task": "conversa", "text": "2"}])
    with pytest.raises(ValueError, match="duplicate"):
        load_prompts(tmp_path)


def test_template_renders_one_user_turn() -> None:
    fmt = ChatFormat(template=CHATML, bos="", eos="<|im_end|>", adds_bos=False)
    assert format_prompt(fmt, "Olá") == ("<|im_start|>user\nOlá<|im_end|>\n<|im_start|>assistant\n")


def test_bos_is_not_added_twice() -> None:
    fmt = ChatFormat(template=CHATML, bos="<s>", eos="</s>", adds_bos=True)
    assert format_prompt(fmt, "x").startswith("<|im_start|>user")
    fmt = ChatFormat(template=CHATML, bos="<s>", eos="</s>", adds_bos=False)
    assert format_prompt(fmt, "x").startswith("<s><|im_start|>")
