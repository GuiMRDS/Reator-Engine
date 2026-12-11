"""Record a Trace: format the prompts, write the .rtrace header, run moe-trace.

    uv run python tools/record_traces.py --model D:/reator-engine-data/models/X.gguf \
        --name olmoe-q8 --out D:/reator-engine-data/traces/olmoe-q8.rtrace [--resume]

Before a run it checks the machine is free (decision 19): at least --min-free-gb of RAM
available and no Runtime process holding a model. It never stops anything; it refuses.
Progress is per prompt (<out>.done), so --resume picks up where a run stopped.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import psutil

from reator_engine.gguf_sizes import read_layout
from reator_engine.prompts import chat_format, format_prompt, load_prompts
from reator_engine.trace import TraceWriter

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TRACER = Path("D:/reator-engine-data/build/moe-trace/moe-trace.exe")
RUNTIME_PROCESSES = ("ollama", "llama-server", "lms", "lm studio", "llmster")


def busy_reasons(min_free_gb: float) -> list[str]:
    reasons = []
    free = psutil.virtual_memory().available / 2**30
    if free < min_free_gb:
        reasons.append(f"só {free:.1f} GB de RAM livre (mínimo {min_free_gb:.0f} GB)")
    for p in psutil.process_iter(["name"]):
        name = (p.info["name"] or "").lower()
        if any(r in name for r in RUNTIME_PROCESSES):
            reasons.append(f"processo de Runtime ativo: {p.info['name']} (pid {p.pid})")
    return reasons


def sha256_of(path: Path) -> str:
    cache = path.with_name(path.name + ".sha256")
    if cache.exists() and cache.stat().st_mtime >= path.stat().st_mtime:
        return cache.read_text().split()[0]
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 24):
            h.update(chunk)
    cache.write_text(f"{h.hexdigest()}  {path.name}\n")
    return h.hexdigest()


def done_lines(out: Path) -> list[dict]:
    p = Path(str(out) + ".done")
    if not p.exists():
        return []
    # A generation cut at --max-new can end in half a UTF-8 character; that text is only
    # a reference, so a broken byte must not stop the queue.
    text = p.read_bytes().decode("utf-8", errors="replace")
    return [json.loads(x) for x in text.splitlines() if x.strip()]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", required=True, type=Path)
    ap.add_argument("--name", required=True, help="short model name stored in the Trace")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--prompts", type=Path, default=ROOT / "docs/data/prompts")
    ap.add_argument("--tracer", type=Path, default=DEFAULT_TRACER)
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--only", default="", help="comma-separated prompt ids")
    ap.add_argument("--probs-out", type=Path, help="also dump router probabilities (validation)")
    ap.add_argument("--min-free-gb", type=float, default=12.0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument(
        "--limit", type=int, default=0, help="record at most N of the remaining prompts (0 = all)"
    )
    a = ap.parse_args()

    reasons = busy_reasons(a.min_free_gb)
    if reasons:
        print("Máquina ocupada, nada foi gravado:\n  - " + "\n  - ".join(reasons))
        return 3

    lay = read_layout(a.model)
    fmt = chat_format(a.model)
    prompts = load_prompts(a.prompts)
    if a.only:
        wanted = set(a.only.split(","))
        prompts = [p for p in prompts if p.id in wanted]
        if len(prompts) != len(wanted):
            ap.error("some --only ids are not in the prompt files")
    if not prompts:
        ap.error("no prompts")

    a.out.parent.mkdir(parents=True, exist_ok=True)
    formatted = a.out.with_suffix(".prompts.jsonl")
    with formatted.open("w", encoding="utf-8", newline="\n") as f:
        for i, p in enumerate(prompts):
            f.write(json.dumps({"index": i, "text": format_prompt(fmt, p.text)}) + "\n")

    done = done_lines(a.out) if a.resume else []
    if done:
        end = done[-1]["end"]
        with a.out.open("r+b") as f:
            f.truncate(end)
        skip = {d["prompt"] for d in done}
        print(f"Retomando: {len(skip)} prompts já gravados.")
    else:
        if a.out.exists() and not a.resume:
            ap.error(f"{a.out} exists; use --resume or remove it")
        Path(str(a.out) + ".done").unlink(missing_ok=True)
        commit = (ROOT / "tools/moe-trace/LLAMA_CPP_COMMIT").read_text().strip()
        meta = {
            "model": {
                "name": a.name,
                "file": a.model.name,
                "sha256": sha256_of(a.model),
                "arch": lay.arch,
            },
            "n_layers": len(lay.moe_layers),
            "moe_layers": lay.moe_layers,
            "n_experts": lay.n_experts,
            "top_k": lay.top_k,
            "n_shared": lay.n_shared,
            "expert_bytes": lay.expert_bytes(),
            "reads_per_expert": [lay.reads_per_expert(L) for L in lay.moe_layers],
            "trunk_bytes": lay.trunk_bytes,
            "llama_cpp_commit": commit,
            "sampling": {"temperature": a.temp, "seed": a.seed, "max_new_tokens": a.max_new},
            "prompts": [{"id": p.id, "task": p.task} for p in prompts],
            "tool": "moe-trace 1",
            "created": datetime.now(UTC).isoformat(timespec="seconds"),
        }
        with TraceWriter(a.out, meta):
            pass
        skip = set()

    todo = [str(i) for i in range(len(prompts)) if i not in skip]
    if a.limit > 0:
        todo = todo[: a.limit]
    if not todo:
        print("Nada a gravar: todos os prompts já estão no Trace.")
        return 0
    cmd = [
        str(a.tracer),
        "-m", str(a.model),
        "--prompts", str(formatted),
        "--out", str(a.out),
        "--moe-layers", ",".join(map(str, lay.moe_layers)),
        "--top-k", str(lay.top_k),
        "--n-expert", str(lay.n_experts),
        "--max-new", str(a.max_new),
        "--temp", str(a.temp),
        "--seed", str(a.seed),
        "--threads", str(a.threads),
        "--only", ",".join(todo),
    ]  # fmt: skip
    if a.probs_out:
        cmd += ["--probs-out", str(a.probs_out)]
    log = a.out.with_suffix(".log")
    print("Gravando:", " ".join(cmd))
    with log.open("a", encoding="utf-8") as lf:
        lf.write(f"\n# {datetime.now(UTC).isoformat()} {' '.join(cmd)}\n")
        lf.flush()
        rc = subprocess.run(cmd, stderr=lf, stdout=lf, env=os.environ).returncode
    print(f"moe-trace terminou com código {rc}; log em {log}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
