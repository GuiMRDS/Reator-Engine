"""Record a list of Traces unattended, a few prompts at a time, only while the machine is free.

    uv run python tools/record_queue.py docs/data/traces/fila.json

The queue file is a JSON list of jobs: {"name", "model", "out", "temp", "only" (optional
prompt ids), "prompts" (optional folder), "wait_for" (optional {"file", "contains"}: e.g. a
download log that must say the model's hash checked out), "validate" (optional: also dump
router probabilities and stop the queue unless tools/validate_capture.py passes)}.

Before each block of --block prompts the queue checks the shared-machine rule (AGENTS.md):
at least --min-free-gb of free RAM and no Runtime running. While that fails it waits and
says why; it never stops a Runtime. Each block resumes from the last prompt saved, so the
queue can be stopped and restarted.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from record_traces import busy_reasons, done_lines

ROOT = Path(__file__).resolve().parents[1]


def log(msg: str) -> None:
    print(f"{datetime.now():%Y-%m-%d %H:%M:%S} {msg}", flush=True)


def n_prompts(job: dict) -> int:
    if job.get("only"):
        return len(job["only"])
    folder = Path(job.get("prompts", ROOT / "docs/data/prompts"))
    return sum(
        1 for f in folder.glob("*.jsonl") for x in f.read_text("utf-8").splitlines() if x.strip()
    )


def _read(p: Path) -> str:
    return p.read_text(encoding="utf-8", errors="replace") if p.exists() else ""


def validate(out: Path, probs: Path) -> bool:
    dest = ROOT / "docs/data/traces/validacao" / (out.stem + ".json")
    cmd = [
        sys.executable, str(ROOT / "tools/validate_capture.py"), str(out),
        "--probs", str(probs), "--json", str(dest),
    ]  # fmt: skip
    ok = subprocess.run(cmd, stdout=subprocess.DEVNULL).returncode == 0
    log(f"validação de {out.name}: {'passou' if ok else 'FALHOU, fila parada'} ({dest.name})")
    return ok


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("queue", type=Path)
    ap.add_argument("--block", type=int, default=10)
    ap.add_argument("--min-free-gb", type=float, default=12.0)
    ap.add_argument("--wait-s", type=int, default=300)
    a = ap.parse_args()

    jobs = json.loads(a.queue.read_text(encoding="utf-8"))
    for job in jobs:
        out = Path(job["out"])
        total = n_prompts(job)
        wait = job.get("wait_for")
        while wait and wait["contains"] not in _read(Path(wait["file"])):
            log(f"{job['name']}: esperando {wait['file']} dizer {wait['contains']!r}")
            time.sleep(a.wait_s)
        probs = out.with_suffix(".probs.f32") if job.get("validate") else None
        while True:
            done = len(done_lines(out)) if out.exists() else 0
            if done >= total:
                log(f"{job['name']}: {done}/{total} prompts, concluído")
                if probs and not validate(out, probs):
                    return 4
                break
            reasons = busy_reasons(a.min_free_gb)
            if reasons:
                log(f"{job['name']}: esperando ({'; '.join(reasons)})")
                time.sleep(a.wait_s)
                continue
            cmd = [
                sys.executable, str(ROOT / "tools/record_traces.py"),
                "--model", job["model"], "--name", job["name"], "--out", str(out),
                "--temp", str(job.get("temp", 0.0)), "--resume", "--limit", str(a.block),
                "--min-free-gb", str(a.min_free_gb),
            ]  # fmt: skip
            if job.get("only"):
                cmd += ["--only", ",".join(job["only"])]
            if job.get("prompts"):
                cmd += ["--prompts", job["prompts"]]
            if probs:
                cmd += ["--probs-out", str(probs)]
            t0 = time.time()
            rc = subprocess.run(cmd).returncode
            now_done = len(done_lines(out)) if out.exists() else 0
            log(
                f"{job['name']}: bloco terminou (código {rc}) em {time.time() - t0:.0f} s, "
                f"{now_done}/{total} prompts"
            )
            if rc == 3:  # became busy between the check and the start
                time.sleep(a.wait_s)
            elif rc != 0:
                log(f"{job['name']}: erro, fila parada. Veja {out.with_suffix('.log')}")
                return rc
    log("fila concluída")
    return 0


if __name__ == "__main__":
    sys.exit(main())
