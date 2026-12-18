"""Decode time per token of a GGUF model with llama.cpp (CPU, mmap), and how much it read.

    uv run python tools/measure_compute.py --model M.gguf --label qwen3-30b-q3ks \
        --out docs/data/calculo/2026-12-11-qwen3-30b-q3ks.json

Runs `llama-completion` --runs times on the same prompt, greedily, so every run asks for
the same Experts. For each run it records llama.cpp's own decode timing ("eval time ...
per token") and the bytes the system read from the disk that holds the model while the run
lasted. A run that read almost nothing found its weights already in the page cache: its
time per token is compute only, which is what the Simulator needs (decision 11). The first
run, reading from disk through mmap, is the real-world anchor (decision 12).

llama-bench would be the usual tool, but Windows Smart App Control blocks it on this
machine (docs/PLANO-fase-1.md).
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import psutil

DEFAULT_BIN = Path("D:/reator-engine-data/build/llama-tools/bin/llama-completion.exe")
PROMPT = (
    "Explain, step by step, how a hash table handles collisions, and compare chaining "
    "with open addressing."
)
EVAL = re.compile(
    r"(?<!prompt )eval time =\s*([\d.]+) ms /\s*(\d+) (?:runs|tokens)\s*\(\s*([\d.]+) ms per token"
)
PROMPT_EVAL = re.compile(
    r"prompt eval time =\s*([\d.]+) ms /\s*(\d+) tokens\s*\(\s*([\d.]+) ms per token"
)


def disk_of(path: Path) -> str:
    drive = path.resolve().drive.upper()  # "D:"
    for part in psutil.disk_partitions():
        if part.device.upper().startswith(drive):
            return part.device
    return drive


def read_bytes_total() -> int:
    return sum(c.read_bytes for c in psutil.disk_io_counters(perdisk=True).values())


def run_once(binary: Path, model: Path, n: int, threads: int, mlock: bool = False) -> dict:
    cmd = [
        str(binary), "-m", str(model), "-p", PROMPT, "-n", str(n), "--temp", "0",
        "--seed", "1234", "-t", str(threads), "-c", "2048", "-ngl", "0", "-no-cnv",
        "--no-display-prompt", "--no-warmup",
    ] + (["--mlock"] if mlock else [])  # fmt: skip
    before = read_bytes_total()
    t0 = time.perf_counter()
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    wall = time.perf_counter() - t0
    read = read_bytes_total() - before
    log = p.stderr + p.stdout
    m, pm = EVAL.search(log), PROMPT_EVAL.search(log)
    if p.returncode != 0 or not m:
        raise SystemExit(f"llama-completion falhou (código {p.returncode}):\n{log[-2000:]}")
    return {
        "decode_ms_per_token": float(m.group(3)),
        "decode_tokens": int(m.group(2)),
        "prompt_ms_per_token": float(pm.group(3)) if pm else None,
        "wall_s": wall,
        "disk_read_bytes_all_disks": read,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--bin", type=Path, default=DEFAULT_BIN)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("-n", type=int, default=128)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--mlock", action="store_true", help="lock the model in RAM (llama.cpp)")
    ap.add_argument(
        "--warm-read-mb",
        type=float,
        default=50.0,
        help="a run that read less than this counts as compute only",
    )
    a = ap.parse_args()

    runs = []
    for i in range(a.runs):
        free = psutil.virtual_memory().available
        r = run_once(a.bin, a.model, a.n, a.threads, a.mlock)
        r["free_ram_gb_before"] = free / 2**30
        runs.append(r)
        print(
            f"execução {i + 1}: {r['decode_ms_per_token']:.1f} ms/token, "
            f"{r['disk_read_bytes_all_disks'] / 1e6:.0f} MB lidos do disco"
        )
    warm = [r for r in runs if r["disk_read_bytes_all_disks"] < a.warm_read_mb * 1e6]
    res = {
        "label": a.label,
        "model_file": a.model.name,
        "model_bytes": a.model.stat().st_size,
        "machine": "referência (AGENTS.md), só CPU",
        "threads": a.threads,
        "mlock": a.mlock,
        "tokens_per_run": a.n,
        "prompt": PROMPT,
        "runs": runs,
        # Without a warm run the fastest run is still an upper bound on compute: its time
        # includes page faults. The Simulator then sweeps well below it (decision 11).
        "compute_ms_per_token": min(r["decode_ms_per_token"] for r in (warm or runs)),
        "compute_is_upper_bound": not warm,
        "compute_note": (
            f"menor tempo entre as execuções que leram < {a.warm_read_mb:g} MB do disco"
            if warm
            else "LIMITE SUPERIOR: nenhuma execução rodou só da memória (o modelo não cabe na "
            "RAM livre e o llama.cpp relê o arquivo inteiro ao carregar no Windows); o tempo "
            "inclui leituras do disco. Menor tempo entre as execuções."
        ),
        "first_run_ms_per_token": runs[0]["decode_ms_per_token"],
        "first_run_note": "primeira execução: llama.cpp com mmap, pesos vindos do disco",
        "disk": disk_of(a.model),
        "command": "uv run python " + " ".join(sys.argv),
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"cálculo: {res['compute_ms_per_token']} ms/token ({res['compute_note']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
