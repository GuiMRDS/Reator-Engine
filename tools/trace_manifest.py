"""Add recorded Traces to docs/data/traces/manifesto.json: hash, size, prompts and stops.

    uv run python tools/trace_manifest.py D:/reator-engine-data/traces/olmoe-q8.rtrace ...

An entry with the same file name is replaced. --check compares instead of writing and fails
if a Trace no longer matches its entry.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from reator_engine.trace import read_trace

sys.path.insert(0, str(Path(__file__).parent))
from record_traces import done_lines

MANIFEST = Path(__file__).resolve().parents[1] / "docs/data/traces/manifesto.json"


def entry(path: Path) -> dict:
    t = read_trace(path)
    done = done_lines(path)
    gen = [d["n_gen"] for d in done]
    with path.open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    return {
        "file": path.name,
        "bytes": path.stat().st_size,
        "sha256": sha,
        "model": t.meta["model"],
        "llama_cpp_commit": t.meta["llama_cpp_commit"],
        "sampling": t.meta["sampling"],
        "prompts": len(done),
        "rows": len(t.phase),
        "decode_rows": int(t.decode_mask().sum()),
        "generated_tokens_mean": round(sum(gen) / len(gen), 2),
        "stopped_before_128": sum(g < 128 for g in gen),
        "stopped_by_eog": sum(d["stop"] == "eog" for d in done),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("traces", type=Path, nargs="+")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    known = {e["file"]: e for e in json.loads(MANIFEST.read_text("utf-8"))}
    bad = 0
    for path in a.traces:
        e = entry(path)
        if a.check:
            diff = [k for k in e if known.get(path.name, {}).get(k) != e[k]]
            print(f"{path.name}: {'confere' if not diff else 'difere em ' + ', '.join(diff)}")
            bad += bool(diff)
        else:
            known[path.name] = e
            print(json.dumps(e, indent=2, ensure_ascii=False))
    if not a.check:
        text = json.dumps(list(known.values()), indent=2, ensure_ascii=False) + "\n"
        MANIFEST.write_text(text, encoding="utf-8", newline="\n")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
