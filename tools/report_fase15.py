"""Phase 1.5 report: policy table, criterion and mmap vs direct reads.

    uv run python tools/report_fase15.py --compute-ms 80 \
        --out docs/data/simulacoes/fase-1-5/relatorio

Part 2 times are rebuilt from bytes: without pre-load, seconds per token = compute + demand
bytes / bandwidth (tests/test_cache_policies.py pins it). Part 3 (pre-load) rows are
simulated times, one CSV per disk, compared with LRU and Belady at the same bandwidth and
compute. The criterion is the fixed one of docs/PLANO-fase-1-5.md.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from simulate import bandwidth_from

D = Path("docs/data/simulacoes/fase-1-5")
DISK = Path("docs/data/disco")
BUDGETS = (5.0, 10.0, 15.0, 20.0, 30.0, 40.0, 50.0)
SCALES = (0.5, 1.0, 2.0)
CRITERION_BUDGETS = (5.0, 10.0, 15.0, 20.0, 30.0)


def read_csv(p: Path) -> list[dict]:
    with p.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def paired(policy: dict[int, float], base: dict[int, float]) -> tuple[float, float]:
    """Mean and standard deviation over folds of 1 - policy / base."""
    g = [1 - policy[f] / base[f] for f in sorted(policy)]
    return st.fmean(g), st.stdev(g)


def criterion(t: dict, lru: dict, belady: dict) -> dict:
    """`t`, `lru`, `belady`: (disk, scale, budget) -> {fold: seconds per token}."""

    def passes(disk: str, goal: float) -> set[float]:
        ok = set()
        for b in CRITERION_BUDGETS:
            m, s = paired(t[disk, 1.0, b], lru[disk, 1.0, b])
            if m - 2 * s >= goal:
                ok.add(b)
        return ok

    def fraction(b: float) -> float:
        k = ("NVMe", 1.0, b)
        return st.fmean((lru[k][f] - t[k][f]) / (lru[k][f] - belady[k][f]) for f in t[k])

    a, sata = passes("NVMe", 0.15), passes("SATA", 0.10)
    worst = min(((paired(t[k], lru[k])[0], k) for k in t), key=lambda x: x[0])
    frac = {b: fraction(b) for b in CRITERION_BUDGETS}
    res = {
        "a_budgets": sorted(a),
        "a": len(a) >= 2,
        "b": bool(a) and a <= sata,
        "b_budgets": sorted(sata),
        "c_worst_gain": worst[0],
        "c_worst_case": list(worst[1]),
        "c": worst[0] >= -0.02,
        "c_scenarios": len(t),
        "d_fraction": {str(b): v for b, v in frac.items()},
        "d": bool(a) and all(frac[b] >= 0.5 for b in a),
    }
    res["passes"] = all(res[x] for x in "abcd")
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--compute-ms", type=float, required=True, help="clean compute, Q3_K_S")
    ap.add_argument("--out", type=Path, required=True, help="folder")
    ap.add_argument(
        "--no-preload",
        action="store_true",
        help="leave Part 3 out (its times were simulated with one compute only)",
    )
    a = ap.parse_args()
    c = a.compute_ms / 1e3

    rows = [
        r
        for r in read_csv(D / "qwen3-30b-q3ks-parte2.csv")
        if not r["policy"].startswith("per-layer:prop")
    ] + read_csv(D / "qwen3-30b-q3ks-parte2-prop.csv")
    bw = {
        "NVMe": float(rows[0]["bandwidth_mbps"]) * 1e6,
        "SATA": bandwidth_from(DISK / "2026-12-14-sata-qwen3-30b-q3ks.json", "gguf", 8)[1],
        "HD": 100e6,
    }
    nbytes: dict = defaultdict(dict)
    for r in rows:
        nbytes[r["policy"], float(r["budget_pct"])][int(r["fold"])] = float(
            r["demand_bytes_per_token"]
        )

    def times(policy: str) -> dict:
        return {
            (d, s, b): {f: c * s + v / bw[d] for f, v in nbytes[policy, b].items()}
            for d in bw
            for s in SCALES
            for b in BUDGETS
        }

    lru, belady = times("lru"), times("belady")
    t = {p: times(p) for p in dict.fromkeys(r["policy"] for r in rows) if p not in ("belady",)}
    extra: dict = defaultdict(lambda: defaultdict(dict))
    for p in [] if a.no_preload else sorted(D.glob("qwen3-30b-q3ks-parte3-*.csv")):
        disk = {"nvme": "NVMe", "sata": "SATA", "hd": "HD"}[p.stem.rsplit("-", 1)[1]]
        for r in read_csv(p):
            if abs(float(r["bandwidth_mbps"]) * 1e6 - bw[disk]) > 1:
                raise SystemExit(f"{p}: banda diferente da Parte 2")
            scale = float(r["compute_scale"])
            if abs(float(r["compute_ms_per_token"]) - a.compute_ms * scale) > 1e-6:
                raise SystemExit(f"{p}: cálculo diferente de --compute-ms")
            key = (disk, scale, float(r["budget_pct"]))
            extra[r["policy"]][key][int(r["fold"])] = float(r["seconds_per_token"])
    t.update({p: dict(v) for p, v in extra.items()})

    table = []
    for p, tp in t.items():
        for k, folds in tp.items():
            m, s = paired(folds, lru[k])
            fr = st.fmean((lru[k][f] - folds[f]) / (lru[k][f] - belady[k][f]) for f in folds)
            table.append(
                {
                    "policy": p,
                    "disk": k[0],
                    "compute_scale": k[1],
                    "budget_pct": k[2],
                    "ms_per_token": st.fmean(folds.values()) * 1e3,
                    "gain": m,
                    "std": s,
                    "lower": m - 2 * s,
                    "fraction_lru_belady": fr,
                }
            )
    crit = {}
    for p, tp in t.items():
        if p == "lru" or not all(
            ("NVMe", 1.0, b) in tp and ("SATA", 1.0, b) in tp for b in BUDGETS
        ):
            continue
        crit[p] = criterion(tp, lru, belady)

    mm = {}
    for disk, f in (
        ("NVMe", "2026-12-14-mmap-qwen3-30b-q4km.json"),
        ("SATA", "2026-12-14-mmap-sata-qwen3-30b-q4km.json"),
    ):
        res = json.loads((DISK / f).read_text(encoding="utf-8"))["results"]
        mm[disk] = {r["processes"]: r["mb_per_s_all"] * 1e6 for r in res}
    replay = json.loads(
        (DISK / "2027-01-01-nvme-replay-qwen3-30b-q3ks.json").read_text(encoding="utf-8")
    )
    batched = {r["budget_pct"]: r["mb_per_s"] * 1e6 for r in replay["rows"]}
    direct = []
    for disk in ("NVMe", "SATA"):
        for b in BUDGETS:
            v = nbytes["lru", b]
            db = batched[b] if disk == "NVMe" else bw["SATA"]
            row = {"disk": disk, "budget_pct": b, "direct_mbps": db / 1e6}
            tb = {f: c + x / db for f, x in v.items()}
            row["direct_ms"] = st.fmean(tb.values()) * 1e3
            for procs, mbps in mm[disk].items():
                ta = {f: c + x / mbps for f, x in v.items()}
                row[f"mmap{procs}_ms"] = st.fmean(ta.values()) * 1e3
                row[f"time_saved_vs_mmap{procs}"] = paired(tb, ta)[0]
            # The same disk work with the best cache of Part 2 on top of the direct reader.
            tc = {f: c + x / db for f, x in nbytes["per-layer:prop:lfu", b].items()}
            row["direct_prop_lfu_ms"] = st.fmean(tc.values()) * 1e3
            ta = {f: c + x / mm[disk][6] for f, x in v.items()}
            row["prop_lfu_time_saved_vs_mmap6"] = paired(tc, ta)[0]
            direct.append(row)

    a.out.mkdir(parents=True, exist_ok=True)
    doc = {
        "compute_ms_per_token": a.compute_ms,
        "bandwidth_mbps": {k: v / 1e6 for k, v in bw.items()},
        "criterion": crit,
        "direct_vs_mmap": direct,
        "command": "uv run python " + " ".join(sys.argv),
    }
    (a.out / "criterio.json").write_text(
        json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    with (a.out / "politicas.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    for disk in bw:
        print(f"\n{disk}, cálculo x1: ganho de tempo vs LRU (média - 2 desvios)")
        for p in t:
            g = {
                x["budget_pct"]: x
                for x in table
                if (x["policy"], x["disk"], x["compute_scale"]) == (p, disk, 1.0)
            }
            if g:
                print(
                    f"  {p:22s}"
                    + " ".join(
                        f"{g[b]['gain'] * 100:6.1f}({g[b]['lower'] * 100:5.1f})"
                        for b in BUDGETS
                        if b in g
                    )
                )
    print("\ncritério:")
    for p, x in crit.items():
        print(
            f"  {p:22s} passa={x['passes']} a={x['a_budgets']} b={x['b']} "
            f"c={x['c_worst_gain'] * 100:.1f}% d={x['d']}"
        )
    print("\nleitura direta (b) vs mmap (a), LRU:")
    for r in direct:
        print(
            "  "
            + ", ".join(
                f"{k}={v:.3g}" if isinstance(v, float) else f"{k}={v}" for k, v in r.items()
            )
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
