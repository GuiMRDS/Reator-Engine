"""Turn simulate.py CSVs into tables, charts and the decision-criterion check.

    uv run python tools/report.py docs/data/simulacoes/X.csv --out docs/data/relatorio/X

Writes into --out:
    tabelas.md         mean ± standard deviation across folds, per policy and budget
    criterio.json      the Phase 1 criterion per budget (docs/PLANO-fase-1.md)
    *.png              charts, each drawn from the same aggregated rows as the tables

No number is typed by hand: everything comes from the CSV rows. The "best graph" at a
budget is the graph policy with the largest mean gain over LRU across folds; picking it on
the same folds it is measured on flatters it slightly, so the margin is also shown for
every graph policy in tabelas.md.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

# Groups of rows that are one experiment (everything but policy, budget and fold).
CONFIG_KEYS = ("model", "disk", "pattern", "compute_scale", "prefetch_area", "reset_per_prompt")
METRICS = (
    "hit_rate",
    "late_rate",
    "bytes_per_token",
    "seconds_per_token",
    "stall_seconds_per_token",
    "hidden_read_fraction",
    "prefetch_precision",
    "prefetch_coverage",
    "wasted_bytes_per_token",
)
BYTES_GAIN_GOAL = 0.20
HIDDEN_GOAL = 0.30
SIGMAS = 2.0


def is_graph(policy: str) -> bool:
    return policy.startswith(("graph", "profile"))


def label_of(policy: str) -> str:
    fixed = {
        "lru": "LRU",
        "belady": "Belady (teto)",
        "belady-bypass": "Belady c/ recusa (teto)",
        "pop": "Popularidade",
        "pop50": "Popularidade 50 % + LRU",
        "oracle": "Pré-carga perfeita (teto)",
    }
    if policy in fixed:
        return fixed[policy]
    head, links, *rest = policy.split(":")
    name = {"graph": "Grafo", "profile": "Grafo + perfil", "profile-detect": "Grafo + perfil det."}
    return f"{name[head]} {links} {' '.join(rest)}"


def _num(v: str) -> float | None:
    if v in ("", "None"):
        return None
    try:
        return float(v)
    except ValueError:
        return None


def load_rows(paths: list[Path]) -> list[dict]:
    rows = []
    for p in paths:
        with p.open(encoding="utf-8") as f:
            rows.extend(csv.DictReader(f))
    return rows


def config_of(row: dict) -> tuple:
    return tuple(row.get(k, "") for k in CONFIG_KEYS)


def aggregate(rows: list[dict]) -> dict:
    """(config, policy, budget) -> {metric: (mean, std, n)} plus budget/trunk sizes."""
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        groups[(config_of(r), r["policy"], float(r["budget_pct"]))].append(r)
    out = {}
    for key, rs in groups.items():
        agg: dict = {
            "budget_gb": float(rs[0]["budget_gb"]),
            "trunk_gb": float(rs[0].get("trunk_gb") or 0.0),
            "folds": len(rs),
        }
        for m in METRICS:
            vals = [x for x in (_num(r.get(m, "")) for r in rs) if x is not None]
            agg[m] = _mean_std(vals) if vals else (None, None)
        out[key] = agg
    return out


def paired_gains(rows: list[dict], metric: str = "bytes_per_token") -> dict:
    """(config, policy, budget) -> per-fold gains 1 - policy / LRU on the same fold."""
    lru: dict[tuple, float] = {}
    for r in rows:
        if r["policy"] == "lru":
            lru[(config_of(r), float(r["budget_pct"]), r["fold"])] = float(r[metric])
    gains: dict[tuple, list[float]] = defaultdict(list)
    for r in rows:
        base = lru.get((config_of(r), float(r["budget_pct"]), r["fold"]))
        if base:
            gains[(config_of(r), r["policy"], float(r["budget_pct"]))].append(
                1.0 - float(r[metric]) / base
            )
    return gains


def _mean_std(v: list[float]) -> tuple[float, float]:
    return float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else 0.0


def criterion(rows: list[dict], config: tuple, ram_gb: float) -> dict:
    """The Phase 1 criterion for one experiment, per budget that fits the machine."""
    gains = paired_gains(rows)
    hidden: dict[tuple, list[float]] = defaultdict(list)
    for r in rows:
        v = _num(r.get("hidden_read_fraction", ""))
        if config_of(r) == config and v is not None:
            hidden[(r["policy"], float(r["budget_pct"]))].append(v)
    agg = aggregate([r for r in rows if config_of(r) == config])
    budgets = sorted({b for (c, _, b) in agg if c == config})
    out = []
    for b in budgets:
        any_row = next(v for (c, _, bb), v in agg.items() if c == config and bb == b)
        fits = any_row["trunk_gb"] + any_row["budget_gb"] <= ram_gb
        cands = [p for (c, p, bb) in gains if c == config and bb == b and is_graph(p)]
        if not cands:
            continue
        best = max(cands, key=lambda p: np.mean(gains[(config, p, b)]))
        g_mean, g_std = _mean_std(gains[(config, best, b)])
        best_h = max(cands, key=lambda p: np.mean(hidden[(p, b)]) if hidden[(p, b)] else -1)
        h_mean, h_std = _mean_std(hidden[(best_h, b)]) if hidden[(best_h, b)] else (0.0, 0.0)
        bytes_ok = g_mean >= BYTES_GAIN_GOAL and g_mean > SIGMAS * g_std
        hidden_ok = h_mean >= HIDDEN_GOAL and h_mean > SIGMAS * h_std
        out.append(
            {
                "budget_pct": b,
                "budget_gb": any_row["budget_gb"],
                "trunk_gb": any_row["trunk_gb"],
                "fits_machine": fits,
                "best_graph_bytes": best,
                "bytes_gain_mean": g_mean,
                "bytes_gain_std": g_std,
                "bytes_ok": bytes_ok,
                "best_graph_hidden": best_h,
                "hidden_mean": h_mean,
                "hidden_std": h_std,
                "hidden_ok": hidden_ok,
                "passes": fits and (bytes_ok or hidden_ok),
            }
        )
    return {
        "config": dict(zip(CONFIG_KEYS, config, strict=True)),
        "ram_gb": ram_gb,
        "goals": {"bytes_gain": BYTES_GAIN_GOAL, "hidden": HIDDEN_GOAL, "sigmas": SIGMAS},
        "budgets": out,
        "passes": any(x["passes"] for x in out),
    }


# --- output -------------------------------------------------------------------------


def _fmt(v: tuple, scale: float = 1.0, digits: int = 1, pct: bool = False) -> str:
    mean, std = v
    if mean is None:
        return "—"
    k = 100.0 if pct else scale
    return f"{mean * k:.{digits}f} ± {std * k:.{digits}f}"


def config_title(config: tuple) -> str:
    c = dict(zip(CONFIG_KEYS, config, strict=True))
    bits = [c["model"], c["disk"], f"padrão {c['pattern']}", f"cálculo x{c['compute_scale']}"]
    if float(c["prefetch_area"] or 0):
        bits.append(f"área de pré-carga {float(c['prefetch_area']) * 100:.0f} %")
    if c["reset_per_prompt"] in ("True", "true", "1"):
        bits.append("cache zerado por prompt")
    return " · ".join(bits)


def tables_md(rows: list[dict], ram_gb: float) -> str:
    agg = aggregate(rows)
    gains = paired_gains(rows)
    configs = sorted({c for (c, _, _) in agg})
    lines = []
    for config in configs:
        lines.append(f"## {config_title(config)}\n")
        policies = list(dict.fromkeys(p for (c, p, _) in agg if c == config))
        budgets = sorted({b for (c, _, b) in agg if c == config})
        lines.append(
            "| Política | Orçamento | GB (+ tronco) | Acerto % | Bytes/token (MB) | "
            "Ganho vs LRU % | Tempo/token (ms) | Leitura escondida % | Precisão % | "
            "Cobertura % |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for b in budgets:
            for p in policies:
                a = agg.get((config, p, b))
                if a is None:
                    continue
                g = gains.get((config, p, b))
                gain = _fmt(_mean_std(g), pct=True) if g and p != "lru" else "—"
                fit = "" if a["trunk_gb"] + a["budget_gb"] <= ram_gb else " ✗"
                lines.append(
                    f"| {label_of(p)} | {b:.0f} % | {a['budget_gb']:.1f} "
                    f"(+{a['trunk_gb']:.1f}){fit} | {_fmt(a['hit_rate'], pct=True)} | "
                    f"{_fmt(a['bytes_per_token'], 1e-6)} | {gain} | "
                    f"{_fmt(a['seconds_per_token'], 1e3)} | "
                    f"{_fmt(a['hidden_read_fraction'], pct=True)} | "
                    f"{_fmt(a['prefetch_precision'], pct=True)} | "
                    f"{_fmt(a['prefetch_coverage'], pct=True)} |"
                )
        lines.append(
            f"\nMédia ± desvio padrão entre as {a['folds']} partes da validação cruzada. "
            f"✗ = orçamento + tronco passa de {ram_gb:g} GB (não cabe na máquina).\n"
        )
    return "\n".join(lines)


# Line colors: categorical slots in fixed order (reference palette, light mode);
# ceilings in neutral grays so they read as references, not competitors.
SERIES = ("#257de0", "#f47230", "#00b894", "#6a4ce2", "#ec4647")
CEILING = {"belady": ("#555555", "--"), "oracle": ("#8a8a8a", ":")}
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def _chart_policies(agg: dict, config: tuple) -> list[str]:
    """LRU, popularity, the two best graph policies, the best profile, then ceilings."""
    present = list(dict.fromkeys(p for (c, p, _) in agg if c == config))

    def score(p: str) -> float:
        return -np.mean([agg[k]["bytes_per_token"][0] for k in agg if k[0] == config and k[1] == p])

    graphs = sorted((p for p in present if p.startswith("graph")), key=score, reverse=True)
    profiles = sorted((p for p in present if p.startswith("profile")), key=score, reverse=True)
    picked = [p for p in ("lru", "pop") if p in present] + graphs[:2] + profiles[:1]
    return picked[: len(SERIES)] + [p for p in CEILING if p in present]


def chart(rows: list[dict], config: tuple, metric: str, ylabel: str, scale: float, path: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    agg = aggregate([r for r in rows if config_of(r) == config])
    policies = _chart_policies(agg, config)
    fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=150)
    fig.patch.set_facecolor("white")
    ends = []
    for i, p in enumerate(p for p in policies if p not in CEILING):
        pts = sorted((b, a[metric]) for (c, pp, b), a in agg.items() if pp == p)
        xs = [b for b, (m, _) in pts if m is not None]
        ys = [m * scale for _, (m, _) in pts if m is not None]
        es = [s * scale for _, (m, s) in pts if m is not None]
        ax.errorbar(xs, ys, yerr=es, color=SERIES[i], lw=2, marker="o", ms=4, capsize=2,
                    label=label_of(p))  # fmt: skip
        ends.append((ys[-1], label_of(p)))
    for p, (color, style) in CEILING.items():
        if p not in policies:
            continue
        pts = sorted((b, a[metric]) for (c, pp, b), a in agg.items() if pp == p)
        xs = [b for b, (m, _) in pts if m is not None]
        ys = [m * scale for _, (m, _) in pts if m is not None]
        ax.plot(xs, ys, color=color, ls=style, lw=1.5, label=label_of(p))
    ax.set_xlabel("Orçamento de cache (% dos Experts roteados)", color=TEXT)
    ax.set_ylabel(ylabel, color=TEXT)
    ax.set_title(config_title(config), fontsize=9, color=MUTED, loc="left")
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bbbbbb")
    ax.tick_params(colors=MUTED)
    ax.legend(frameon=False, fontsize=8, labelcolor=TEXT, loc="best")
    fig.text(0.01, 0.01, "Barras: ± 1 desvio padrão entre as 5 partes.", fontsize=7, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def gain_chart(rows: list[dict], config: tuple, ram_gb: float, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    crit = criterion(rows, config, ram_gb)["budgets"]
    if not crit:
        return
    xs = [c["budget_pct"] for c in crit]
    fig, ax = plt.subplots(figsize=(7.2, 4.0), dpi=150)
    ax.errorbar(xs, [c["bytes_gain_mean"] * 100 for c in crit],
                yerr=[SIGMAS * c["bytes_gain_std"] * 100 for c in crit],
                color=SERIES[0], lw=2, marker="o", ms=4, capsize=3,
                label="Menos bytes lidos que o LRU (melhor grafo)")  # fmt: skip
    ax.errorbar(xs, [c["hidden_mean"] * 100 for c in crit],
                yerr=[SIGMAS * c["hidden_std"] * 100 for c in crit],
                color=SERIES[1], lw=2, marker="s", ms=4, capsize=3,
                label="Tempo de leitura escondido (melhor grafo)")  # fmt: skip
    ax.axhline(BYTES_GAIN_GOAL * 100, color=SERIES[0], lw=1, ls="--")
    ax.axhline(HIDDEN_GOAL * 100, color=SERIES[1], lw=1, ls="--")
    ax.axhline(0, color="#999999", lw=0.8)
    ax.text(xs[-1], BYTES_GAIN_GOAL * 100, " meta 20 %", va="bottom", ha="right", fontsize=8,
            color=TEXT)  # fmt: skip
    ax.text(xs[-1], HIDDEN_GOAL * 100, " meta 30 %", va="bottom", ha="right", fontsize=8,
            color=TEXT)  # fmt: skip
    for c in crit:
        if not c["fits_machine"]:
            ax.axvspan(c["budget_pct"] - 2.5, c["budget_pct"] + 2.5, color="#f2f2f2", zorder=0)
    ax.set_xlabel("Orçamento de cache (% dos Experts roteados)", color=TEXT)
    ax.set_ylabel("%", color=TEXT)
    ax.set_title(config_title(config), fontsize=9, color=MUTED, loc="left")
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=MUTED)
    ax.legend(frameon=False, fontsize=8, labelcolor=TEXT, loc="best")
    fig.text(0.01, 0.01, "Barras: ± 2 desvios padrão entre as partes. Faixa cinza: não cabe "
             f"em {ram_gb:g} GB.", fontsize=7, color=MUTED)  # fmt: skip
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("csv", type=Path, nargs="+")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--ram-gb",
        type=float,
        default=12.0,
        help="budget + trunk must fit here (15.4 GB minus system and compute buffers)",
    )
    ap.add_argument("--no-charts", action="store_true")
    a = ap.parse_args()

    rows = load_rows(a.csv)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "tabelas.md").write_text(tables_md(rows, a.ram_gb), encoding="utf-8")
    configs = sorted({config_of(r) for r in rows})
    crits = [criterion(rows, c, a.ram_gb) for c in configs]
    (a.out / "criterio.json").write_text(
        json.dumps(crits, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    if not a.no_charts:
        for i, c in enumerate(configs):
            tag = "" if len(configs) == 1 else f"-{i}"
            chart(rows, c, "bytes_per_token", "MB lidos do disco por token", 1e-6,
                  a.out / f"bytes-por-token{tag}.png")  # fmt: skip
            chart(rows, c, "seconds_per_token", "Tempo estimado por token (ms)", 1e3,
                  a.out / f"tempo-por-token{tag}.png")  # fmt: skip
            chart(rows, c, "hit_rate", "Acerto no cache (%)", 100,
                  a.out / f"acerto{tag}.png")  # fmt: skip
            gain_chart(rows, c, a.ram_gb, a.out / f"criterio{tag}.png")
    (a.out / "command.txt").write_text(
        "uv run python " + " ".join(sys.argv) + "\n", encoding="utf-8"
    )
    for c in crits:
        print(config_title(tuple(c["config"].values())), "->", "passa" if c["passes"] else "não")
    return 0


if __name__ == "__main__":
    sys.exit(main())
