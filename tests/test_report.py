import importlib.util
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location(
    "report", Path(__file__).parents[1] / "tools" / "report.py"
)
report = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(report)

CONFIG = dict(
    model="m", disk="nvme", pattern="gguf", compute_scale="1.0", prefetch_area="0.0",
    reset_per_prompt="False",
)  # fmt: skip


def row(policy, budget, fold, bytes_per_token, hidden="0.0", budget_gb=1.0, trunk_gb=1.0):
    return {
        **CONFIG,
        "policy": policy,
        "budget_pct": str(budget),
        "fold": str(fold),
        "budget_gb": str(budget_gb),
        "trunk_gb": str(trunk_gb),
        "bytes_per_token": str(bytes_per_token),
        "hidden_read_fraction": hidden,
        "hit_rate": "0.5",
        "seconds_per_token": "0.1",
    }


def config():
    return tuple(CONFIG[k] for k in report.CONFIG_KEYS)


def test_gain_is_paired_by_fold() -> None:
    rows = [row("lru", 10, f, 100 + 50 * f) for f in range(5)]
    rows += [row("graph:next:k8", 10, f, (100 + 50 * f) * 0.7) for f in range(5)]
    g = report.paired_gains(rows)[(config(), "graph:next:k8", 10.0)]
    assert g == pytest.approx([0.3] * 5)  # folds differ a lot, the paired gain does not


def test_criterion_passes_on_a_steady_20_percent_bytes_gain() -> None:
    rows = [row("lru", 10, f, 100) for f in range(5)]
    rows += [row("graph:next:k8", 10, f, 75 + f) for f in range(5)]  # 21-25 % less
    c = report.criterion(rows, config(), ram_gb=12)
    assert c["passes"]
    assert c["budgets"][0]["bytes_ok"] and not c["budgets"][0]["hidden_ok"]


def test_criterion_fails_when_the_gain_is_inside_the_noise() -> None:
    rows = [row("lru", 10, f, 100) for f in range(5)]
    rows += [row("graph:next:k8", 10, f, v) for f, v in enumerate([40, 120, 60, 110, 70])]
    c = report.criterion(rows, config(), ram_gb=12)
    assert c["budgets"][0]["bytes_gain_mean"] >= 0.2
    assert not c["passes"]


def test_criterion_passes_on_hidden_read_time() -> None:
    rows = [row("lru", 10, f, 100) for f in range(5)]
    rows += [row("profile:next:k8", 10, f, 100, hidden=str(0.35 + 0.01 * f)) for f in range(5)]
    c = report.criterion(rows, config(), ram_gb=12)
    assert c["passes"] and c["budgets"][0]["hidden_ok"]


def test_budgets_that_do_not_fit_the_machine_never_pass() -> None:
    rows = [row("lru", 50, f, 100, budget_gb=11, trunk_gb=2) for f in range(5)]
    rows += [row("graph:next:k8", 50, f, 50, budget_gb=11, trunk_gb=2) for f in range(5)]
    c = report.criterion(rows, config(), ram_gb=12)
    assert c["budgets"][0]["bytes_ok"]
    assert not c["budgets"][0]["fits_machine"] and not c["passes"]


def test_non_graph_policies_are_not_candidates() -> None:
    rows = [row("lru", 10, f, 100) for f in range(5)]
    rows += [row("belady", 10, f, 10) for f in range(5)]
    rows += [row("graph:next:k8", 10, f, 99) for f in range(5)]
    c = report.criterion(rows, config(), ram_gb=12)
    assert c["budgets"][0]["best_graph_bytes"] == "graph:next:k8"
    assert not c["passes"]


def test_tables_and_charts_render(tmp_path) -> None:
    rows = [row("lru", b, f, 100) for b in (5, 10) for f in range(5)]
    rows += [row("graph:next:k8", b, f, 80) for b in (5, 10) for f in range(5)]
    rows += [row("belady", b, f, 60) for b in (5, 10) for f in range(5)]
    md = report.tables_md(rows, 12)
    assert "| Grafo next k8 | 10 % |" in md
    report.chart(rows, config(), "bytes_per_token", "MB", 1e-6, tmp_path / "a.png")
    report.gain_chart(rows, config(), 12, tmp_path / "b.png")
    assert (tmp_path / "a.png").stat().st_size > 0
    assert (tmp_path / "b.png").stat().st_size > 0
