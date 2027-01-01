"""The fixed criterion of docs/PLANO-fase-1-5.md, as tools/report_fase15.py reads it."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from report_fase15 import BUDGETS, SCALES, criterion


def grid(value):
    return {
        (d, s, b): {f: value(d, s, b) for f in range(5)}
        for d in ("NVMe", "SATA", "HD")
        for s in SCALES
        for b in BUDGETS
    }


LRU, BELADY = grid(lambda d, s, b: 1.0), grid(lambda d, s, b: 0.6)


def test_a_policy_that_meets_every_condition_passes():
    r = criterion(grid(lambda d, s, b: 0.75), LRU, BELADY)
    assert r["passes"] and r["a_budgets"] == [5.0, 10.0, 15.0, 20.0, 30.0]


@pytest.mark.parametrize(
    "value, failing",
    [
        (lambda d, s, b: 0.75 if b == 5 else 0.99, "a"),  # only one budget
        (lambda d, s, b: 0.95 if d == "SATA" else 0.75, "b"),
        (lambda d, s, b: 1.03 if (d, s, b) == ("HD", 2.0, 50.0) else 0.75, "c"),
        (lambda d, s, b: 0.83, "d"),  # 17 % gain but 0.43 of the way to Belady
    ],
)
def test_one_broken_condition_fails_the_criterion(value, failing):
    r = criterion(grid(value), LRU, BELADY)
    assert not r["passes"]
    assert [x for x in "abcd" if not r[x]] == [failing]


def test_the_margin_counts():
    t = grid(lambda d, s, b: 0.84)  # 16 % mean gain, but noisy across folds
    for folds in t.values():
        for f in folds:
            folds[f] += 0.02 * (f - 2)
    assert criterion(t, LRU, BELADY)["a_budgets"] == []
