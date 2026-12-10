from collections import Counter, OrderedDict

import numpy as np
import pytest

from reator_engine.policies import (
    LRU,
    Belady,
    Graph,
    GraphProfile,
    OracleNext,
    Policy,
    Popularity,
)
from reator_engine.sim import CostModel, PromptRun, simulate

SIZE = 100
FAST = CostModel(bandwidth_bps=1e12, compute_s_per_layer=1.0)


def run_of(decode, task="codigo", prefill=None) -> PromptRun:
    decode = np.asarray(decode, dtype=np.uint16)
    pre = (
        np.zeros((0, *decode.shape[1:]), dtype=np.uint16)
        if prefill is None
        else np.asarray(prefill, np.uint16)
    )
    return PromptRun(
        task=task, prefill=pre, decode=decode, decode_weights=np.ones(decode.shape, np.float32)
    )


def flat(seq, n_experts):
    """A single-layer, top-1 trace: each token asks for one Expert."""
    return run_of([[[e]] for e in seq]), n_experts


# --- reference implementations, from kimi-k3-in-c tools/sim_cache.py ---------------


def kimi_lru(trace, cap):
    seen, hits = OrderedDict(), 0
    for k in trace:
        if k in seen:
            seen.move_to_end(k)
            hits += 1
        else:
            if len(seen) >= cap:
                seen.popitem(last=False)
            seen[k] = 1
    return hits


def kimi_belady(trace, cap):
    n = len(trace)
    nxt, last = [n] * n, {}
    for i in range(n - 1, -1, -1):
        nxt[i] = last.get(trace[i], n)
        last[trace[i]] = i
    resident, hits = {}, 0
    for i, k in enumerate(trace):
        if k in resident:
            hits += 1
            resident[k] = nxt[i]
            continue
        if len(resident) >= cap:
            victim = max(resident, key=resident.get)
            if resident[victim] < nxt[i]:
                continue
            del resident[victim]
        resident[k] = nxt[i]
    return hits


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("cap", [3, 7, 15])
def test_lru_and_belady_match_kimi_sim_cache(seed, cap) -> None:
    rng = np.random.default_rng(seed)
    seq = rng.zipf(1.3, 3000) % 40
    run, E = flat(seq, 40)
    common = dict(n_experts=E, expert_bytes=[SIZE], budget_bytes=cap * SIZE, cost=FAST)
    assert simulate([run], LRU(), **common).hits == kimi_lru(list(seq), cap)
    assert simulate([run], Belady(bypass=True), **common).hits == kimi_belady(list(seq), cap)
    assert simulate([run], Belady(), **common).hits >= simulate([run], LRU(), **common).hits


@pytest.mark.parametrize("seed", [0, 1])
def test_belady_with_top_k_keeps_experts_whose_read_is_in_flight(seed) -> None:
    # Several misses in one layer: the first are still being read when the next one needs
    # room. Belady must pass over them for now without forgetting them, or they become
    # impossible to evict and the cache stops admitting anything.
    rng = np.random.default_rng(seed)
    E, L, k = 32, 4, 4
    decode = np.stack([[rng.choice(E, k, replace=False) for _ in range(L)] for _ in range(400)])
    run = run_of(decode)
    common = dict(n_experts=E, expert_bytes=[SIZE] * L, budget_bytes=40 * SIZE, cost=FAST)
    lru = simulate([run], LRU(), **common).hits
    bel = simulate([run], Belady(), **common).hits
    bypass = simulate([run], Belady(bypass=True), **common).hits
    assert bel > lru
    assert bel >= 0.95 * bypass


def test_cyclic_access_defeats_lru_but_not_belady() -> None:
    run, E = flat(list(range(5)) * 20, 5)
    common = dict(n_experts=E, expert_bytes=[SIZE], budget_bytes=4 * SIZE, cost=FAST)
    assert simulate([run], LRU(), **common).hits == 0
    assert simulate([run], Belady(), **common).hits > 50


def test_a_miss_stalls_for_bytes_over_bandwidth() -> None:
    run, E = flat([0, 0], 2)
    cost = CostModel(bandwidth_bps=50.0, compute_s_per_layer=0.5)
    m = simulate([run], LRU(), n_experts=E, expert_bytes=[SIZE], budget_bytes=SIZE, cost=cost)
    assert (m.misses, m.hits) == (1, 1)
    assert m.stall_s == pytest.approx(2.0)
    assert m.wall_s == pytest.approx(3.0)
    assert m.summary()["hidden_read_fraction"] == pytest.approx(0.0)


def chain_runs(n_tokens, rng, E=8):
    """Two layers, top-1: layer 1 always picks (layer 0's Expert + 3) mod E."""
    a = rng.integers(0, E, n_tokens)
    return run_of(np.stack([a, (a + 3) % E], axis=1)[:, :, None])


def test_graph_learns_a_deterministic_link_and_hides_the_read() -> None:
    rng = np.random.default_rng(0)
    train, test = [chain_runs(300, rng)], [chain_runs(100, rng)]
    g = Graph(k=1)
    g.fit(train, 2, 8)
    cost = CostModel(bandwidth_bps=SIZE / 0.5, compute_s_per_layer=1.0)  # a read: 0.5 s
    common = dict(n_experts=8, expert_bytes=[SIZE, SIZE], budget_bytes=4 * SIZE, cost=cost)
    mg = simulate(test, g, **common)
    ml = simulate(test, LRU(), **common)
    s = mg.summary()
    assert s["prefetch_precision"] == 1.0
    assert s["prefetch_coverage"] > 0.45  # layer 1 is predicted; layer 0 has no incoming link
    assert mg.stall_s < ml.stall_s
    assert s["hidden_read_fraction"] > 0.4


def test_useless_prefetch_is_counted_as_waste_and_costs_disk_time() -> None:
    rng = np.random.default_rng(1)
    g = Graph(k=1)
    g.fit([chain_runs(300, rng)], 2, 8)
    # test data breaks the link: layer 1 picks (a + 5) instead of (a + 3)
    a = rng.integers(0, 8, 100)
    test = [run_of(np.stack([a, (a + 5) % 8], axis=1)[:, :, None])]
    cost = CostModel(bandwidth_bps=SIZE / 0.5, compute_s_per_layer=0.1)
    common = dict(n_experts=8, expert_bytes=[SIZE, SIZE], budget_bytes=3 * SIZE, cost=cost)
    mg, ml = simulate(test, g, **common), simulate(test, LRU(), **common)
    assert mg.summary()["prefetch_precision"] < 0.2
    assert mg.prefetch_wasted_bytes > 0
    assert mg.bytes_demand + mg.bytes_prefetch > ml.bytes_demand


def test_prefetched_reads_are_never_double_counted() -> None:
    rng = np.random.default_rng(2)
    g = Graph(k=1)
    g.fit([chain_runs(200, rng)], 2, 8)
    test = [chain_runs(50, rng)]
    slow = CostModel(bandwidth_bps=SIZE / 5.0, compute_s_per_layer=0.01)  # demand catches pre-loads
    m = simulate(test, g, n_experts=8, expert_bytes=[SIZE, SIZE], budget_bytes=16 * SIZE, cost=slow)
    distinct = len({(layer, int(e)) for layer in range(2) for e in test[0].decode[:, layer, 0]})
    assert m.bytes_demand + m.bytes_prefetch <= distinct * SIZE + m.prefetch_wasted_bytes


class _Flood(Policy):
    """Pre-loads `n` Experts of the next layer that are never used (ids >= E // 2)."""

    name = "flood"

    def __init__(self, n: int, E: int) -> None:
        self.n, self.E = n, E

    def prefetch(self, layer, chosen, t, weights, phase):
        nxt = (layer + 1) % 2
        return [nxt * self.E + self.E // 2 + i for i in range(self.n)]


def test_stale_pre_loads_are_cancelled_instead_of_read_late() -> None:
    # 8 useless pre-loads per layer on a disk that reads one Expert per layer: most must be
    # dropped at their deadline, and the ones read never delay a demand read.
    rng = np.random.default_rng(3)
    test = [run_of(rng.integers(0, 4, (300, 2, 1)))]
    cost = CostModel(bandwidth_bps=SIZE / 1.0, compute_s_per_layer=1.0)
    common = dict(n_experts=16, expert_bytes=[SIZE, SIZE], budget_bytes=12 * SIZE, cost=cost)
    m = simulate(test, _Flood(8, 16), **common)
    assert m.prefetch_issued <= 300 * 2  # at most one read fits in each layer's compute
    assert m.prefetch_cancelled > 4 * m.prefetch_issued
    assert m.stall_s == pytest.approx(m.misses * 1.0)


def test_a_requested_pre_load_that_has_not_started_is_a_miss() -> None:
    class Ask(Policy):
        name = "ask"

        def prefetch(self, layer, chosen, t, weights, phase):
            return [1 * 4 + 2] if layer == 0 else []  # layer 1, Expert 2: will be used

    # A busy disk: the demand read of layer 0 holds it, so the pre-load is still queued
    # when layer 1 asks for Expert 2.
    test = [run_of([[[0], [2]]])]
    cost = CostModel(bandwidth_bps=SIZE / 10.0, compute_s_per_layer=0.0)
    m = simulate(
        test, Ask(), n_experts=4, expert_bytes=[SIZE, SIZE], budget_bytes=4 * SIZE, cost=cost
    )
    assert (m.hits, m.late, m.misses) == (0, 0, 2)
    assert m.prefetch_issued == 0 and m.bytes_prefetch == 0
    assert m.bytes_demand == 2 * SIZE


def test_popularity_pins_the_most_used_and_reads_each_once() -> None:
    train = [run_of([[[0]], [[0]], [[0]], [[1]], [[1]], [[2]]])]
    p = Popularity()
    p.fit(train, 1, 4)
    assert p.pinned_keys(2 * SIZE, [SIZE] * 4, 4, 1) == {0, 1}
    m = simulate(
        [run_of([[[0]], [[1]], [[0]], [[3]], [[3]]])],
        p,
        n_experts=4,
        expert_bytes=[SIZE],
        budget_bytes=2 * SIZE,
        cost=FAST,
    )
    assert (m.hits, m.misses) == (1, 4)  # 0 and 1 read once; 3 never cached


def test_profile_only_warms() -> None:
    train = [run_of([[[0]], [[1]]], task="codigo"), run_of([[[2]], [[3]]], task="conversa")]
    gp = GraphProfile(k=1)
    gp.fit(train, 1, 4)
    test = [run_of([[[0]], [[1]], [[3]]], task="codigo")]
    m = simulate(test, gp, n_experts=4, expert_bytes=[SIZE], budget_bytes=2 * SIZE, cost=FAST)
    assert m.warm_bytes == 2 * SIZE
    assert (m.hits, m.misses) == (2, 1)  # 3 is outside the profile and still served


def test_detected_profile_picks_the_task_from_the_prefill() -> None:
    train = [
        run_of([[[0]]], task="codigo", prefill=[[[0]], [[1]]]),
        run_of([[[2]]], task="conversa", prefill=[[[2]], [[3]]]),
    ]
    gp = GraphProfile(k=1, detect=True)
    gp.fit(train, 1, 4)
    test = [run_of([[[2]]], task="codigo", prefill=[[[3]], [[2]]])]
    simulate(test, gp, n_experts=4, expert_bytes=[SIZE], budget_bytes=2 * SIZE, cost=FAST)
    assert gp.last_detected == "conversa"


def test_detected_profile_without_training_prompts_warms_nothing() -> None:
    gp = GraphProfile(k=1, detect=True)
    gp.fit([], 1, 4)
    test = [run_of([[[2]]], prefill=[[[3]]])]
    m = simulate(test, gp, n_experts=4, expert_bytes=[SIZE], budget_bytes=2 * SIZE, cost=FAST)
    assert gp.last_detected is None
    assert m.summary()["warm_bytes"] == 0


def test_oracle_prefetch_hides_everything_when_compute_covers_the_read() -> None:
    rng = np.random.default_rng(3)
    test = [chain_runs(50, rng)]
    cost = CostModel(bandwidth_bps=SIZE / 0.5, compute_s_per_layer=1.0)
    m = simulate(
        test, OracleNext(), n_experts=8, expert_bytes=[SIZE, SIZE], budget_bytes=4 * SIZE, cost=cost
    )
    s = m.summary()
    assert s["prefetch_precision"] == 1.0
    assert m.stall_s <= 0.5 + 1e-9  # only the very first Expert waits


def test_prefill_rows_are_not_measured() -> None:
    run = run_of([[[1]]], prefill=[[[0]], [[0]], [[0]]])
    m = simulate([run], LRU(), n_experts=2, expert_bytes=[SIZE], budget_bytes=2 * SIZE, cost=FAST)
    assert (m.tokens, m.accesses) == (1, 1)


def test_graph_counts_edges() -> None:
    g = Graph(k=2, links=("next", "token"))
    g.fit([run_of([[[0], [1]], [[0], [2]], [[3], [1]]])], 2, 4)
    nxt = g.mats["next"][0]
    assert (nxt[0, 1], nxt[0, 2], nxt[3, 1]) == (1, 1, 1)
    tok = g.mats["token"]
    assert tok[0][0, 0] == 1 and tok[0][0, 3] == 1 and tok[1][1, 2] == 1
    keys = list(g.prefetch(0, np.array([0]), 0, np.ones((1, 2, 1)), "decode"))
    assert Counter(k // 4 for k in keys) == Counter({1: 2, 0: 2})
