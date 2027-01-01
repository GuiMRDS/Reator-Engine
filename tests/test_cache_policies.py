"""Phase 1.5 cache policies: realizability, correctness against references, invariants."""

from collections import OrderedDict

import numpy as np
import pytest

from reator_engine.cache_policies import (
    ARC,
    CachePolicy,
    ConfidentPreload,
    CycleAware,
    GraphEvict,
    LFUDecay,
    LRUScore,
    PerLayer,
    lru_hit_curves,
)
from reator_engine.policies import LRU
from reator_engine.sim import CostModel, PromptRun, simulate

SIZE = 100
FAST = CostModel(bandwidth_bps=1e12, compute_s_per_layer=1.0)
SLOW = CostModel(bandwidth_bps=1e3, compute_s_per_layer=0.01)


def run_of(decode, task="codigo") -> PromptRun:
    decode = np.asarray(decode, dtype=np.uint16)
    return PromptRun(
        task=task,
        prefill=np.zeros((0, *decode.shape[1:]), dtype=np.uint16),
        decode=decode,
        decode_weights=np.ones(decode.shape, np.float32),
    )


def random_runs(seed, n_runs=4, tokens=60, L=4, E=16, k=3, task="codigo"):
    rng = np.random.default_rng(seed)
    # skewed, sticky routing so the policies have something to learn
    w = rng.dirichlet(np.full(E, 0.3), size=L)
    runs = []
    for _ in range(n_runs):
        rows = np.zeros((tokens, L, k), dtype=np.uint16)
        for t in range(tokens):
            for layer in range(L):
                if t and rng.random() < 0.5:
                    rows[t, layer] = rows[t - 1, layer]
                else:
                    rows[t, layer] = rng.choice(E, size=k, replace=False, p=w[layer])
        runs.append(run_of(rows, task))
    return runs


def ALL(train):
    out = [
        LFUDecay(8),
        ARC(),
        PerLayer("fixed", "lru"),
        PerLayer("prop", "lru"),
        PerLayer("prop", "lfu"),
        CycleAware(),
        GraphEvict(0.2),
        GraphEvict(0.2, cycle=True),
    ]
    return _fit(out, train)


def PRELOAD(train):
    return _fit(
        [
            ConfidentPreload(k=4),
            ConfidentPreload(k=2, strict=False),
            ConfidentPreload(theta=0.3, strict=False),
        ],
        train,
    )


def _fit(out, train):
    for p in out:
        p.fit(train, train[0].decode.shape[1], 16)
    return out


class _Log(CachePolicy):
    """Wraps a policy and records (step, key) of every eviction it chooses."""

    def __init__(self, inner):
        self.inner, self.name, self.log = inner, inner.name, []

    def __getattr__(self, a):
        return getattr(self.inner, a)

    def reset_cache(self, L, E, size_of):
        self.inner.reset_cache(L, E, size_of)

    def layer_caps(self, cap, size_of, L, E):
        return self.inner.layer_caps(cap, size_of, L, E)

    def observe(self, layer, chosen, t, phase, step):
        self.step = step
        self.inner.observe(layer, chosen, t, phase, step)

    def start_prompt(self, task):
        self.inner.start_prompt(task)

    def on_access(self, k, resident):
        self.inner.on_access(k, resident)

    def on_insert(self, k, prefetch):
        self.inner.on_insert(k, prefetch)

    def on_evict(self, k):
        self.log.append((self.step, k))
        self.inner.on_evict(k)

    def victim(self, can_evict, need_layer):
        return self.inner.victim(can_evict, need_layer)


def _sim(runs, pol, budget_slots, cost=FAST, E=16):
    L = runs[0].decode.shape[1]
    return simulate(
        runs, pol, n_experts=E, expert_bytes=[SIZE] * L, budget_bytes=budget_slots * SIZE, cost=cost
    )


@pytest.mark.parametrize("i", range(8))
def test_decisions_never_depend_on_the_future(i):
    """Realizability: change the Trace after token T; every eviction up to T is identical."""
    train = random_runs(1)
    test = random_runs(2, n_runs=2)
    T = 30
    other = [run_of(r.decode.copy()) for r in test]
    rng = np.random.default_rng(9)
    for r in other[1:]:
        r.decode[:] = rng.integers(0, 16, size=r.decode.shape)  # a whole future prompt
    other[0].decode[T:] = rng.integers(0, 16, size=other[0].decode[T:].shape)
    a = _Log(ALL(train)[i])
    b = _Log(ALL(train)[i])
    _sim(test, a, budget_slots=10)
    _sim(other, b, budget_slots=10)
    L = test[0].decode.shape[1]
    cut = T * L  # steps of the first T tokens of the first prompt
    before_a = [e for e in a.log if e[0] < cut]
    before_b = [e for e in b.log if e[0] < cut]
    assert before_a and before_a == before_b


@pytest.mark.parametrize("i", range(8))
def test_every_policy_respects_the_budget_and_counts_every_access(i):
    train = random_runs(3)
    test = random_runs(4, n_runs=2)
    m = _sim(test, ALL(train)[i], budget_slots=24, cost=SLOW)
    assert m.hits + m.late + m.misses == m.accesses == sum(r.decode.size for r in test)
    assert 0 < m.hits < m.accesses


def test_large_budget_every_policy_only_misses_cold():
    train = random_runs(5)
    test = random_runs(6, n_runs=2)
    distinct = len(
        {(layer, int(e)) for r in test for layer in range(4) for e in r.decode[:, layer].ravel()}
    )
    for pol in ALL(train):
        m = _sim(test, pol, budget_slots=64)
        assert m.misses == distinct, pol.name


def _ref_lru_single_layer(seq, cap):
    lru, hits = OrderedDict(), 0
    for e in seq:
        if e in lru:
            hits += 1
            lru.move_to_end(e)
        else:
            if len(lru) >= cap:
                lru.popitem(last=False)
            lru[e] = None
    return hits


def test_lru_score_matches_lru_on_top1():
    rng = np.random.default_rng(0)
    seq = rng.integers(0, 12, size=400)
    run = run_of([[[e]] for e in seq])
    pol = LRUScore()
    m = _sim([run], pol, budget_slots=5)
    assert m.hits == _ref_lru_single_layer(seq.tolist(), 5) == _sim([run], LRU(), 5).hits


def _ref_arc(seq, c):
    """Textbook ARC on unit-size pages (Megiddo & Modha, Fig. 4)."""
    T1, T2, B1, B2 = OrderedDict(), OrderedDict(), OrderedDict(), OrderedDict()
    p, hits = 0.0, 0

    def replace(x):
        if T1 and (len(T1) > p or (x in B2 and len(T1) == p)):
            k, _ = T1.popitem(last=False)
            B1[k] = None
        else:
            k, _ = T2.popitem(last=False)
            B2[k] = None

    for x in seq:
        if x in T1:
            hits += 1
            del T1[x]
            T2[x] = None
        elif x in T2:
            hits += 1
            T2.move_to_end(x)
        elif x in B1:
            p = min(c, p + max(len(B2) / len(B1), 1))
            replace(x)
            del B1[x]
            T2[x] = None
        elif x in B2:
            p = max(0, p - max(len(B1) / len(B2), 1))
            replace(x)
            del B2[x]
            T2[x] = None
        else:
            if len(T1) + len(B1) == c:
                if len(T1) < c:
                    B1.popitem(last=False)
                    replace(x)
                else:
                    T1.popitem(last=False)
            elif len(T1) + len(B1) < c and len(T1) + len(T2) + len(B1) + len(B2) >= c:
                if len(T1) + len(T2) + len(B1) + len(B2) == 2 * c:
                    B2.popitem(last=False)
                replace(x)
            T1[x] = None
    return hits


def test_arc_tracks_the_textbook_algorithm():
    """Our ARC is byte-based and runs inside the simulator's make-room loop, so it may differ
    from the textbook case by case; on a long top-1 trace the hit counts must stay close."""
    rng = np.random.default_rng(1)
    seq = np.concatenate(
        [rng.integers(0, 6, 300), rng.integers(0, 40, 300), rng.integers(0, 6, 300)]
    )
    run = run_of([[[e]] for e in seq])
    ours = _sim([run], ARC(), budget_slots=8, E=64).hits
    ref = _ref_arc(seq.tolist(), 8)
    assert abs(ours - ref) <= 0.03 * len(seq)
    assert ours > _sim([run], LRU(), budget_slots=8, E=64).hits  # scan resistance: ARC beats LRU


def test_lfu_decay_keeps_the_frequent_expert_through_a_scan():
    seq = [0, 0, 0, 0, *range(1, 9), 0]
    run = run_of([[[e]] for e in seq])
    m = _sim([run], LFUDecay(1000), budget_slots=2)
    assert m.hits == 3 + 1  # the final 0 hits; LRU would have lost it
    assert _sim([run], LRU(), budget_slots=2).hits == 3


def test_hit_curve_counts_lru_hits_by_slots():
    seq = [0, 1, 0, 2, 1, 0]
    run = run_of([[[e]] for e in seq])
    hits = lru_hit_curves([run], 1, 3)
    for s in range(4):
        assert hits[0, s] == _ref_lru_single_layer(seq, s) if s else hits[0, 0] == 0


def test_proportional_split_gives_more_room_to_the_layer_that_reuses():
    # layer 0 cycles over 6 Experts (needs room), layer 1 always asks for Expert 0
    rows = np.zeros((60, 2, 1), dtype=np.uint16)
    rows[:, 0, 0] = np.arange(60) % 6
    pol = PerLayer("prop", "lru")
    pol.fit([run_of(rows)], 2, 8)
    caps = pol.layer_caps(7 * SIZE, [SIZE] * 16, 2, 8)
    assert caps[0] == 6 * SIZE and caps[1] == 1 * SIZE


def test_proportional_split_does_not_starve_layers_with_bigger_experts():
    # both layers cycle over 4 Experts; layer 1's Experts are 3x bigger. A slot saves as
    # many reads in either layer, and each saved read of layer 1 is 3x the bytes, so with
    # room for everything both layers must get their 4 slots.
    rows = np.zeros((60, 2, 1), dtype=np.uint16)
    rows[:, 0, 0] = np.arange(60) % 4
    rows[:, 1, 0] = np.arange(60) % 4
    pol = PerLayer("prop", "lru")
    pol.fit([run_of(rows)], 2, 8)
    size = [SIZE] * 8 + [3 * SIZE] * 8
    caps = pol.layer_caps(16 * SIZE, size, 2, 8)
    assert caps[0] >= 4 * SIZE and caps[1] >= 4 * 3 * SIZE


def test_graph_evict_keeps_the_expert_the_last_token_predicts():
    # training: Expert 1 is always followed by Expert 2 on the next token
    train = run_of([[[1]], [[2]]] * 30)
    pol = GraphEvict(w=0.1)
    pol.fit([train], 1, 4)
    pol.reset_cache(1, 4, [SIZE] * 4)
    pol.observe(0, np.array([1]), 0, "decode", 0)
    assert pol.p[0, 2] > pol.p[0, 3] and pol.p[0, 2] > 0.8


def test_page_cache_reads_trunk_once_and_experts_by_lru():
    from reator_engine.sim import simulate_page_cache

    # 2 layers, top-1; trunk = 3 chunks of 50 bytes; Experts of 100 bytes
    run = run_of([[[0], [1]], [[0], [1]], [[2], [1]]])
    m = simulate_page_cache(
        [run],
        n_experts=4,
        expert_bytes=[SIZE, SIZE],
        trunk_bytes=150,
        cache_bytes=10_000,
        bandwidth_bps=100.0,
        compute_s_per_layer=1.0,
    )
    # token 1 misses 3 trunk chunks + 2 Experts; token 3 misses Expert 2 of layer 0
    assert m.misses == 6 and m.bytes_demand == 3 * 50 + 3 * SIZE
    assert m.stall_s == pytest.approx((3 * 50 + 3 * SIZE) / 100.0)
    assert m.wall_s == pytest.approx(m.stall_s + 3 * 2 * 1.0)


@pytest.mark.parametrize("i", range(8))
def test_without_preload_time_is_compute_plus_reads(i):
    """No pre-load: decisions ignore the clock, so one run gives every disk and compute.

    Phase 1.5 Part 2 relies on this: seconds per token = compute + demand bytes / bandwidth.
    """
    train = random_runs(1)
    test = random_runs(2, n_runs=2)
    L = test[0].decode.shape[1]
    a = _sim(test, ALL(train)[i], 10, cost=CostModel(1e9, 0.002)).summary()
    b = _sim(test, ALL(train)[i], 10, cost=CostModel(2.5e8, 0.009)).summary()
    assert a["hit_rate"] == b["hit_rate"]
    assert a["demand_bytes_per_token"] == b["demand_bytes_per_token"]
    for s, bw, c in ((a, 1e9, 0.002), (b, 2.5e8, 0.009)):
        expected = s["demand_bytes_per_token"] / bw + c * L
        assert s["seconds_per_token"] == pytest.approx(expected, rel=1e-9)


class _PreloadLog(_Log):
    def prefetch(self, layer, chosen, t, weights, phase):
        keys = list(self.inner.prefetch(layer, chosen, t, weights, phase))
        self.log.extend((self.step, "pre", k) for k in keys)
        return keys


@pytest.mark.parametrize("i", range(3))
def test_preloads_never_depend_on_the_future(i):
    train, test = random_runs(1), random_runs(2, n_runs=1)
    T = 30
    other = [run_of(test[0].decode.copy())]
    other[0].decode[T:] = np.random.default_rng(9).integers(0, 16, size=other[0].decode[T:].shape)
    a, b = _PreloadLog(PRELOAD(train)[i]), _PreloadLog(PRELOAD(train)[i])
    _sim(test, a, budget_slots=40)
    _sim(other, b, budget_slots=40)
    cut = T * test[0].decode.shape[1]
    before_a = [e for e in a.log if e[0] < cut]
    assert any(e[1] == "pre" for e in before_a)
    assert before_a == [e for e in b.log if e[0] < cut]


def test_strict_preload_reads_nothing_early_on_a_step_that_missed():
    train, test = random_runs(1), random_runs(2, n_runs=1)
    strict, queued = ConfidentPreload(k=4), ConfidentPreload(k=4, strict=False)
    strict.fit(train, 4, 16)
    queued.adopt_fit(strict)
    for p in (strict, queued):
        p.reset_cache(4, 16, [SIZE] * 64)
        p.observe(0, test[0].decode[0, 0], 0, "decode", 0)
        p.on_access(0, False)
    assert list(strict.prefetch(0, None, 0, None, "decode")) == []
    assert len(queued.prefetch(0, None, 0, None, "decode")) == 4
    strict.observe(0, test[0].decode[0, 0], 0, "decode", 4)
    strict.on_access(0, True)
    assert len(strict.prefetch(0, None, 0, None, "decode")) == 4


def test_preload_without_candidates_equals_the_cache_alone():
    train, test = random_runs(1), random_runs(2)
    base, pre = PerLayer("prop", "lfu"), ConfidentPreload(theta=2.0, strict=False)
    for p in (base, pre):
        p.fit(train, 4, 16)
    assert _sim(test, base, 20).summary() == _sim(test, pre, 20).summary()
