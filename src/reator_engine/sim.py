"""Replay Traces against an Expert cache policy and a disk/compute cost model.

The simulation follows docs/ARCHITECTURE.md ("Simulation model"):

- An Expert is a key `layer * n_experts + expert` with its real byte size.
- For each token, layer by layer: the router's set is requested (hits are free; a miss
  waits for its read); then the layer computes for `compute_s_per_layer`; then the policy
  may name Experts to pre-load.
- One disk, serving demand reads before queued pre-loads. A pre-load that already started
  is never interrupted; one not started yet waits behind demand. Every read costs
  `bytes / bandwidth`, with the bandwidth measured for the read pattern (3 reads per
  Expert as the GGUF stores it, or 1 read for a repacked Expert).
- Pre-loaded Experts take room in the same budget (or in a reserved pre-load area) from
  the moment their read is issued; a slot being read cannot be evicted.
- A pre-load has a deadline: the step where its target layer runs. One still queued (not
  started) after its deadline is cancelled and frees its slot, as an engine would drop a
  stale request. One still queued when its Expert is requested becomes a plain demand read
  (a miss). Pre-load bytes count when the read starts.
- Prefill rows move the cache and the clock but are not counted: metrics are decode only.
"""

from __future__ import annotations

import heapq
from collections import OrderedDict
from dataclasses import dataclass, field

import numpy as np

from reator_engine.policies import Policy


@dataclass(frozen=True)
class PromptRun:
    """One prompt of a Trace, ready to replay."""

    task: str
    prefill: np.ndarray  # (n_prefill, L, k) Expert ids
    decode: np.ndarray  # (n_decode, L, k) Expert ids
    decode_weights: np.ndarray  # (n_decode, L, k)


@dataclass(frozen=True)
class CostModel:
    bandwidth_bps: float  # bytes per second for the read pattern
    compute_s_per_layer: float  # decode compute per MoE layer
    label: str = ""


@dataclass
class Metrics:
    tokens: int = 0
    accesses: int = 0
    hits: int = 0  # resident and ready
    late: int = 0  # pre-load issued but still being read
    misses: int = 0
    bytes_demand: int = 0
    bytes_prefetch: int = 0
    prefetch_issued: int = 0  # pre-load reads started
    prefetch_cancelled: int = 0  # queued pre-loads dropped before starting
    prefetch_used: int = 0
    prefetch_wasted_bytes: int = 0
    served_by_prefetch: int = 0
    warm_bytes: int = 0
    stall_s: float = 0.0
    wall_s: float = 0.0
    used_read_s: float = 0.0
    extra: dict = field(default_factory=dict)

    def summary(self) -> dict:
        t = max(self.tokens, 1)
        a = max(self.accesses, 1)
        issued = max(self.prefetch_issued, 1)
        would_miss = self.served_by_prefetch + self.misses
        return {
            "tokens": self.tokens,
            "hit_rate": self.hits / a,
            "late_rate": self.late / a,
            "miss_rate": self.misses / a,
            "bytes_per_token": (self.bytes_demand + self.bytes_prefetch) / t,
            "demand_bytes_per_token": self.bytes_demand / t,
            "prefetch_bytes_per_token": self.bytes_prefetch / t,
            "wasted_bytes_per_token": self.prefetch_wasted_bytes / t,
            "prefetch_precision": self.prefetch_used / issued if self.prefetch_issued else None,
            "prefetch_cancelled_per_token": self.prefetch_cancelled / t,
            "prefetch_coverage": self.served_by_prefetch / would_miss if would_miss else None,
            "seconds_per_token": self.wall_s / t,
            "stall_seconds_per_token": self.stall_s / t,
            "hidden_read_fraction": 1 - self.stall_s / self.used_read_s
            if self.used_read_s
            else None,
            "warm_bytes": self.warm_bytes,
        }


class _Disk:
    """Demand first; queued pre-loads use the disk when no demand is waiting."""

    def __init__(self, bandwidth_bps: float) -> None:
        self.bw = bandwidth_bps
        self.free_at = 0.0
        self.queue: list[tuple[int, int, float, int]] = []  # (key, size, issued_at, deadline)
        self.head = 0

    def cost(self, size: int) -> float:
        return size / self.bw

    def advance(self, now: float, ready: dict[int, float]) -> list[int]:
        """Start every queued pre-load that can start before `now`; return their keys."""
        started = []
        while self.head < len(self.queue):
            key, size, issued, _ = self.queue[self.head]
            if ready.get(key) != float("inf"):  # already read on demand, or gone
                self.head += 1
                continue
            start = max(self.free_at, issued)
            if start >= now:
                break
            self.free_at = start + self.cost(size)
            ready[key] = self.free_at
            started.append(key)
            self.head += 1
        if self.head > 1024:
            del self.queue[: self.head]
            self.head = 0
        return started

    def demand(self, now: float, size: int) -> float:
        start = max(self.free_at, now)
        self.free_at = start + self.cost(size)
        return self.free_at

    def enqueue(self, key: int, size: int, now: float, deadline: int) -> None:
        self.queue.append((key, size, now, deadline))

    def pending(self) -> list[tuple[int, int, float, int]]:
        return self.queue[self.head :]


def _access_order(runs: list[PromptRun], n_experts: int) -> list[np.ndarray]:
    """Keys requested by each (row, layer) in replay order, for Belady's next-use."""
    seqs = []
    for r in runs:
        for rows in (r.prefill, r.decode):
            if rows.size:
                L = rows.shape[1]
                keys = (
                    rows.astype(np.int64)
                    + (np.arange(L, dtype=np.int64) * n_experts)[None, :, None]
                )
                seqs.append(keys.reshape(-1))
    return seqs


def simulate(
    runs: list[PromptRun],
    policy: Policy,
    *,
    n_experts: int,
    expert_bytes: list[int],
    budget_bytes: int,
    cost: CostModel,
    prefetch_area_fraction: float = 0.0,
    reset_per_prompt: bool = False,
) -> Metrics:
    L = len(expert_bytes)
    size_of = [expert_bytes[k // n_experts] for k in range(L * n_experts)]
    m = Metrics()
    disk = _Disk(cost.bandwidth_bps)
    c = cost.compute_s_per_layer

    pf_cap = int(budget_bytes * prefetch_area_fraction)
    main_cap = budget_bytes - pf_cap
    main: OrderedDict[int, None] = OrderedDict()  # LRU order, oldest first
    area: OrderedDict[int, None] = OrderedDict()  # pre-load area (if reserved)
    used_bytes = [0, 0]  # main, area
    ready: dict[int, float] = {}  # key -> time its bytes are in memory (inf = queued)
    from_pf: dict[int, bool] = {}  # key -> pre-loaded and not used yet
    pinned = policy.pinned_keys(budget_bytes, size_of, n_experts, L)
    pinned_bytes = sum(size_of[k] for k in pinned)
    if pinned_bytes > budget_bytes:
        raise ValueError("pinned set is larger than the budget")
    admit_misses = policy.admits_misses

    belady = policy.eviction == "belady"
    custom = policy.eviction == "custom"  # the policy picks its own victims (Phase 1.5)
    protected: set[int] = set()  # keys the current step uses: never evicted during it
    used_layer = [0] * L
    caps = None
    if custom:
        policy.reset_cache(L, n_experts, size_of)
        caps = policy.layer_caps(budget_bytes - pf_cap - pinned_bytes, size_of, L, n_experts)
    next_use: dict[int, int] = {}
    heap: list[tuple[int, int]] = []
    pos_in: list[int] = [0]
    nxt: np.ndarray | None = None
    if belady:
        future = _access_order(runs, n_experts)
        seq_flat = np.concatenate(future) if future else np.zeros(0, np.int64)
        n = seq_flat.size
        nxt = np.full(n, n, dtype=np.int64)
        last: dict[int, int] = {}
        for i in range(n - 1, -1, -1):
            k = int(seq_flat[i])
            nxt[i] = last.get(k, n)
            last[k] = i

    now = 0.0
    measuring = False
    step = 0  # global (token, layer) counter, for pre-load deadlines

    def is_resident(k: int) -> bool:
        return k in pinned or k in main or k in area

    def can_evict(k: int) -> bool:
        return k in main and k not in protected and ready.get(k, 0.0) <= now

    def evict_one(store: OrderedDict, which: int, need_layer: int | None = None) -> bool:
        if custom and store is main:
            k = policy.victim(can_evict, need_layer)
            if k is None:
                return False
            _drop(k, main, 0)
            return True
        if belady and store is main:
            busy = []  # live entries whose bytes are still arriving: not evictable yet
            found = False
            while heap:
                neg, k = heapq.heappop(heap)
                if k not in main or next_use.get(k) != -neg:
                    continue  # stale entry
                if ready.get(k, 0.0) > now:
                    busy.append((neg, k))
                    continue
                _drop(k, main, 0)
                found = True
                break
            for entry in busy:
                heapq.heappush(heap, entry)
            return found
        for k in store:
            if ready.get(k, 0.0) <= now:
                _drop(k, store, which)
                return True
        return False

    def _drop(k: int, store: OrderedDict, which: int) -> None:
        del store[k]
        used_bytes[which] -= size_of[k]
        if which == 0:
            used_layer[k // n_experts] -= size_of[k]
            if custom:
                policy.on_evict(k)
        ready.pop(k, None)
        if from_pf.pop(k, False) and measuring:
            m.prefetch_wasted_bytes += size_of[k]

    def make_room(
        store: OrderedDict, which: int, cap: int, size: int, layer: int | None = None
    ) -> bool:
        if which == 0 and caps is not None and layer is not None:
            while used_layer[layer] + size > caps[layer]:
                if not evict_one(store, which, layer):
                    return False
        while used_bytes[which] + size > cap:
            if not evict_one(store, which):
                return False
        return True

    def insert(k: int, store: OrderedDict, which: int, prefetch: bool = False) -> None:
        store[k] = None
        used_bytes[which] += size_of[k]
        if which == 0:
            used_layer[k // n_experts] += size_of[k]
            if custom:
                policy.on_insert(k, prefetch)

    def reset() -> None:
        main.clear()
        area.clear()
        used_bytes[0] = used_bytes[1] = 0
        used_layer[:] = [0] * L
        if custom:
            policy.reset_cache(L, n_experts, size_of)
        ready.clear()
        from_pf.clear()
        heap.clear()
        next_use.clear()
        disk.queue.clear()
        disk.head = 0

    def cancel_stale(step: int) -> None:
        for k, _, _, deadline in disk.pending():
            if deadline < step and ready.get(k) == float("inf"):
                store, which = (main, 0) if k in main else (area, 1)
                from_pf.pop(k, None)
                _drop(k, store, which)
                m.prefetch_cancelled += 1

    def warm(keys: list[int]) -> None:
        for k in keys:
            if is_resident(k):
                continue
            if not make_room(main, 0, main_cap - pinned_bytes, size_of[k], k // n_experts):
                break
            insert(k, main, 0)
            ready[k] = 0.0
            m.warm_bytes += size_of[k]

    for run_i, run in enumerate(runs):
        if reset_per_prompt and run_i:
            reset()
        warm(policy.warm_keys(run.task, budget_bytes - pinned_bytes, size_of))
        policy.start_prompt(run.task)
        bind = getattr(policy, "bind", None)
        if bind is not None:
            bind(run.decode, n_experts)
        for phase, rows in (("prefill", run.prefill), ("decode", run.decode)):
            measuring = phase == "decode"
            if phase == "decode" and run.prefill.size:
                warm(policy.warm_after_prefill(run.prefill, budget_bytes - pinned_bytes, size_of))
            for t in range(rows.shape[0]):
                for layer in range(L):
                    chosen = rows[t, layer]
                    policy.observe(layer, chosen, t, phase, step)
                    protected = {layer * n_experts + int(e) for e in chosen}
                    cancel_stale(step)
                    for k in disk.advance(now, ready):
                        m.prefetch_issued += 1
                        m.bytes_prefetch += size_of[k]
                    wait_until = now
                    base = layer * n_experts
                    for e in chosen:
                        k = base + int(e)
                        if belady:
                            i = pos_in[0]
                            pos_in[0] += 1
                            nu = int(nxt[i])
                        if measuring:
                            m.accesses += 1
                        if k in pinned:
                            r = ready.get(k)
                            if r is None:  # a pinned Expert is still read once
                                r = disk.demand(now, size_of[k])
                                ready[k] = r
                                if measuring:
                                    m.misses += 1
                                    m.bytes_demand += size_of[k]
                                    m.used_read_s += disk.cost(size_of[k])
                            elif measuring:
                                m.hits += 1
                            wait_until = max(wait_until, r)
                            continue
                        store = main if k in main else area if k in area else None
                        if custom:
                            policy.on_access(k, store is main)
                        if store is not None:
                            r = ready.get(k, float("inf"))
                            if r == float("inf"):  # queued pre-load, not started: a miss
                                r = disk.demand(now, size_of[k])
                                ready[k] = r
                                from_pf.pop(k, None)
                                if measuring:
                                    m.misses += 1
                                    m.bytes_demand += size_of[k]
                                    m.used_read_s += disk.cost(size_of[k])
                                    m.prefetch_cancelled += 1
                            elif measuring:
                                if r <= now:
                                    m.hits += 1
                                else:
                                    m.late += 1
                                if from_pf.get(k):
                                    m.prefetch_used += 1
                                    m.served_by_prefetch += 1
                                    m.used_read_s += disk.cost(size_of[k])
                            from_pf.pop(k, None)
                            wait_until = max(wait_until, r)
                            if store is area:  # promote into the main cache if it fits
                                if make_room(main, 0, main_cap - pinned_bytes, size_of[k], layer):
                                    del area[k]
                                    used_bytes[1] -= size_of[k]
                                    insert(k, main, 0)
                                else:
                                    area.move_to_end(k)
                            else:
                                main.move_to_end(k)
                            if belady and k in main:
                                next_use[k] = nu
                                heapq.heappush(heap, (-nu, k))
                            continue
                        # miss
                        r = disk.demand(now, size_of[k])
                        wait_until = max(wait_until, r)
                        if measuring:
                            m.misses += 1
                            m.bytes_demand += size_of[k]
                            m.used_read_s += disk.cost(size_of[k])
                        if not admit_misses:
                            continue
                        if (
                            belady
                            and policy.bypass
                            and (used_bytes[0] + size_of[k] > main_cap - pinned_bytes)
                        ):
                            while heap and (
                                heap[0][1] not in main or next_use.get(heap[0][1]) != -heap[0][0]
                            ):
                                heapq.heappop(heap)
                            if heap and -heap[0][0] < nu:
                                continue  # everything cached is needed sooner: don't cache
                        if make_room(main, 0, main_cap - pinned_bytes, size_of[k], layer):
                            insert(k, main, 0)
                            ready[k] = r
                            if belady:
                                next_use[k] = nu
                                heapq.heappush(heap, (-nu, k))
                    stall = wait_until - now
                    if measuring:
                        m.stall_s += stall
                        m.wall_s += stall + c
                    # The layer computes from wait_until to wait_until + c; the policy names
                    # its pre-loads right after routing, so their reads overlap that compute.
                    now = wait_until
                    for k in policy.prefetch(layer, chosen, t, run.decode_weights, phase):
                        if is_resident(k):
                            continue
                        if pf_cap:
                            ok = make_room(area, 1, pf_cap, size_of[k])
                            store, which = area, 1
                        else:
                            ok = make_room(
                                main, 0, main_cap - pinned_bytes, size_of[k], k // n_experts
                            )
                            store, which = main, 0
                        if not ok:
                            break
                        insert(k, store, which, prefetch=True)
                        ready[k] = float("inf")
                        from_pf[k] = True
                        dist = (k // n_experts - layer) % L or L
                        disk.enqueue(k, size_of[k], now, step + dist)
                        if belady:
                            next_use[k] = 1 << 62
                            heapq.heappush(heap, (-(1 << 62), k))
                    now += c
                    step += 1
                if measuring:
                    m.tokens += 1
    # pre-loads never used by the end of the replay are waste too
    for k, pending in list(from_pf.items()):
        if pending and ready.get(k) != float("inf"):
            m.prefetch_wasted_bytes += size_of[k]
        elif pending:
            m.prefetch_cancelled += 1
    return m


def simulate_page_cache(
    runs: list[PromptRun],
    *,
    n_experts: int,
    expert_bytes: list[int],
    trunk_bytes: int,
    cache_bytes: int,
    bandwidth_bps: float,
    compute_s_per_layer: float,
) -> Metrics:
    """What llama.cpp with mmap does (Phase 1.5 calibration, docs/PLANO-fase-1-5.md).

    The whole file goes through one cache, approximately LRU like the Windows standby list:
    the trunk (attention and the other dense weights, split into L + 1 equal chunks: one
    per layer and one for the output) and every Expert. Each token walks the layers in
    order; a layer touches its trunk chunk, then the router's Experts. Nothing is read
    early: a missing chunk stalls the layer for `size / bandwidth` (page faults, at the
    throughput measured by tools/mmap_bench.py), then the layer computes. Metrics are
    decode only; prefill moves the cache.
    """
    L = len(expert_bytes)
    chunk = trunk_bytes // (L + 1)
    m = Metrics()
    lru: OrderedDict[int, int] = OrderedDict()
    used = 0

    def touch(key: int, size: int, measuring: bool) -> float:
        nonlocal used
        if measuring:
            m.accesses += 1
        if key in lru:
            lru.move_to_end(key)
            if measuring:
                m.hits += 1
            return 0.0
        while lru and used + size > cache_bytes:
            _, s = lru.popitem(last=False)
            used -= s
        if size <= cache_bytes:
            lru[key] = size
            used += size
        if measuring:
            m.misses += 1
            m.bytes_demand += size
            m.used_read_s += size / bandwidth_bps
        return size / bandwidth_bps

    trunk_key = L * n_experts  # trunk chunks come after every Expert key
    for run in runs:
        for phase, rows in (("prefill", run.prefill), ("decode", run.decode)):
            measuring = phase == "decode"
            for t in range(rows.shape[0]):
                stall = 0.0
                for layer in range(L):
                    stall += touch(trunk_key + layer, chunk, measuring)
                    base = layer * n_experts
                    for e in rows[t, layer]:
                        stall += touch(base + int(e), expert_bytes[layer], measuring)
                stall += touch(trunk_key + L, chunk, measuring)
                if measuring:
                    m.tokens += 1
                    m.stall_s += stall
                    m.wall_s += stall + compute_s_per_layer * L
    return m
