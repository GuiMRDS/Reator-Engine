"""Phase 1.5 cache policies: what to evict when the Expert cache is full.

docs/PLANO-fase-1-5.md, Part 2. Every policy here is realizable: it learns only from the
training prompts (`fit`) and, during the replay, sees only the steps that already happened
and the router's choice for the current step (`observe`, `on_access`). The simulator never
lets a policy evict an Expert the current step uses, nor one whose bytes are still arriving.

A key is `layer * n_experts + expert`. `step` is the simulator's global (token, layer)
counter, so `step // L` counts tokens and `step % L` is the layer running now.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Sequence

import numpy as np

from reator_engine.policies import Policy, _counts

CanEvict = Callable[[int], bool]


def _token_freq(train: Sequence, L: int, E: int) -> np.ndarray:
    """Probability that Expert e is chosen in layer l on a decode token, from training."""
    n_tok = max(sum(r.decode.shape[0] for r in train), 1)
    return np.clip(_counts(train, L, E) / n_tok, 0.0, 1.0)


def _layer_distance(L: int, layer: int) -> np.ndarray:
    """Steps until each layer runs again, seen from the step of `layer` (1..L)."""
    d = (np.arange(L) - layer) % L
    d[d == 0] = L
    return d


class CachePolicy(Policy):
    """Base for policies that choose their own victims (simulator `eviction = "custom"`)."""

    eviction = "custom"

    def reset_cache(self, L: int, E: int, size_of: list[int]) -> None:
        self.L, self.E, self.size_of = L, E, size_of
        self.step = 0
        self.layer = 0

    def layer_caps(self, cap: int, size_of: list[int], L: int, E: int) -> list[int] | None:
        """Per-layer byte budgets, or None for one shared cache."""
        return None

    def observe(self, layer, chosen, t, phase, step):
        self.layer, self.step = layer, step

    def on_access(self, k: int, resident: bool) -> None:
        """Every request of a non-pinned key, before it is served or admitted."""

    def on_insert(self, k: int, prefetch: bool) -> None:
        """k entered the cache (a missed Expert admitted, or a pre-load)."""

    def on_evict(self, k: int) -> None:
        """k left the cache."""

    def victim(self, can_evict: CanEvict, need_layer: int | None) -> int | None:
        raise NotImplementedError


class ScoreCache(CachePolicy):
    """Evicts the evictable resident key with the highest `scores()` value.

    Scores are computed once per step: within a step only the current layer's Experts are
    accessed, and those are protected, so the order of the others cannot change."""

    def reset_cache(self, L, E, size_of):
        super().reset_cache(L, E, size_of)
        self.resident = np.zeros(L * E, dtype=bool)
        self._cached: np.ndarray | None = None

    def observe(self, layer, chosen, t, phase, step):
        super().observe(layer, chosen, t, phase, step)
        self._cached = None

    def on_insert(self, k, prefetch):
        self.resident[k] = True

    def on_evict(self, k):
        self.resident[k] = False

    def scores(self) -> np.ndarray:
        raise NotImplementedError

    def victim(self, can_evict, need_layer):
        if self._cached is None:
            s = np.array(self.scores(), dtype=np.float64)
            s[~self.resident] = -np.inf
            self._cached = s
        off = 0 if need_layer is None else need_layer * self.E
        view = self._cached if need_layer is None else self._cached[off : off + self.E]
        while True:
            i = int(np.argmax(view))
            if view[i] == -np.inf:
                return None
            view[i] = -np.inf  # tried in this step: evicted now, or not evictable now
            k = off + i
            if can_evict(k):
                return k


class LRUScore(ScoreCache):
    """LRU as a score (oldest use first); the inner policy of the per-layer cache."""

    name = "lru-score"

    def reset_cache(self, L, E, size_of):
        super().reset_cache(L, E, size_of)
        self.last = np.zeros(L * E, dtype=np.int64)

    def on_access(self, k, resident):
        self.last[k] = self.step

    def on_insert(self, k, prefetch):
        super().on_insert(k, prefetch)
        self.last[k] = self.step

    def scores(self, part: slice = slice(None)):
        return self.step - self.last[part]


class LFUDecay(ScoreCache):
    """Policy 1. Use count that halves every `half_life` tokens; evicts the lowest count.
    Ties go to the least recently used."""

    def __init__(self, half_life: float = 32.0) -> None:
        self.half_life = half_life
        self.name = f"lfu-decay-h{half_life:g}"

    def reset_cache(self, L, E, size_of):
        super().reset_cache(L, E, size_of)
        self.count = np.zeros(L * E, dtype=np.float64)
        self.last = np.zeros(L * E, dtype=np.int64)

    def _decay(self, k: int) -> None:
        self.count[k] *= 2.0 ** (-(self.step - self.last[k]) / (self.half_life * self.L))
        self.last[k] = self.step

    def on_access(self, k, resident):
        self._decay(k)
        self.count[k] += 1.0

    def on_insert(self, k, prefetch):
        super().on_insert(k, prefetch)
        self._decay(k)

    def scores(self, part: slice = slice(None)):
        age = self.step - self.last[part]
        decayed = self.count[part] * np.exp2(-age / (self.half_life * self.L))
        return -decayed + age * 1e-9


class ARC(CachePolicy):
    """Policy 2. Adaptive Replacement Cache (Megiddo & Modha, 2003), counted in bytes so
    layers whose Experts differ in size are fair. T1 holds Experts seen once, T2 those seen
    again; B1/B2 remember recently evicted keys, and a hit there moves the target size p of
    T1 toward the list that would have kept it."""

    name = "arc"

    def reset_cache(self, L, E, size_of):
        super().reset_cache(L, E, size_of)
        self.T1: OrderedDict[int, None] = OrderedDict()
        self.T2: OrderedDict[int, None] = OrderedDict()
        self.B1: OrderedDict[int, None] = OrderedDict()
        self.B2: OrderedDict[int, None] = OrderedDict()
        self.bytes = {"T1": 0, "T2": 0, "B1": 0, "B2": 0}
        self.p = 0.0
        self.incoming_in_b2 = False
        if not hasattr(self, "C"):
            self.C = 0

    def layer_caps(self, cap, size_of, L, E):
        self.C = cap
        return None

    def _move(self, k: int, src: str, dst: str) -> None:
        getattr(self, src).pop(k)
        self.bytes[src] -= self.size_of[k]
        getattr(self, dst)[k] = None
        self.bytes[dst] += self.size_of[k]

    def _add(self, k: int, dst: str) -> None:
        getattr(self, dst)[k] = None
        self.bytes[dst] += self.size_of[k]

    def _pop_lru(self, name: str) -> None:
        k, _ = getattr(self, name).popitem(last=False)
        self.bytes[name] -= self.size_of[k]

    def on_access(self, k, resident):
        self.incoming_in_b2 = False
        if k in self.T1:
            self._move(k, "T1", "T2")
        elif k in self.T2:
            self.T2.move_to_end(k)
        elif k in self.B1:
            b1, b2 = max(self.bytes["B1"], 1), self.bytes["B2"]
            self.p = min(float(self.C), self.p + max(1.0, b2 / b1) * self.size_of[k])
        elif k in self.B2:
            b1, b2 = self.bytes["B1"], max(self.bytes["B2"], 1)
            self.p = max(0.0, self.p - max(1.0, b1 / b2) * self.size_of[k])
            self.incoming_in_b2 = True

    def on_insert(self, k, prefetch):
        if k in self.B1:
            self._move(k, "B1", "T2")
        elif k in self.B2:
            self._move(k, "B2", "T2")
        else:
            self._add(k, "T1")
        while self.bytes["T1"] + self.bytes["B1"] > self.C and self.B1:
            self._pop_lru("B1")
        while sum(self.bytes.values()) > 2 * self.C and self.B2:
            self._pop_lru("B2")

    def on_evict(self, k):
        if k in self.T1:
            self._move(k, "T1", "B1")
        elif k in self.T2:
            self._move(k, "T2", "B2")

    def victim(self, can_evict, need_layer):
        t1 = self.bytes["T1"]
        first = (
            ("T1", "T2")
            if self.T1 and (t1 > self.p or (self.incoming_in_b2 and t1 == self.p))
            else ("T2", "T1")
        )
        for name in first:
            for k in getattr(self, name):
                if (need_layer is None or k // self.E == need_layer) and can_evict(k):
                    return k
        return None


def lru_hit_curves(train: Sequence, L: int, E: int) -> np.ndarray:
    """hits[l, s] = training decode accesses of layer l that an LRU of s slots (s = 0..E)
    would hit, from stack distances (Mattson et al., 1970)."""
    hist = np.zeros((L, E + 1), dtype=np.int64)
    last = np.full((L, E), -1, dtype=np.int64)
    layers = np.arange(L)[:, None]
    t = 0
    for r in train:
        for rows in r.decode.astype(np.int64):  # (L, k): every layer of one token at once
            lc = last[layers, rows]
            d = (last[:, None, :] > lc[:, :, None]).sum(axis=2)
            d[lc < 0] = E
            np.add.at(hist, (layers, d), 1)
            last[layers, rows] = t
            t += 1
    hits = np.zeros((L, E + 1), dtype=np.int64)
    hits[:, 1:] = np.cumsum(hist[:, :E], axis=1)
    return hits


class PerLayer(ScoreCache):
    """Policy 3. Each layer owns a share of the budget, with LRU or LFU-decay inside it.

    `split="fixed"`: budget / L for every layer. `split="prop"`: slots handed out greedily
    by the bytes of reads each one would save per byte of cache, from the layer's training
    LRU hit curve (every layer first gets min(k, what the budget allows) slots). A slot of
    layer l saves (extra hits) x size[l] bytes and costs size[l] bytes, so the ratio is the
    extra hits: layers whose Experts are bigger are not starved."""

    def __init__(self, split: str = "fixed", inner: str = "lru", half_life: float = 32.0):
        self.split, self.inner_kind, self.half_life = split, inner, half_life
        self.name = f"per-layer-{split}-{inner}"
        self.inner: ScoreCache = LRUScore() if inner == "lru" else LFUDecay(half_life)

    def fit(self, train, n_layers, n_experts):
        self.k = int(train[0].decode.shape[2]) if train and train[0].decode.ndim == 3 else 8
        self.hits = lru_hit_curves(train, n_layers, n_experts) if self.split == "prop" else None

    def reset_cache(self, L, E, size_of):
        super().reset_cache(L, E, size_of)
        self.inner.reset_cache(L, E, size_of)
        self._by_layer: dict[int, np.ndarray] = {}

    def layer_caps(self, cap, size_of, L, E):
        size = [size_of[layer * E] for layer in range(L)]
        if self.split == "fixed" or self.hits is None:
            return [cap // L] * L
        slots = [0] * L
        used = 0
        floor = min(self.k, max(int(cap // (sum(size) / L) // L), 0))
        for layer in range(L):
            slots[layer] = floor
            used += floor * size[layer]
        while True:  # hit curves can have cliffs (a cycle of n Experts pays only at n
            best, gain, step = -1, -1.0, 0  # slots), so a layer may take several at once
            for layer in range(L):
                s = slots[layer]
                fit = min(E - s, (cap - used) // size[layer])
                if fit <= 0:
                    continue
                g = (self.hits[layer, s + 1 : s + fit + 1] - self.hits[layer, s]) / np.arange(
                    1, fit + 1
                )
                j = int(np.argmax(g))
                if g[j] > gain:
                    best, gain, step = layer, float(g[j]), j + 1
            if best < 0:
                break
            slots[best] += step
            used += step * size[best]
        return [slots[layer] * size[layer] for layer in range(L)]

    def observe(self, layer, chosen, t, phase, step):
        super().observe(layer, chosen, t, phase, step)
        self.inner.observe(layer, chosen, t, phase, step)
        self._by_layer = {}

    def on_access(self, k, resident):
        self.inner.on_access(k, resident)

    def on_insert(self, k, prefetch):
        super().on_insert(k, prefetch)
        self.inner.on_insert(k, prefetch)

    def on_evict(self, k):
        super().on_evict(k)
        self.inner.on_evict(k)

    def scores(self):
        return self.inner.scores()

    def victim(self, can_evict, need_layer):
        """As ScoreCache.victim, scoring only the layer that needs room (same choice)."""
        if need_layer is None:
            return super().victim(can_evict, None)
        part = slice(need_layer * self.E, (need_layer + 1) * self.E)
        if need_layer not in self._by_layer:
            s = np.array(self.inner.scores(part), dtype=np.float64)
            s[~self.resident[part]] = -np.inf
            self._by_layer[need_layer] = s
        view = self._by_layer[need_layer]
        while True:
            i = int(view.argmax())
            if view[i] == -np.inf:
                return None
            view[i] = -np.inf
            if can_evict(part.start + i):
                return part.start + i


class CycleAware(ScoreCache):
    """Policy 4. Belady needs the step of each Expert's next use; layers run in a fixed
    cycle, so an Expert of layer j can only be used when the cycle reaches j again. The
    number of tokens until that use is estimated from the Expert's own past: a moving
    average of the tokens between its uses (no history yet: 1 / its training frequency),
    and never less than the tokens already elapsed since its last use (an Expert unused
    for long should not keep a stale short interval). Evicts the longest estimated wait:

        next(k) = d(layer of k) + L * (interval[k] - 1)
    """

    def __init__(self, alpha: float = 0.3) -> None:
        self.alpha = alpha
        self.name = "cycle-aware"

    def fit(self, train, n_layers, n_experts):
        f = _token_freq(train, n_layers, n_experts)
        self.init_interval = (1.0 / np.clip(f, 1e-4, 1.0)).ravel()

    def reset_cache(self, L, E, size_of):
        super().reset_cache(L, E, size_of)
        self.interval = self.init_interval.copy()
        self.last_tok = np.full(L * E, -1, dtype=np.int64)

    def on_access(self, k, resident):
        tok = self.step // self.L
        if self.last_tok[k] >= 0:
            gap = tok - self.last_tok[k]
            if gap > 0:
                self.interval[k] = self.alpha * gap + (1 - self.alpha) * self.interval[k]
        self.last_tok[k] = tok

    def scores(self):
        tok = self.step // self.L
        elapsed = np.where(self.last_tok >= 0, tok - self.last_tok, 0)
        interval = np.maximum(self.interval, elapsed)
        d = _layer_distance(self.L, self.layer)
        return (d[:, None] + self.L * (interval.reshape(self.L, self.E) - 1.0)).ravel()


class GraphEvict(ScoreCache):
    """Policies 5 and 6. The Grafo de ligações estimates p[k], the probability that Expert
    k is chosen the next time its layer runs, from Experts already chosen:

    - after layer l chooses S on token t: p_l = mean over a in S of P(e at l, t+1 | a at l, t)
      (token link), and p_{l+1} = half the next-layer link P(e at l+1 | a at l) plus half
      layer l+1's token prediction;
    - each prediction is blended with the training frequency: p = (1 - w) pred + w freq.

    Policy 5 (`cycle=False`) evicts the lowest p. Policy 6 (`cycle=True`) evicts the longest
    expected wait d(layer) + L * (1/p - 1). Nothing extra is read from disk."""

    def __init__(self, w: float = 0.2, cycle: bool = False) -> None:
        self.w, self.cycle = w, cycle
        self.name = f"graph-{'cycle' if cycle else 'evict'}-w{w:g}"

    def fit(self, train, n_layers, n_experts):
        L, E = n_layers, n_experts
        self.freq = _token_freq(train, L, E)
        self.trans: dict[str, np.ndarray] = {}
        for link in ("token", "next"):
            pairs = np.zeros((L, E * E), dtype=np.float64)
            src = np.zeros((L, E), dtype=np.float64)
            for r in train:
                d = r.decode.astype(np.int64)
                for layer in range(L):
                    if link == "token" and d.shape[0] > 1:
                        a, b = d[:-1, layer], d[1:, layer]
                    elif link == "next" and layer + 1 < L:
                        a, b = d[:, layer], d[:, layer + 1]
                    else:
                        continue
                    pairs[layer] += np.bincount(
                        (a[:, :, None] * E + b[:, None, :]).ravel(), minlength=E * E
                    )
                    src[layer] += np.bincount(a.ravel(), minlength=E)
            m = pairs.reshape(L, E, E)
            den = src[:, :, None]
            # P(b | a): each row sums to k (k Experts follow), so the mean over a chosen set
            # is a per-Expert probability
            self.trans[link] = np.divide(m, den, out=np.zeros_like(m), where=den > 0)

    def _reset_state(self) -> None:
        self.tok_pred = self.freq.copy()
        self.p = np.clip(self.freq, 1e-4, 1.0)

    def reset_cache(self, L, E, size_of):
        super().reset_cache(L, E, size_of)
        self._reset_state()

    def start_prompt(self, task):
        if hasattr(self, "freq"):
            self._reset_state()

    def _blend(self, pred: np.ndarray, layer: int) -> np.ndarray:
        return np.clip((1 - self.w) * pred + self.w * self.freq[layer], 1e-4, 1.0)

    def observe(self, layer, chosen, t, phase, step):
        super().observe(layer, chosen, t, phase, step)
        s = chosen.astype(np.int64)
        self.tok_pred[layer] = self.trans["token"][layer][s].mean(axis=0)
        self.p[layer] = self._blend(self.tok_pred[layer], layer)
        if layer + 1 < self.L:
            nxt = self.trans["next"][layer][s].mean(axis=0)
            self.p[layer + 1] = self._blend(0.5 * (nxt + self.tok_pred[layer + 1]), layer + 1)

    def scores(self):
        d = _layer_distance(self.L, self.layer)[:, None]
        if self.cycle:
            return (d + self.L * (1.0 / self.p - 1.0)).ravel()
        return (-self.p + d * 1e-9).ravel()


class ConfidentPreload(PerLayer):
    """Part 3: the best Part 2 cache (per-layer, proportional, LFU-decay) plus pre-loads the
    graph is confident about. After layer l routes, p[l+1] is policy 5's estimate; the
    candidates are the Experts with p >= theta, or the k most likely.

    `strict=True` is the plan's rule: a step that had to read from disk pre-loads nothing.
    `strict=False` queues the candidates behind those reads (the simulator's disk always
    serves demand first), which gives the pre-load its best chance at small budgets, where
    almost every step misses something."""

    def __init__(self, theta: float | None = None, k: int | None = None, strict: bool = True):
        if (theta is None) == (k is None):
            raise ValueError("give theta or k")
        super().__init__("prop", "lfu")
        self.theta, self.top, self.strict = theta, k, strict
        self.graph = GraphEvict(w=0.2)
        rule = f"t{theta:g}" if k is None else f"k{k}"
        self.name = f"preload-{rule}{'' if strict else '-queued'}"

    def fit(self, train, n_layers, n_experts):
        super().fit(train, n_layers, n_experts)
        self.graph.fit(train, n_layers, n_experts)

    def adopt_fit(self, other: ConfidentPreload) -> None:
        """Reuse what `other` learned from the same training prompts."""
        self.k, self.hits = other.k, other.hits
        self.graph.freq, self.graph.trans = other.graph.freq, other.graph.trans

    def reset_cache(self, L, E, size_of):
        super().reset_cache(L, E, size_of)
        self.graph.reset_cache(L, E, size_of)
        self.missed = False

    def start_prompt(self, task):
        self.graph.start_prompt(task)

    def observe(self, layer, chosen, t, phase, step):
        super().observe(layer, chosen, t, phase, step)
        self.graph.observe(layer, chosen, t, phase, step)
        self.missed = False

    def on_access(self, k, resident):
        super().on_access(k, resident)
        self.missed |= not resident

    def prefetch(self, layer, chosen, t, weights, phase):
        if phase != "decode" or layer + 1 >= self.L or (self.strict and self.missed):
            return ()
        p = self.graph.p[layer + 1]
        order = np.argsort(-p, kind="stable")
        n = self.top if self.top is not None else int((p >= self.theta).sum())
        return [(layer + 1) * self.E + int(e) for e in order[:n]]
