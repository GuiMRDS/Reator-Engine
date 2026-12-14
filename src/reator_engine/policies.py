"""Expert cache and pre-load policies (docs/PLANO-fase-1.md, policies 1-5).

A policy learns from training prompts (`fit`) and is then asked, during the replay of
other prompts, what to pin, what to warm and what to pre-load. Eviction is LRU unless the
policy says otherwise (Belady). Parts adapted from kimi-k3-in-c's tools/sim_cache.py
(Apache-2.0, modified by Reator Engine): the Belady rule with optional bypass and the
honesty rules of `pinned_lru` (a pinned Expert is still read once; the hot set comes from
training data only).
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np


class Policy:
    name = "base"
    eviction = "lru"  # or "belady"
    bypass = False  # Belady only: may decline to cache an Expert
    admits_misses = True  # False: a missed Expert is read, used and dropped

    def fit(self, train: Sequence, n_layers: int, n_experts: int) -> None:
        """Learn from training PromptRuns."""

    def pinned_keys(
        self, budget: int, size_of: list[int], n_experts: int, n_layers: int
    ) -> set[int]:
        return set()

    def warm_keys(self, task: str, budget: int, size_of: list[int]) -> list[int]:
        return []

    def warm_after_prefill(self, prefill: np.ndarray, budget: int, size_of: list[int]) -> list[int]:
        return []

    def start_prompt(self, task: str) -> None:
        pass

    def observe(self, layer: int, chosen: np.ndarray, t: int, phase: str, step: int) -> None:
        """Called at the start of every (token, layer) step, once the router has chosen."""

    def prefetch(
        self, layer: int, chosen: np.ndarray, t: int, weights: np.ndarray, phase: str
    ) -> Iterable[int]:
        return ()


class LRU(Policy):
    name = "lru"


class Belady(Policy):
    name = "belady"
    eviction = "belady"

    def __init__(self, bypass: bool = False) -> None:
        self.bypass = bypass
        self.name = "belady-bypass" if bypass else "belady"


def _counts(train: Sequence, n_layers: int, n_experts: int) -> np.ndarray:
    c = np.zeros((n_layers, n_experts), dtype=np.int64)
    for r in train:
        if r.decode.size:
            for layer in range(n_layers):
                c[layer] += np.bincount(r.decode[:, layer].ravel(), minlength=n_experts)
    return c


def _fill(order: Iterable[int], budget: int, size_of: list[int]) -> list[int]:
    out, used = [], 0
    for k in order:
        if used + size_of[k] > budget:
            break
        out.append(k)
        used += size_of[k]
    return out


class Popularity(Policy):
    """Pin the most used Experts of each layer (equal share per layer), from training data.

    `pin_fraction=1.0`: the whole budget is pinned and misses are not cached.
    `pin_fraction=0.5`: half pinned, the other half is an LRU (kimi's PIN+LRU)."""

    def __init__(self, pin_fraction: float = 1.0) -> None:
        self.pin_fraction = pin_fraction
        self.admits_misses = pin_fraction < 1.0
        self.name = (
            "popularity" if pin_fraction >= 1.0 else f"popularity{int(pin_fraction * 100)}+lru"
        )

    def fit(self, train, n_layers, n_experts):
        self.counts = _counts(train, n_layers, n_experts)
        self.n_experts = n_experts

    def pinned_keys(self, budget, size_of, n_experts, n_layers):
        share = budget * self.pin_fraction / n_layers
        keys: set[int] = set()
        for layer in range(n_layers):
            order = np.argsort(-self.counts[layer], kind="stable")
            keys.update(_fill((layer * n_experts + int(e) for e in order), int(share), size_of))
        return keys


class Graph(Policy):
    """Grafo de ligações. Edge (l, a) -> (l + d, b) counts the tokens where a was chosen in
    layer l and b in layer l + d (d = 1 or 2); edge "token" links layer l of token t to
    layer l of token t + 1. After layer l, the scores of the target layer are the sum of
    the edges leaving the chosen Experts, and the top `k` not yet resident are pre-loaded.
    """

    def __init__(
        self,
        k: int = 8,
        links: Sequence[str] = ("next",),
        normalized: bool = False,
        weighted: bool = False,
    ) -> None:
        self.k = k
        self.links = tuple(links)
        self.normalized = normalized
        self.weighted = weighted
        bits = "+".join(self.links)
        self.name = f"graph[{bits}]{'-norm' if normalized else ''}{'-w' if weighted else ''}-k{k}"

    def fit(self, train, n_layers, n_experts):
        self.L, self.E = n_layers, n_experts
        E = n_experts
        self.mats: dict[str, np.ndarray] = {}
        for link in self.links:
            m = np.zeros((n_layers, E * E), dtype=np.int64)
            for r in train:
                d = r.decode.astype(np.int64)
                if d.shape[0] < 2 and link == "token":
                    continue
                for layer in range(n_layers):
                    if link == "next" and layer + 1 < n_layers:
                        a, b = d[:, layer], d[:, layer + 1]
                    elif link == "skip" and layer + 2 < n_layers:
                        a, b = d[:, layer], d[:, layer + 2]
                    elif link == "token":
                        a, b = d[:-1, layer], d[1:, layer]
                    else:
                        continue
                    idx = (a[:, :, None] * E + b[:, None, :]).ravel()
                    m[layer] += np.bincount(idx, minlength=E * E)
            m = m.reshape(n_layers, E, E).astype(np.float64)
            if self.normalized:
                out = m.sum(axis=2, keepdims=True)
                m = np.divide(m, out, out=np.zeros_like(m), where=out > 0)
            self.mats[link] = m

    def _scores(
        self, layer: int, chosen: np.ndarray, w: np.ndarray | None
    ) -> dict[int, np.ndarray]:
        """Target layer -> score vector over its Experts."""
        out: dict[int, np.ndarray] = {}
        for link, m in self.mats.items():
            target = {"next": layer + 1, "skip": layer + 2, "token": layer}[link]
            if target >= self.L:
                continue
            rows = m[layer][chosen]
            s = (rows * w[:, None]).sum(axis=0) if w is not None else rows.sum(axis=0)
            key = target if link != "token" else -1 - layer  # token links: next token
            out[key] = out.get(key, 0) + s
        return out

    def prefetch(self, layer, chosen, t, weights, phase):
        if phase != "decode":
            return ()
        w = weights[t, layer] if self.weighted else None
        keys: list[int] = []
        for target, s in self._scores(layer, chosen.astype(np.int64), w).items():
            tl = target if target >= 0 else -1 - target
            order = np.argsort(-s, kind="stable")[: self.k]
            keys.extend(tl * self.E + int(e) for e in order if s[e] > 0)
        return keys


class GraphProfile(Graph):
    """Graph + task profile: warm the cache with the task's most used Experts. The profile
    only warms; an Expert outside it is read from disk as usual.

    `detect=False`: the task comes from the prompt's label, warming before the prefill.
    `detect=True`: the task is guessed from the prefill's routing (cosine to each task's
    usage), warming after the prefill, which is how a real request would arrive."""

    def __init__(self, *args, detect: bool = False, warm_fraction: float = 1.0, **kw) -> None:
        super().__init__(*args, **kw)
        self.detect = detect
        self.warm_fraction = warm_fraction
        self.name = self.name.replace(
            "graph", "graph+profile-detected" if detect else "graph+profile"
        )

    def fit(self, train, n_layers, n_experts):
        super().fit(train, n_layers, n_experts)
        tasks = sorted({r.task for r in train})
        self.profiles = {
            t: _counts([r for r in train if r.task == t], n_layers, n_experts) for t in tasks
        }
        self.prefill_profiles = {}
        for t in tasks:
            c = np.zeros((n_layers, n_experts), dtype=np.float64)
            for r in train:
                if r.task == t and r.prefill.size:
                    for layer in range(n_layers):
                        c[layer] += np.bincount(r.prefill[:, layer].ravel(), minlength=n_experts)
            self.prefill_profiles[t] = c.ravel() / max(np.linalg.norm(c), 1e-12)
        self.last_detected: str | None = None

    def _warm(self, task: str, budget: int, size_of: list[int]) -> list[int]:
        prof = self.profiles.get(task)
        if prof is None:
            return []
        order = np.argsort(-prof.ravel(), kind="stable")
        order = [int(k) for k in order if prof.ravel()[k] > 0]
        return _fill(order, int(budget * self.warm_fraction), size_of)

    def warm_keys(self, task, budget, size_of):
        return [] if self.detect else self._warm(task, budget, size_of)

    def warm_after_prefill(self, prefill, budget, size_of):
        if not self.detect or not self.prefill_profiles or not prefill.size:
            return []
        c = np.zeros((self.L, self.E), dtype=np.float64)
        for layer in range(self.L):
            c[layer] += np.bincount(prefill[:, layer].ravel(), minlength=self.E)
        v = c.ravel() / max(np.linalg.norm(c), 1e-12)
        self.last_detected = max(
            self.prefill_profiles, key=lambda t: float(self.prefill_profiles[t] @ v)
        )
        return self._warm(self.last_detected, budget, size_of)


class OracleNext(Policy):
    """Ceiling for pre-loading: after layer l, pre-load exactly the Experts the router will
    choose in layer l + 1 (future knowledge; not achievable)."""

    name = "oracle-next"

    def start_prompt(self, task: str) -> None:
        self._decode = None

    def bind(self, decode: np.ndarray, n_experts: int) -> None:
        self._decode = decode
        self.E = n_experts

    def prefetch(self, layer, chosen, t, weights, phase):
        if phase != "decode" or self._decode is None:
            return ()
        L = self._decode.shape[1]
        if layer + 1 < L:
            return [(layer + 1) * self.E + int(e) for e in self._decode[t, layer + 1]]
        if t + 1 < self._decode.shape[0]:
            return [int(e) for e in self._decode[t + 1, 0]]
        return ()
