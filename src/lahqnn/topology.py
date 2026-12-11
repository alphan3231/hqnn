"""Entanglement topologies for LA-HQNN-v2.

Every topology is an undirected edge list over the twelve lead indices (the same
order as `lahqnn.LEADS`), so the circuit can map lead -> qubit one-to-one.

The physiological topology is the anatomical lead relation used throughout the
project. The alternatives exist to ask whether *any* structured coupling, rather
than the physiological one specifically, explains the result:

    physiological     21 edges from lead anatomy
    ring              12-cycle
    linear            11-edge path
    random            21 random edges (edge count matched to physiology)
    degree_preserving_random  physiology's degree sequence, rewired
    full              66 edges (all pairs)
    none              no entanglement
"""
from __future__ import annotations

import numpy as np

from . import LEAD_EDGES, LEADS

N_LEADS = len(LEADS)


def _idx(name: str) -> int:
    return LEADS.index(name)


def physiological() -> list[tuple[int, int]]:
    return sorted({tuple(sorted((_idx(u), _idx(v)))) for u, v in LEAD_EDGES})


def ring(n: int = N_LEADS) -> list[tuple[int, int]]:
    return [(i, (i + 1) % n) for i in range(n)]


def linear(n: int = N_LEADS) -> list[tuple[int, int]]:
    return [(i, i + 1) for i in range(n - 1)]


def full(n: int = N_LEADS) -> list[tuple[int, int]]:
    return [(i, j) for i in range(n) for j in range(i + 1, n)]


def random_edges(n_edges: int, seed: int = 0, n: int = N_LEADS) -> list[tuple[int, int]]:
    rng = np.random.default_rng(seed)
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    pick = rng.choice(len(pairs), size=n_edges, replace=False)
    return sorted(pairs[i] for i in pick)


def degree_preserving_random(seed: int = 0, rounds: int = 12) -> list[tuple[int, int]]:
    """Double-edge swap on the physiological graph; degree sequence is invariant."""
    rng = np.random.default_rng(seed)
    edges = {tuple(sorted(e)) for e in physiological()}
    for _ in range(rounds * max(1, len(edges))):
        pool = list(edges)                      # canonical, sorted endpoints
        e1, e2 = rng.choice(len(pool), size=2, replace=False)
        (a, b), (c, d) = pool[e1], pool[e2]
        # pair the four endpoints the other way round; both pairings keep degrees
        if rng.random() < 0.5:
            new1, new2 = tuple(sorted((a, d))), tuple(sorted((c, b)))
        else:
            new1, new2 = tuple(sorted((a, c))), tuple(sorted((b, d)))
        if (new1 == new2 or new1 in edges or new2 in edges
                or len(set(new1)) != 2 or len(set(new2)) != 2):
            continue
        edges.discard((a, b))
        edges.discard((c, d))
        edges.add(new1)
        edges.add(new2)
    return sorted(edges)


def build(kind: str, seed: int = 0) -> list[tuple[int, int]]:
    if kind == "physiological":
        return physiological()
    if kind == "ring":
        return sorted({tuple(sorted(e)) for e in ring()})
    if kind == "linear":
        return sorted({tuple(sorted(e)) for e in linear()})
    if kind == "random":
        return random_edges(len(physiological()), seed=seed)
    if kind == "degree_preserving_random":
        return degree_preserving_random(seed=seed)
    if kind == "full":
        return full()
    if kind == "none":
        return []
    raise KeyError(f"unknown topology {kind!r}")


def degrees(edges: list[tuple[int, int]], n: int = N_LEADS) -> np.ndarray:
    d = np.zeros(n, dtype=int)
    for i, j in edges:
        d[i] += 1
        d[j] += 1
    return d


def describe(kind: str) -> dict:
    e = build(kind)
    return {"topology": kind, "n_edges": len(e), "degrees": degrees(e).tolist(),
            "edges": e}
