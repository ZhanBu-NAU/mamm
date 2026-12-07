# -*- coding: utf-8 -*-
"""Community detectors on the trust topology: Leiden (hard), LFM (overlapping)
and CPM (crisp overlap).  Their output seeds the memberships of the engine
(``Engine(inst, init_labels=triples)``), either as a fixed structure
(``freeze_membership=True``) or as the starting point of the CRP.

Every detector returns ``(triples, info)`` where ``triples`` is a list of
``(dm, label, weight)`` membership triples with per-DM simplex weights (a DM
in k communities carries weight 1/k in each) and ``info`` records the number
of communities and the wall time.  The random generators are pinned, so the
output is exactly reproducible.
"""
from __future__ import annotations

import time

import numpy as np


def _partition_to_triples(inst, membership):
    """membership: array of length N (community id per DM) -> one-hot triples."""
    return [(int(i), int(membership[i]), 1.0) for i in range(inst.n)
            if membership[i] >= 0]


def leiden(inst, seed=0, runs=10):
    """Leiden (igraph community_leiden) on the directed trust graph, RNG-pinned
    best-of-runs: the native Leiden is random across calls, so the generator is
    pinned before every run, the best-modularity run is kept, and the lowest
    seed breaks ties."""
    import random
    import igraph as ig
    t0 = time.time()
    h = np.repeat(np.arange(inst.n), np.diff(inst.adj.indptr))
    j = inst.adj.indices
    g = ig.Graph(n=inst.n, edges=list(zip(h.tolist(), j.tolist())),
                 directed=True)
    best_mem, best_mod = None, -np.inf
    for r in range(runs):
        ig.set_random_number_generator(random.Random(seed + r))
        try:
            part = g.community_leiden(objective_function='modularity')
        except TypeError:
            part = g.community_leiden()
        if part.modularity > best_mod + 1e-12:
            best_mod, best_mem = part.modularity, np.array(part.membership)
    ig.set_random_number_generator(random.Random(seed))
    return _partition_to_triples(inst, best_mem), dict(
        name='leiden', n_labels=int(len(set(best_mem.tolist()))),
        wall_s=time.time() - t0)


def _overlap_triples(inst, labels):
    """Overlap labels (CSR of community ids per DM, or a list of id arrays)
    -> simplex triples with a capacity trim to the engine's region bound and
    compact relabeling."""
    labels = labels.tocsr() if hasattr(labels, 'tocsr') else labels
    cap = 1 + inst.d_out + inst.d_in
    triples, id_map = [], {}
    for i in range(inst.n):
        if hasattr(labels, 'indptr'):
            row = labels.indices[labels.indptr[i]:labels.indptr[i + 1]]
        else:
            row = np.asarray(labels[i], dtype=np.int64)
        if row.size == 0:
            kid = id_map.setdefault(int(i), len(id_map))
            triples.append((i, kid, 1.0))
            continue
        if row.size > int(cap[i]):
            row = np.sort(row)[:int(cap[i])]
        w = 1.0 / row.size
        for k in row:
            kid = id_map.setdefault(int(k), len(id_map))
            triples.append((i, kid, w))
    return triples, len(id_map)


def lfm(inst, seed=0, alpha=1.0):
    """LFM-style local fitness expansion on the trust topology (from the
    vendored library, deterministic): a seed expands by fitness gain and
    covered nodes stay eligible, so a DM can join several communities."""
    from .external.community_methods import lfm_overlapping_labels
    t0 = time.time()
    labels = lfm_overlapping_labels(inst.adj, alpha=alpha)
    triples, K = _overlap_triples(inst, labels)
    return triples, dict(name='lfm', n_labels=K, wall_s=time.time() - t0)


def cpm(inst, seed=0, k=3):
    """k-clique percolation (Palla et al.) on the symmetric trust support:
    igraph enumerates the k-cliques, two cliques merge when they share k-1
    nodes, and the connected components of the clique graph are the
    communities; a DM joins every community containing it."""
    import igraph as ig
    t0 = time.time()
    h = np.repeat(np.arange(inst.n), np.diff(inst.adj.indptr))
    g = ig.Graph(n=inst.n, edges=list(zip(h.tolist(),
                                          inst.adj.indices.tolist())))
    g.to_undirected(mode='collapse')
    cliques = [frozenset(c) for c in g.cliques(min=k, max=k)]
    parent = list(range(len(cliques)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    from itertools import combinations
    subset_map = {}
    for ci, c in enumerate(cliques):
        for sub in combinations(sorted(c), k - 1):
            subset_map.setdefault(sub, []).append(ci)
    for lst in subset_map.values():
        for ci in lst[1:]:
            union(lst[0], ci)
    members = {}
    for ci, c in enumerate(cliques):
        members.setdefault(find(ci), set()).update(c)
    comms = list(members.values())
    labels = [np.asarray([cj for cj, c in enumerate(comms) if i in c],
                         dtype=np.int64) for i in range(inst.n)]
    triples, K = _overlap_triples(inst, labels)
    return triples, dict(name='cpm', n_labels=K, wall_s=time.time() - t0)


DETECTORS = {'leiden': leiden, 'lfm': lfm, 'cpm': cpm}
