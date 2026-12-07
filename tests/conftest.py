# -*- coding: utf-8 -*-
"""Shared fixtures of the test suite: path setup and a synthetic instance."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mamm import DATASET_ROOT, build_instance  # noqa: E402


def synthetic_instance(n=60, n_comm=4, l=30, seed=0, per_dm=8):
    """A small preference-and-trust profile with planted communities: trust
    arcs are dense inside a community and sparse across, and each DM rates
    ``per_dm`` alternatives with a community-specific taste."""
    rng = np.random.default_rng(seed)
    comm = np.arange(n) % n_comm
    taste = rng.uniform(0.2, 0.8, size=(n_comm, l))          # community taste
    rows, cols = [], []
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            p = 0.35 if comm[i] == comm[j] else 0.02
            if rng.random() < p:
                rows.append(i)
                cols.append(j)
    adj = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
    pr, pc, pv = [], [], []
    for i in range(n):
        items = rng.choice(l, size=per_dm, replace=False)
        for ell in items:
            pr.append(i)
            pc.append(ell)
            pv.append(float(np.clip(taste[comm[i], ell] + rng.normal(0, 0.1), 0, 1)))
    pref = sparse.csr_matrix((pv, (pr, pc)), shape=(n, l))
    return build_instance(adj, pref)


@pytest.fixture(scope="session")
def inst():
    return synthetic_instance()


def data_available(name="FilmTrust"):
    from mamm.data import table_path
    try:
        table_path(DATASET_ROOT / name, "edges")
        table_path(DATASET_ROOT / name, "preferences_full")
    except FileNotFoundError:
        return False
    return True
