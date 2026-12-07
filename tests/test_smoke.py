# -*- coding: utf-8 -*-
"""Smoke tests on a synthetic instance: every code path exercised by the paper
runs and returns well-formed output."""
from __future__ import annotations

import numpy as np
import pytest

from conftest import synthetic_instance

from mamm import Engine, assess
from mamm.baselines.community_aware import ALL_BASELINES, create_adapter
from mamm.baselines.detectors import DETECTORS


def triples_of(eng):
    return list(zip(*eng._dm_flat))


def test_default_run(inst):
    eng = Engine(inst, lam=0.4, theta=0.6, eps=0.95, seed=100)
    t_stop, _ = eng.run(rounds=30)
    assert 0 <= t_stop <= 30
    assert len(eng.R) == inst.pref.nnz                     # the expressed pattern only
    assert np.all(eng.R >= 0) and np.all(eng.R <= 1)


def test_memberships_are_simplex_and_respect_the_support_invariant(inst):
    eng = Engine(inst)
    eng.run(rounds=10)
    for i in range(inst.n):
        a, b = eng.lab_ptr[i], eng.lab_ptr[i] + eng.lab_cnt[i]
        assert 1 <= eng.lab_cnt[i] <= 1 + inst.d_out[i] + inst.d_in[i]   # Proposition 1
        assert np.all(eng.lab_w_flat[a:b] > 0)
        assert abs(eng.lab_w_flat[a:b].sum() - 1.0) < 1e-9               # simplex


def test_assess_returns_every_metric(inst):
    eng = Engine(inst)
    eng.run(rounds=5)
    sc = assess(inst, eng.R, triples_of(eng))
    for key in ("gcl", "min_cl", "adj", "cl_com", "min_cl_com", "q", "n_labels",
                "labels_per_dm", "cpd", "pdr", "overlap_rate"):
        assert sc[key] is not None, key
    assert 0 <= sc["gcl"] <= 1
    assert 0 <= sc["min_cl_com"] <= 1
    assert sc["adj"] >= 0


@pytest.mark.parametrize("kw,abl", [
    (dict(order_mode="degree_desc"), {}),
    (dict(order_mode="natural"), {}),
    (dict(cand_mode="union"), {}),
    ({}, dict(skip_qprune=True)),
    ({}, dict(linear_weights=True)),
    ({}, dict(always_accept=True)),
])
def test_ablation_variants_run(inst, kw, abl):
    eng = Engine(inst, **kw)
    eng.set_ablation(**abl)
    t_stop, _ = eng.run(rounds=8)
    assert 0 <= t_stop <= 8
    assert np.all(eng.R >= 0) and np.all(eng.R <= 1)


def test_detectors(inst):
    for name, det in DETECTORS.items():
        triples, info = det(inst)
        by_dm = {}
        for i, k, w in triples:
            by_dm.setdefault(i, []).append(w)
        assert info["n_labels"] >= 1
        assert len(by_dm) == inst.n                                   # every DM is covered
        assert all(abs(sum(ws) - 1.0) < 1e-9 for ws in by_dm.values())  # simplex weights


@pytest.mark.parametrize("fixed", [True, False])
def test_preinitialization(inst, fixed):
    triples, _ = DETECTORS["leiden"](inst)
    eng = Engine(inst, init_labels=triples, freeze_membership=fixed)
    t_stop, _ = eng.run(rounds=10)
    assert 0 <= t_stop <= 10
    if fixed:                                            # the supplied structure is held
        delivered = sorted((int(k), round(float(w), 9)) for _, k, w in zip(*eng._dm_flat))
        assert delivered == sorted((int(k), round(float(w), 9)) for _, k, w in triples)


@pytest.mark.parametrize("name", ALL_BASELINES)
def test_baselines_run(inst, name):
    r = create_adapter(name).run(inst)
    assert isinstance(r["attained"], bool)
    assert r["scores"]["n_labels"] >= 1
    assert 0 <= r["scores"]["gcl"] <= 1


def test_runs_are_deterministic():
    ea = Engine(synthetic_instance(seed=1))
    eb = Engine(synthetic_instance(seed=1))
    ta, _ = ea.run(rounds=6)
    tb, _ = eb.run(rounds=6)
    assert ta == tb and np.array_equal(ea.R, eb.R)
