# -*- coding: utf-8 -*-
"""Regression against the paper's numbers.  Needs the FilmTrust dataset under
the data root (data_prep/prepare.py FilmTrust); skipped otherwise."""
from __future__ import annotations

import pytest

from conftest import data_available

from mamm import DATASET_ROOT, Engine, assess, load_dataset
from mamm.data import dataset_stats

needs_data = pytest.mark.skipif(not data_available("FilmTrust"),
                                reason=f"FilmTrust not found under {DATASET_ROOT}")

# dataset statistics of FilmTrust and the reporting configuration (0.4, 0.6), eps = 0.95
STATS = dict(N=244, L=1511, P=7514, E=1038, J=9137)
SCORES = dict(gcl=0.8908, min_cl_com=0.9576, adj=0.1163, q=0.4669, cpd=0.1804,
              pdr=0.9243, n_labels=49, labels_per_dm=1.1926)
T_STAR = 7


@pytest.fixture(scope="module")
def run():
    inst = load_dataset("FilmTrust")
    eng = Engine(inst, lam=0.4, theta=0.6, eps=0.95, seed=100, order_mode="degree_asc")
    t_stop, _ = eng.run(rounds=100)
    return inst, eng, t_stop


@needs_data
def test_dataset_statistics(run):
    inst = run[0]
    assert dataset_stats(inst) | {"density": 0} == STATS | {"density": 0}


@needs_data
def test_rounds_to_floor(run):
    assert run[2] == T_STAR


@needs_data
def test_scores(run):
    inst, eng, _ = run
    sc = assess(inst, eng.R, list(zip(*eng._dm_flat)))
    for key, ref in SCORES.items():
        assert abs(round(float(sc[key]), 4) - ref) < 1e-9, key
