# -*- coding: utf-8 -*-
"""The MAMM-enabled consensus-reaching process.

:class:`Engine` is :class:`~mamm.engine_base.FastSparseEngine` (the flat
stores and the compiled four-stage sweep) plus the two switches that seed the
memberships from an external structure and a diagnostic mode of the affinity
maintenance.  Everything here is a clean subclass, so the engine's code path
is untouched.

Parameters of the reporting configuration: ``lam`` (receptiveness, the weight
of the reference layer in the preference evolution), ``theta`` (Q-prune
threshold), ``eps`` (the individual consensus floor), ``order_mode`` (the
visit order of the membership update: ``'degree_asc'``, the default
periphery-first schedule in ascending trust-neighborhood size;
``'degree_desc'``; ``'natural'``), ``cand_mode`` (``'dominant_strict'``, the
default candidate discovery; ``'union'`` for the union candidate base of the
ablation).

Extra keyword arguments accepted by :class:`Engine`:
  init_labels      iterable of (dm, label, weight) triples seeding the
                   membership store instead of the singleton start (for
                   example the output of a detector in
                   mamm.baselines.detectors).
  freeze_membership  skip Phase 2 entirely: the membership is held at its
                   seed and only the preferences evolve.
  phi_mode         'incremental' (default; the maintained affinity) or
                   'recompute' (rebuild phi from scratch every sweep).
"""
from __future__ import annotations

import time

import numpy as np

from .engine_base import FastSparseEngine, _HAVE_NUMBA


class Engine(FastSparseEngine):

    def __init__(self, inst, lam=0.4, theta=0.6, eps=0.95, seed=100,
                 use_numba=None, cold_order='cl', cand_mode='dominant_strict',
                 lazy_sweep=False, order_mode='degree_asc',
                 init_labels=None, freeze_membership=False,
                 phi_mode='incremental'):
        if not _HAVE_NUMBA:
            raise ImportError(
                'numba is required: the compiled sweep kernel is the only '
                'maintained implementation of the four-stage membership update')
        super().__init__(inst, lam=lam, theta=theta, eps=eps, seed=seed,
                         use_numba=use_numba, cold_order=cold_order,
                         cand_mode=cand_mode, lazy_sweep=lazy_sweep,
                         order_mode=order_mode)
        self.freeze_membership = freeze_membership
        self.phi_mode = phi_mode
        if init_labels is not None:
            self._seed_labels(init_labels)

    # ------------------------------------------------------------- seeding
    def _seed_labels(self, triples):
        """Replace the singleton state by external (dm, label, weight) triples."""
        by_dm = {}
        for i, k, w in triples:
            by_dm.setdefault(int(i), []).append((int(k), float(w)))
        # validate simplex rows; imported rows sit outside the support
        # invariant (it governs the process's own updates, not external
        # seeds), so regions grow to the import size where needed
        need = {}
        for i, pairs in by_dm.items():
            if len(pairs) > int(self.lab_ptr[i + 1] - self.lab_ptr[i]):
                need[i] = len(pairs)
            assert abs(sum(w for _, w in pairs) - 1.0) < 1e-9, f"dm {i}: not simplex"
        if need:
            self._grow_regions_to(need)
        # clear singleton state
        self.lab_cnt[:] = 0
        self.lab_idx_flat[:] = -1
        self.lab_w_flat[:] = 0.0
        self.M_in[:] = 0.0
        self.M_out[:] = 0.0
        self.memb_count[:] = 0
        for i, pairs in by_dm.items():
            pairs = sorted(pairs)
            d0 = int(self.lab_ptr[i])
            for off, (k, w) in enumerate(pairs):
                self.lab_idx_flat[d0 + off] = k
                self.lab_w_flat[d0 + off] = w
            self.lab_cnt[i] = len(pairs)
        din = self.inst.d_in.astype(float)
        dout = self.inst.d_out.astype(float)
        for i in range(self.n):
            d0 = int(self.lab_ptr[i])
            for off in range(int(self.lab_cnt[i])):
                k = self.lab_idx_flat[d0 + off]
                w = self.lab_w_flat[d0 + off]
                self.M_in[k] += din[i] * w
                self.M_out[k] += dout[i] * w
            if self.lab_cnt[i]:
                self.memb_count[self.lab_idx_flat[d0]] += 1
        self._label_arrays_dirty = True
        # rebuild phi from the seeded state (exact, once; per unique arc)
        if len(self.arc_row) > 500_000:
            phi = self._pair_dots(self.u_row.astype(np.int64),
                                  self.u_src.astype(np.int64))
        else:
            S = self._rebuild_and_get_S()
            S_h = S[self.u_row]
            S_j = S[self.u_src]
            phi = np.asarray(S_h.multiply(S_j).sum(axis=1)).ravel()
        self._phi_arc = phi
        self._phi_seeded = True

    def _rebuild_and_get_S(self):
        self._rebuild_label_arrays()
        return self._S_csr

    # ---------------------------------------------------- straw-man phi mode
    def _precompute_arc_data(self):
        if self.phi_mode == 'recompute':
            if len(self.arc_row) > 500_000:
                self._phi_arc = self._pair_dots(
                    self.u_row.astype(np.int64), self.u_src.astype(np.int64))
            else:
                S = self._rebuild_and_get_S()
                S_h = S[self.u_row]
                S_j = S[self.u_src]
                self._phi_arc = np.asarray(
                    S_h.multiply(S_j).sum(axis=1)).ravel()
        super()._precompute_arc_data()

    # -------------------------------------------------------------- the loop
    def run(self, rounds=50, verbose=False, tol=1e-5, stop_at_floor=True):
        """Run the rounds of Definition 1 (reference freeze, membership update,
        preference evolution) until the consensus floor or the fixed-point
        tolerance holds, or for `rounds` rounds; phase timing accumulates in
        `self.phase_times`.  Returns (last round, wall seconds)."""
        t0 = time.time()
        if self.freeze_membership or getattr(self, '_phi_seeded', False):
            # no sweep refreshes the arc data under a frozen membership;
            # derive dev/inflow once
            self._precompute_arc_data()
        prev_R = None
        prev_rbar = None
        self.floor_round = None
        for t in range(rounds + 1):
            self.freeze()
            mn = self.min_cl_com()
            n_active = int((self.memb_count > 0).sum())
            self.n_labels_history.append(n_active)
            if verbose:
                print(f"  round {t}: minCLcom={mn:.4f} active_labels={n_active}",
                      flush=True)
            floor_hit = mn >= self.eps and (self.freeze_membership or n_active < self.n)
            if t > 0 and floor_hit:
                if self.floor_round is None:
                    self.floor_round = t
                if stop_at_floor:
                    return t, time.time() - t0
            # fixed-point tolerance: the FULL state must be quiescent. R
            # alone is insufficient -- at lam=1 the evolution assigns
            # R = rbar, so R trails the references by one round and its
            # per-round change can vanish (exactly, at the singleton start)
            # while the memberships are still consolidating; their drift
            # reaches R only at the next freeze.
            if (prev_R is not None and prev_rbar is not None
                    and np.abs(self.R - prev_R).max() < tol
                    and np.abs(self.rbar - prev_rbar).max() < tol):
                return t, time.time() - t0
            prev_R = self.R.copy()
            prev_rbar = self.rbar.copy()
            if not self.freeze_membership:
                self.phase2()
            else:
                # definitional Phase-3 semantics under a frozen membership:
                # the trust-pull differences embed R, so they must be
                # re-derived from the CURRENT state every round (with no
                # sweep to refresh them, a stale round-0 dev would make the
                # evolution accumulate old differences -- an affine drift
                # that pushes R outside [0,1] and the levels negative).
                self._precompute_arc_data()
            self.phase3()
        return rounds, time.time() - t0
