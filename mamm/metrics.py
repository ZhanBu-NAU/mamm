# -*- coding: utf-8 -*-
"""Unified assessment library: the alpha/beta-weighted consensus levels,
adjustment, and directed soft modularity of Section III, evaluated on ANY
delivered artifact (R values over the expressed pattern + membership triples).

Every method, MAMM or a baseline, is scored through this one module; no
method is scored on a quantity its deliverable cannot produce.
"""
from __future__ import annotations

import numpy as np


def _pair_co_membership(h_ids, j_ids, dms, labs, ws, chunk=500_000):
    """<s_h, s_j> per pair via a chunked join on (pair, label) keys."""
    n_pairs = len(h_ids)
    out = np.empty(n_pairs)
    dms_ord = np.argsort(dms, kind='stable')
    dms_s = dms[dms_ord]                     # sorted dm values (search key)
    labs_s = labs[dms_ord]                   # triples in dm order
    ws_s = ws[dms_ord]
    lab_span = int(labs.max()) + 1
    for a0 in range(0, n_pairs, chunk):
        a1 = min(a0 + chunk, n_pairs)
        h, j = h_ids[a0:a1], j_ids[a0:a1]

        def side(ids):
            lo_ = np.searchsorted(dms_s, ids)
            hi_ = np.searchsorted(dms_s, ids, side='right')
            lens = hi_ - lo_
            tot = int(lens.sum())
            st = np.cumsum(lens) - lens
            off = np.arange(tot) - np.repeat(st, lens)
            pl = np.repeat(np.arange(a1 - a0), lens)
            base = np.repeat(lo_, lens) + off
            return labs_s[base], ws_s[base], pl

        kh, wh, ph = side(h)
        kj, wj, pj = side(j)
        keyh = ph.astype(np.int64) * lab_span + kh
        keyj = pj.astype(np.int64) * lab_span + kj
        o = np.argsort(keyh, kind='stable')
        kh_s = keyh[o]
        pos = np.minimum(np.searchsorted(kh_s, keyj), len(kh_s) - 1)
        hit = kh_s[pos] == keyj
        contrib = np.where(hit, wj * wh[o[pos]], 0.0)
        pj_hit = np.where(hit, pj, 0)
        out[a0:a1] = np.bincount(pj_hit, weights=contrib, minlength=a1 - a0)
    return out


def _community_preference_diversity(uk, cps, cps0, L, K, p0):
    """Between-community differentiation of the delivered CPS entries
    (group-recommendation lens).

    CPD (Community-Preference Diversity): support-weighted mean pairwise L1
    distance between community preference vectors, computed on the
    alternatives both communities express and normalized by the rating range
    (in [0,1]). The pairwise-distance form follows the group-disagreement
    convention of group recommender systems, applied BETWEEN communities
    instead of within one. PDR (Preference-Diversity Retention) = CPD/CPD0,
    where CPD0 is the same quantity on the initial preferences under the
    SAME delivered memberships: the fraction of the initial between-
    community preference diversity the delivered profile retains (a collapse to
    one global profile drives it to 0).  Returns (cpd, cpd0) with None when
    undefined (K <= 1).  The per-alternative closed form is exact and needs
    no K x K allocation.
    """
    if K <= 1:
        return None, None
    lab_arr = (uk // L).astype(np.int64)
    ell_arr = (uk % L).astype(np.int64)
    scale = max(float(p0.max() - p0.min()), 1e-12)

    def _pairwise(vals):
        # per alternative, the m values carry m DISTINCT labels (uk is unique
        # on (label, ell)), so the total over co-expressed pairs decomposes
        # alternative by alternative; within one alternative the pair-sum
        # has the closed form  sum_{i<j}|v_i-v_j| = sum_k v_(k)*(2k-m+1)
        # after sorting -- O(m log m), exact, and no pairwise matrices
        o = np.argsort(ell_arr, kind='stable')
        ells_s = ell_arr[o]
        bnds = np.flatnonzero(np.concatenate(([True], ells_s[1:] != ells_s[:-1])))
        num = 0.0
        den = 0
        for b0, b1 in zip(bnds, np.append(bnds[1:], len(o))):
            m = b1 - b0
            if m < 2:
                continue
            v = np.sort(vals[o[b0:b1]] / scale)
            k = np.arange(m)
            num += float(v @ (2 * k - m + 1))
            den += m * (m - 1) // 2
        return num / den if den > 0 else None

    cpd = _pairwise(cps)
    cpd0 = _pairwise(cps0)

    return cpd, cpd0


def assess(inst, R, triples, p0=None):
    """Score a delivered pair under the weighted protocol of Section III.

    inst    -- SparseInstance (mamm.data.build_instance)
    R       -- values over the |supp(P)| cells (CSR order)
    triples -- iterable of (dm, label, weight); empty for R-only baselines
    """
    p0 = inst.pref.data if p0 is None else p0
    ip = inst.pref.indptr
    cell_dm, cell_ell = inst.cell_dm, inst.cell_ell
    d_cell = np.bincount(cell_ell, minlength=inst.l).astype(float)[cell_ell]
    sq = np.sqrt(d_cell)
    denom = np.repeat(np.add.reduceat(sq, ip[:-1]), np.diff(ip))
    alpha = sq / denom
    beta = np.sqrt(inst.m_row) / np.sqrt(inst.m_row).sum()

    gbar = np.bincount(cell_ell, weights=R, minlength=inst.l) \
        / np.maximum(np.bincount(cell_ell, minlength=inst.l), 1)
    cl = 1 - np.add.reduceat(alpha * np.abs(R - gbar[cell_ell]), ip[:-1])
    adj_i = np.add.reduceat(alpha * np.abs(R - p0), ip[:-1])
    out = {'gcl': float(beta @ cl), 'min_cl': float(cl.min()),
           'adj': float(beta @ adj_i), 'max_adj_i': float(adj_i.max())}

    triples = [(int(i), int(k), float(w)) for i, k, w in triples]
    if not triples:
        out.update(cl_com=None, min_cl_com=None, q=None, n_labels=0,
                   labels_per_dm=0.0)
        return out

    dms = np.array([t[0] for t in triples], dtype=np.int64)
    labs = np.array([t[1] for t in triples], dtype=np.int64)
    ws = np.array([t[2] for t in triples], dtype=float)
    L = inst.l
    # remap to contiguous live labels: our labels keep their founding dm id,
    # so labs.max()+1 overstates the label space and would inflate the
    # centroid-diversity accumulators / trip the top-K guard
    ulab, lab_pos = np.unique(labs, return_inverse=True)
    labs_c = lab_pos
    K_eff = int(len(ulab))

    # CPS entries at (k, ell): expand each triple over its dm's cells, then
    # key the expansion by (label, ell) -- cell_ell indexes CELLS, not dms
    reps = np.diff(ip)[dms]
    total = int(reps.sum())
    st = np.cumsum(reps) - reps
    off = np.arange(total) - np.repeat(st, reps)
    tcell = np.repeat(ip[dms], reps) + off
    tl = np.repeat(np.arange(len(triples)), reps)
    kkey = labs_c[tl] * L + cell_ell[tcell]
    uk, inv = np.unique(kkey, return_inverse=True)
    den_ = np.bincount(inv, weights=ws[tl])
    cps = np.where(den_ > 1e-12,
                   np.bincount(inv, weights=ws[tl] * R[tcell])
                   / np.maximum(den_, 1e-12), 0.0)

    # references: fold the CPS under each dm's own memberships, cell-wise
    rbar = np.bincount(tcell, weights=ws[tl] * cps[inv], minlength=len(R))

    clc = 1 - np.add.reduceat(alpha * np.abs(R - rbar), ip[:-1])
    out['cl_com'] = float(beta @ clc)
    out['min_cl_com'] = float(clc.min())

    # between-community preference differentiation (group-rec lens)
    cps0 = np.where(den_ > 1e-12,
                    np.bincount(inv, weights=ws[tl] * p0[tcell])
                    / np.maximum(den_, 1e-12), 0.0)
    cpd, cpd0 = _community_preference_diversity(
        uk, cps, cps0, L, K_eff, p0)
    out['cpd'] = cpd
    out['cpd0'] = cpd0
    out['pdr'] = (cpd / cpd0) if (cpd is not None and cpd0 > 1e-9) else None

    # directed soft modularity on the trust arcs (chunked join)
    h_all = np.repeat(np.arange(inst.n), np.diff(inst.adj.indptr))
    j_all = inst.adj.indices.astype(np.int64)
    phi = _pair_co_membership(h_all, j_all, dms, labs, ws)
    obs = float(phi.sum()) / float(inst.m_edges)
    d_in = inst.d_in.astype(float)
    d_out = inst.d_out.astype(float)
    M_in = np.bincount(labs, weights=d_in[dms] * ws, minlength=int(labs.max()) + 1)
    M_out = np.bincount(labs, weights=d_out[dms] * ws, minlength=int(labs.max()) + 1)
    p = M_in * M_out
    null = float(p[p > 0].sum()) / float(inst.m_edges) ** 2
    out['q'] = obs - null
    out['n_labels'] = int(len(np.unique(labs)))
    out['labels_per_dm'] = float(len(triples) / inst.n)
    # overlap: fraction of DMs whose 2nd-largest weight > 0.1
    from collections import defaultdict
    dm_w = defaultdict(list)
    for i, k, w in triples:
        dm_w[i].append(w)
    second = []
    for i in range(inst.n):
        ws_i = sorted(dm_w.get(i, [1.0]), reverse=True)
        second.append(ws_i[1] if len(ws_i) > 1 else 0.0)
    out['overlap_rate'] = float(np.mean(np.array(second) > 0.1))

    return out
