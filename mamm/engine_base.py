# -*- coding: utf-8 -*-
"""Vectorized sparse-label engine (flat label state, optional Numba sweep).

One code path for every dataset (FilmTrust .. Yelp): the serial Phase-2 sweep
is the only per-DM Python bottleneck at N ~ 1e6, so it ships in two mutually
mirrored forms, a NumPy reference path and a Numba-compiled kernel; the
compiled kernel is the implementation behind every reported result (numba is
required).  Label state lives in flat capacity arrays; sweep-level operations
(freeze, phi precompute, Phase 3) stay in vectorized NumPy/scipy.

Label state (single source of truth):
  lab_ptr / lab_cnt   -- per-DM capacity regions in the flat arrays
  lab_idx_flat / lab_w_flat -- sorted label ids + weights per region
  M_in / M_out        -- dense label masses (label ids are born as singletons
                          in [0, n) and only die, never reincarnate)
  memb_count          -- per-label member count (active label iff > 0)
"""
from __future__ import annotations

import gc
import time
from pathlib import Path

import numpy as np
from scipy import sparse

from .data import load_dataset, build_instance

try:
    from numba import njit
    _HAVE_NUMBA = True
except ImportError:            # the compiled kernel is required
    _HAVE_NUMBA = False


# --------------------------------------------------------------------------
# Numba sweep kernel (the implementation behind all reported results)
# --------------------------------------------------------------------------
if _HAVE_NUMBA:
    @njit(cache=True)
    def _sweep_kernel(order, lam, theta, nE, dom_cand, abl_flags,
                      R, p0, rbar, alpha, beta,
                      ip, out_ptr, out_idx, in_ptr, in_idx, m_row,
                      dout, din,
                      by_tgt_ptr, by_tgt_idx, arc_row, arc_src, arc_cell, arc_src_cell,
                      cell_nf_safe, inflow_all, phisum_all,
                      lab_ptr, lab_cnt, lab_idx_flat, lab_w_flat,
                      M_in, M_out, memb_count,
                      s_qlab, s_sc, s_sc2, s_cand, s_gam, s_wnew,
                      s_la, s_wa, s_las, s_cs,
                      s_imp_cells, s_imp_wt, s_p0imp, s_t, s_phif,
                      s_fls, s_fws, s_frids,
                      s_prefix, s_posf, s_nf, s_inflowf, s_phisumf,
                      s_Rf, s_rbarf, s_p0f, s_wf, s_shk,
                      s_dlab, s_dw,
                      s_run_start, s_run_cnt, s_run_pos, s_run_rid, s_heap,
                      phi, u_row_ptr, u_row_idx, u_src_ptr, u_src_idx,
                      u_row, u_src,
                      ovf_idx, ovf_w, ovf_off, ovf_cnt,
                      overflow_dms):
        nE2 = nE * nE
        one_m_lam = 1.0 - lam
        n_overflow = 0
        n_fwskip = 0
        ovf_used = 0
        for oi in range(order.shape[0]):
            i = order[oi]
            ci = lab_cnt[i]
            if ci == 0:
                continue
            i0 = lab_ptr[i]
            cap_i = lab_ptr[i + 1] - lab_ptr[i]
            o0, o1 = out_ptr[i], out_ptr[i + 1]
            n0, n1 = in_ptr[i], in_ptr[i + 1]
            # ---- Stage 0: candidate labels, sorted (own labels always kept)
            # dominant mode: each neighbor contributes only its argmax label
            m = 0
            if dom_cand == 2:
                bk = lab_idx_flat[i0]
                bw = lab_w_flat[i0]
                for u in range(i0 + 1, i0 + ci):
                    if lab_w_flat[u] > bw:
                        bw = lab_w_flat[u]
                        bk = lab_idx_flat[u]
                s_qlab[m] = bk
                m += 1
            else:
                for t in range(i0, i0 + ci):
                    s_qlab[m] = lab_idx_flat[t]
                    m += 1
            for t in range(o0, o1):
                j = out_idx[t]
                b0, b1 = lab_ptr[j], lab_ptr[j] + lab_cnt[j]
                if dom_cand >= 1:
                    bk = lab_idx_flat[b0]
                    bw = lab_w_flat[b0]
                    for u in range(b0 + 1, b1):
                        if lab_w_flat[u] > bw:
                            bw = lab_w_flat[u]
                            bk = lab_idx_flat[u]
                    s_qlab[m] = bk
                    m += 1
                else:
                    for u in range(b0, b1):
                        s_qlab[m] = lab_idx_flat[u]
                        m += 1
            for t in range(n0, n1):
                h = in_idx[t]
                b0, b1 = lab_ptr[h], lab_ptr[h] + lab_cnt[h]
                if dom_cand >= 1:
                    bk = lab_idx_flat[b0]
                    bw = lab_w_flat[b0]
                    for u in range(b0 + 1, b1):
                        if lab_w_flat[u] > bw:
                            bw = lab_w_flat[u]
                            bk = lab_idx_flat[u]
                    s_qlab[m] = bk
                    m += 1
                else:
                    for u in range(b0, b1):
                        s_qlab[m] = lab_idx_flat[u]
                        m += 1
            if m == 0:
                continue
            if m <= 128:
                _ins_sort(s_qlab, m)
                q = s_qlab
                qn = m
            else:
                q = np.sort(s_qlab[:m])
                qn = q.shape[0]
            prev = -1
            nq = 0
            for t in range(qn):
                if q[t] != prev:
                    q[nq] = q[t]
                    prev = q[t]
                    nq += 1
            # ---- Stage 1: Q-scores via a k-way merge of the neighbors'
            # per-DM sorted label runs (no copy, no sort allocation)
            n_runs = 0
            for t in range(o0, o1):
                j = out_idx[t]
                if lab_cnt[j] > 0:
                    s_run_start[n_runs] = lab_ptr[j]
                    s_run_cnt[n_runs] = lab_cnt[j]
                    n_runs += 1
            for t in range(n0, n1):
                h = in_idx[t]
                if lab_cnt[h] > 0:
                    s_run_start[n_runs] = lab_ptr[h]
                    s_run_cnt[n_runs] = lab_cnt[h]
                    n_runs += 1
            w = 0
            if n_runs > 0:
                w = _merge_sum(lab_idx_flat, lab_w_flat, s_run_start,
                               s_run_cnt, n_runs, s_run_pos, s_heap,
                               s_las, s_cs)
            for qi in range(nq):
                k = q[qi]
                obs = 0.0
                if w > 0:
                    lo = np.searchsorted(s_las[:w], np.int64(k))
                    if lo < w and s_las[lo] == k:
                        obs = s_cs[lo] / nE
                s_sc[qi] = obs - (dout[i] * M_in[k] + din[i] * M_out[k]) / nE2

            if (abl_flags & 1) != 0:
                # ablation (no Q-prune): every discovered candidate joins the
                # membership base; the scores are still computed because the
                # acceptance test below consumes them
                ncand = nq
                for qi in range(nq):
                    s_cand[qi] = q[qi]
                    s_sc2[qi] = s_sc[qi]
            else:
                best = s_sc[0]
                for qi in range(1, nq):
                    if s_sc[qi] > best:
                        best = s_sc[qi]
                thr = theta * best
                ncand = 0
                for qi in range(nq):
                    if s_sc[qi] >= thr:
                        s_cand[ncand] = q[qi]
                        s_sc2[ncand] = s_sc[qi]
                        ncand += 1
                if ncand == 0:
                    qi = 0
                    for t in range(1, nq):
                        if s_sc[t] > s_sc[qi]:
                            qi = t
                    s_cand[0] = q[qi]
                    s_sc2[0] = s_sc[qi]
                    ncand = 1
                        # ---- Stage 2: lookahead adjustment scores over impact cells
            own0, own1 = ip[i], ip[i + 1]
            m_own = own1 - own0
            t0, t1 = by_tgt_ptr[i], by_tgt_ptr[i + 1]
            nfarc = t1 - t0

            # impact cells of {i} + N_in(i); own block first, then in-nbrs
            m_imp = 0
            for c in range(own0, own1):
                s_imp_cells[m_imp] = c
                s_imp_wt[m_imp] = beta[i] * alpha[c]
                m_imp += 1
            s_prefix[0] = m_own
            for t in range(n0, n1):
                h = in_idx[t]
                for c in range(ip[h], ip[h + 1]):
                    s_imp_cells[m_imp] = c
                    s_imp_wt[m_imp] = beta[h] * alpha[c]
                    m_imp += 1
                s_prefix[t - n0 + 1] = m_imp   # block start of in-nbr t+1
            for c in range(m_imp):
                s_p0imp[c] = p0[s_imp_cells[c]]
            # own cells: frozen trial (candidate-independent) -> s_t[:m_own]
            for c in range(m_own):
                v = phisum_all[own0 + c]
                if v < 0.0:
                    v = 0.0
                s_t[c] = lam * rbar[own0 + c] + one_m_lam * (
                    (1.0 - v) * R[own0 + c] + inflow_all[own0 + c])
            if nfarc > 0:
                # follower label table (sorted by label)
                n_runs = 0
                for a in range(t0, t1):
                    r = arc_row[a]
                    if lab_cnt[r] > 0:
                        s_run_start[n_runs] = lab_ptr[r]
                        s_run_cnt[n_runs] = lab_cnt[r]
                        s_run_rid[n_runs] = a - t0
                        n_runs += 1
                fw = 0
                if n_runs > 0:
                    # guard: merged table size = total label mass crossing
                    # these arcs; skip the DM (row untouched) if it would
                    # exceed the allocation (wrapper re-sizes beforehand,
                    # so this never fires under normal growth)
                    need_fw = 0
                    for u in range(n_runs):
                        need_fw += s_run_cnt[u]
                    if need_fw > s_fls.shape[0]:
                        n_fwskip += 1
                        continue
                    fw = _merge_triples(lab_idx_flat, lab_w_flat, s_run_start,
                                        s_run_cnt, s_run_rid, n_runs,
                                        s_run_pos, s_heap,
                                        s_fls, s_frids, s_fws)
                # phi(i, h) per follower arc, then excluded inflow/phisum
                for a in range(nfarc):
                    s_phif[a] = 0.0
                for u in range(i0, i0 + ci):
                    k2 = lab_idx_flat[u]
                    w2 = lab_w_flat[u]
                    if fw > 0:
                        lo = np.searchsorted(s_fls[:fw], np.int64(k2))
                        hi = np.searchsorted(s_fls[:fw], np.int64(k2), 'right')
                        for t in range(lo, hi):
                            s_phif[s_frids[t]] += w2 * s_fws[t]
                for a in range(nfarc):
                    row = arc_row[t0 + a]
                    fc = arc_cell[t0 + a]
                    nff = cell_nf_safe[fc]
                    s_posf[a] = s_prefix[np.searchsorted(
                        in_idx[n0:n1], row) + 1] + (fc - ip[row])
                    s_nf[a] = nff
                    s_Rf[a] = R[fc]
                    s_rbarf[a] = rbar[fc]
                    s_p0f[a] = p0[fc]
                    s_wf[a] = s_imp_wt[s_posf[a]]
                    s_inflowf[a] = inflow_all[fc] - s_phif[a] * (
                        R[arc_src_cell[t0 + a]] - R[fc]) / nff
                    s_phisumf[a] = phisum_all[fc] - s_phif[a] / nff
                # gamma decomposition: only own cells (frozen trial) and
                # follower cells depend on the trial state; every other
                # impact cell keeps R.  So gamma_k = -(const + f_part_k),
                # const = sum_imp w|R-p0| - sum_own w|R-p0| + sum_own
                # w|new_o-p0| - sum_f w|R_f-p0f|  (hub DMs: O(imp) once,
                # O(nfarc) per candidate instead of O(imp) per candidate)
                g_const = 0.0
                for c in range(m_imp):
                    d = R[s_imp_cells[c]] - s_p0imp[c]
                    if d < 0.0:
                        d = -d
                    g_const += s_imp_wt[c] * d
                for c in range(m_own):
                    d = R[own0 + c] - p0[own0 + c]
                    if d < 0.0:
                        d = -d
                    w_o = s_imp_wt[c]
                    g_const -= w_o * d
                    d2 = s_t[c] - p0[own0 + c]
                    if d2 < 0.0:
                        d2 = -d2
                    g_const += w_o * d2
                for a in range(nfarc):
                    d = s_Rf[a] - s_p0f[a]
                    if d < 0.0:
                        d = -d
                    g_const -= s_wf[a] * d
                for kk in range(ncand):
                    k = s_cand[kk]
                    for a in range(nfarc):
                        s_shk[a] = 0.0
                    if fw > 0:
                        lo = np.searchsorted(s_fls[:fw], k)
                        hi = np.searchsorted(s_fls[:fw], k, 'right')
                        for t in range(lo, hi):
                            s_shk[s_frids[t]] = s_fws[t]
                    g = g_const
                    for a in range(nfarc):
                        pb = s_phisumf[a] - s_shk[a] / s_nf[a]
                        if pb < 0.0:
                            pb = 0.0
                        d = lam * s_rbarf[a] + one_m_lam * (
                            (1.0 - pb) * s_Rf[a] + s_inflowf[a]) - s_p0f[a]
                        if d < 0.0:
                            d = -d
                        g += s_wf[a] * d
                    s_gam[kk] = -g
            else:
                g_const = 0.0
                for c in range(m_imp):
                    d = R[s_imp_cells[c]] - s_p0imp[c]
                    if d < 0.0:
                        d = -d
                    g_const += s_imp_wt[c] * d
                for c in range(m_own):
                    d = R[own0 + c] - p0[own0 + c]
                    if d < 0.0:
                        d = -d
                    g_const -= s_imp_wt[c] * d
                    d2 = s_t[c] - p0[own0 + c]
                    if d2 < 0.0:
                        d2 = -d2
                    g_const += s_imp_wt[c] * d2
                for kk in range(ncand):
                    s_gam[kk] = -g_const
            # ---- weighting: softmax (tau = 1), or the linear ablation
            mx = s_gam[0]
            mn = s_gam[0]
            for kk in range(1, ncand):
                if s_gam[kk] > mx:
                    mx = s_gam[kk]
                if s_gam[kk] < mn:
                    mn = s_gam[kk]
            if (abl_flags & 2) != 0:
                # ablation (linear weights): s_gam holds negated lookahead
                # costs; w ∝ (score - min) + (max - min)/m is strictly
                # positive (no per-visit annihilation of the worst label);
                # uniform when the scores are flat
                rng = mx - mn
                if rng <= 0.0:
                    for kk in range(ncand):
                        s_wnew[kk] = 1.0 / ncand
                else:
                    Z = 0.0
                    for kk in range(ncand):
                        s_wnew[kk] = (s_gam[kk] - mn) + rng / ncand
                        Z += s_wnew[kk]
                    for kk in range(ncand):
                        s_wnew[kk] /= Z
            else:
                Z = 0.0
                for kk in range(ncand):
                    s_wnew[kk] = np.exp(s_gam[kk] - mx)
                    Z += s_wnew[kk]
                for kk in range(ncand):
                    s_wnew[kk] /= Z
            # ---- acceptance: Q contribution of current vs trial labels
            # (ablation always_accept: the trial row is committed
            # unconditionally, and the Q contributions are not evaluated)
            if (abl_flags & 4) == 0:
                old_q = 0.0
                if dom_cand == 2:
                    for u in range(i0, i0 + ci):
                        kk2 = lab_idx_flat[u]
                        obs_o = 0.0
                        if w > 0:
                            lo2 = np.searchsorted(s_las[:w], np.int64(kk2))
                            if lo2 < w and s_las[lo2] == kk2:
                                obs_o = s_cs[lo2]
                        sc_o = obs_o / nE - (dout[i] * M_in[kk2]
                                             + din[i] * M_out[kk2]) / nE2
                        old_q += sc_o * lab_w_flat[u]
                else:
                    for u in range(i0, i0 + ci):
                        pos = np.searchsorted(q[:nq], np.int64(lab_idx_flat[u]))
                        old_q += s_sc[pos] * lab_w_flat[u]
                new_q = 0.0
                for kk in range(ncand):
                    new_q += s_wnew[kk] * s_sc2[kk]
                if new_q < old_q - 1e-12:
                    continue
            if ncand > cap_i and ovf_used + ncand > ovf_idx.shape[0]:
                continue        # overflow buffer full: leave DM untouched
            # ---- incremental phi maintenance (before region overwrite):
            # d = s_new - s_old over the label union; every arc incident to i
            # (i as row-observer or as src-target) shifts by <d, s_other>
            nd = 0
            u = 0
            kk = 0
            while u < ci or kk < ncand:
                ok_ = lab_idx_flat[i0 + u] if u < ci else 2147483647
                nk_ = s_cand[kk] if kk < ncand else 2147483647
                if u < ci and (kk >= ncand or ok_ < nk_):
                    s_dlab[nd] = ok_
                    s_dw[nd] = -lab_w_flat[i0 + u]
                    nd += 1
                    u += 1
                elif kk < ncand and (u >= ci or nk_ < ok_):
                    s_dlab[nd] = nk_
                    s_dw[nd] = s_wnew[kk]
                    nd += 1
                    kk += 1
                else:
                    s_dlab[nd] = ok_
                    s_dw[nd] = s_wnew[kk] - lab_w_flat[i0 + u]
                    nd += 1
                    u += 1
                    kk += 1
            if nd > 0:
                # one dot per unique incident arc, not per J entry
                for a in range(u_row_ptr[i], u_row_ptr[i + 1]):
                    au = u_row_idx[a]
                    other = u_src[au]
                    b0 = lab_ptr[other]
                    b1 = b0 + lab_cnt[other]
                    dot = 0.0
                    x = 0
                    y = b0
                    while x < nd and y < b1:
                        dl = s_dlab[x]
                        ol = lab_idx_flat[y]
                        if dl == ol:
                            dot += s_dw[x] * lab_w_flat[y]
                            x += 1
                            y += 1
                        elif dl < ol:
                            x += 1
                        else:
                            y += 1
                    phi[au] += dot
                for a in range(u_src_ptr[i], u_src_ptr[i + 1]):
                    au = u_src_idx[a]
                    other = u_row[au]
                    b0 = lab_ptr[other]
                    b1 = b0 + lab_cnt[other]
                    dot = 0.0
                    x = 0
                    y = b0
                    while x < nd and y < b1:
                        dl = s_dlab[x]
                        ol = lab_idx_flat[y]
                        if dl == ol:
                            dot += s_dw[x] * lab_w_flat[y]
                            x += 1
                            y += 1
                        elif dl < ol:
                            x += 1
                        else:
                            y += 1
                    phi[au] += dot
            # ---- commit
            din_i = din[i]
            dout_i = dout[i]
            for u in range(i0, i0 + ci):
                k = lab_idx_flat[u]
                ww = lab_w_flat[u]
                M_in[k] -= din_i * ww
                M_out[k] -= dout_i * ww
            for kk in range(ncand):
                k = s_cand[kk]
                ww = s_wnew[kk]
                M_in[k] += din_i * ww
                M_out[k] += dout_i * ww
            # membership counts over old\new and new\old (both sorted)
            u = 0
            kk = 0
            while u < ci or kk < ncand:
                ok_ = lab_idx_flat[i0 + u] if u < ci else -1
                nk_ = s_cand[kk] if kk < ncand else -1
                if u < ci and (kk >= ncand or ok_ < nk_):
                    memb_count[ok_] -= 1
                    u += 1
                elif kk < ncand and (u >= ci or nk_ < ok_):
                    memb_count[nk_] += 1
                    kk += 1
                else:
                    u += 1
                    kk += 1
            if ncand > cap_i:
                # commit lands in the shared overflow buffer; python absorbs
                # it with one region rebuild after the sweep
                for kk in range(ncand):
                    ovf_idx[ovf_used + kk] = s_cand[kk]
                    ovf_w[ovf_used + kk] = s_wnew[kk]
                overflow_dms[n_overflow] = i
                ovf_off[n_overflow] = ovf_used
                ovf_cnt[n_overflow] = ncand
                ovf_used += ncand
                n_overflow += 1
                continue
            for kk in range(ncand):
                lab_idx_flat[i0 + kk] = s_cand[kk]
                lab_w_flat[i0 + kk] = s_wnew[kk]
            lab_cnt[i] = ncand
        return n_overflow, n_fwskip



@njit(cache=True)
def _ins_sort(a, n):
    for i in range(1, n):
        v = a[i]
        j = i - 1
        while j >= 0 and a[j] > v:
            a[j + 1] = a[j]
            j -= 1
        a[j + 1] = v


@njit(cache=True)
def _merge_sum(idx_f, w_f, run_start, run_cnt, n_runs, run_pos, heap,
               out_lab, out_sum):
    """K-way merge of sorted runs -> unique labels with summed weights."""
    for r in range(n_runs):
        run_pos[r] = 0
    h = 0
    u = 0
    for r in range(n_runs):
        heap[h] = r
        hh = h
        h += 1
        while hh > 0:
            p = (hh - 1) // 2
            if idx_f[run_start[heap[hh]]] < idx_f[run_start[heap[p]]]:
                heap[hh], heap[p] = heap[p], heap[hh]
                hh = p
            else:
                break
    while h > 0:
        lab = idx_f[run_start[heap[0]] + run_pos[heap[0]]]
        total = 0.0
        while h > 0 and idx_f[run_start[heap[0]] + run_pos[heap[0]]] == lab:
            r = heap[0]
            total += w_f[run_start[r] + run_pos[r]]
            run_pos[r] += 1
            if run_pos[r] < run_cnt[r]:
                heap[0] = r
                # sift down with new head
                hh = 0
                while True:
                    c = 2 * hh + 1
                    if c >= h:
                        break
                    if c + 1 < h and idx_f[run_start[heap[c + 1]] + run_pos[heap[c + 1]]] < idx_f[run_start[heap[c]] + run_pos[heap[c]]]:
                        c += 1
                    if idx_f[run_start[heap[c]] + run_pos[heap[c]]] < idx_f[run_start[heap[hh]] + run_pos[heap[hh]]]:
                        heap[hh], heap[c] = heap[c], heap[hh]
                        hh = c
                    else:
                        break
            else:
                if h > 1:
                    heap[0] = heap[h - 1]
                h -= 1
                if h > 0:
                    hh = 0
                    while True:
                        c = 2 * hh + 1
                        if c >= h:
                            break
                        if c + 1 < h and idx_f[run_start[heap[c + 1]] + run_pos[heap[c + 1]]] < idx_f[run_start[heap[c]] + run_pos[heap[c]]]:
                            c += 1
                        if idx_f[run_start[heap[c]] + run_pos[heap[c]]] < idx_f[run_start[heap[hh]] + run_pos[heap[hh]]]:
                            heap[hh], heap[c] = heap[c], heap[hh]
                            hh = c
                        else:
                            break
        out_lab[u] = lab
        out_sum[u] = total
        u += 1
    return u


@njit(cache=True)
def _ball2_counts(optr, oidx, iptr, iidx):
    """Per-DM |N_i ∪ (∪_{j∈N_i} N_j)| -- the deduplicated 2-hop ball.

    Sizing for cand_mode='union': the union candidate base of round 2
    (from the singleton start) is exactly the closed 2-hop ball, and
    {i} itself is covered by arc symmetry (j∈N_i ⇒ i∈N_j), so the
    count needs no separate own term beyond N_i's own labels. O(1)
    extra memory via epoch marks. Later rounds carry no static bound;
    the overflow valve remains the backstop.
    """
    n = optr.shape[0] - 1
    out = np.zeros(n, dtype=np.int64)
    mark = np.zeros(n, dtype=np.int64)
    for i in range(n):
        ep = i + 1
        c = 0
        for t in range(optr[i], optr[i + 1]):
            k = oidx[t]
            if mark[k] != ep:
                mark[k] = ep
                c += 1
        for t in range(iptr[i], iptr[i + 1]):
            k = iidx[t]
            if mark[k] != ep:
                mark[k] = ep
                c += 1
        for t in range(optr[i], optr[i + 1]):
            j = oidx[t]
            for u in range(optr[j], optr[j + 1]):
                k = oidx[u]
                if mark[k] != ep:
                    mark[k] = ep
                    c += 1
            for u in range(iptr[j], iptr[j + 1]):
                k = iidx[u]
                if mark[k] != ep:
                    mark[k] = ep
                    c += 1
        for t in range(iptr[i], iptr[i + 1]):
            j = iidx[t]
            for u in range(optr[j], optr[j + 1]):
                k = oidx[u]
                if mark[k] != ep:
                    mark[k] = ep
                    c += 1
            for u in range(iptr[j], iptr[j + 1]):
                k = iidx[u]
                if mark[k] != ep:
                    mark[k] = ep
                    c += 1
        out[i] = c
    return out


@njit(cache=True)
def _recip_counts(out_ptr, out_idx, in_ptr, in_idx):
    """Per-DM |N^out ∩ N^in| by a two-pointer merge of the sorted CSR rows.

    O(1) extra memory: the reciprocity scan behind the tight region
    capacity must not materialize |E|-sized temporaries (they surface in
    the process RSS high-water and pollute peak-memory measurements of
    low-footprint configurations).
    """
    n = out_ptr.shape[0] - 1
    r = np.zeros(n, dtype=np.int64)
    for i in range(n):
        a, b = out_ptr[i], out_ptr[i + 1]
        c, d = in_ptr[i], in_ptr[i + 1]
        while a < b and c < d:
            x = out_idx[a]
            y = in_idx[c]
            if x == y:
                r[i] += 1
                a += 1
                c += 1
            elif x < y:
                a += 1
            else:
                c += 1
    return r


@njit(cache=True)
def _row_label_mass(by_tgt_ptr, arc_row, lab_cnt):
    """Per-target live follower mass: the sum of the source rows' label
    counts over each target's J-in-arcs. O(1) extra memory -- replaces the
    per-sweep |J|-sized repeat/gather temporaries that inflated the RSS
    high-water on large profiles."""
    n = by_tgt_ptr.shape[0] - 1
    out = np.zeros(n, dtype=np.float64)
    for t in range(n):
        s = 0.0
        for j in range(by_tgt_ptr[t], by_tgt_ptr[t + 1]):
            s += lab_cnt[arc_row[j]]
        out[t] = s
    return out


@njit(cache=True)
def _merge_triples(idx_f, w_f, run_start, run_cnt, run_rid, n_runs, run_pos,
                   heap, out_lab, out_rid, out_w):
    """K-way merge of sorted runs -> (label, rid, weight) triples sorted by
    label (duplicates kept, emitted in run order)."""
    for r in range(n_runs):
        run_pos[r] = 0
    h = 0
    m = 0
    for r in range(n_runs):
        heap[h] = r
        hh = h
        h += 1
        while hh > 0:
            p = (hh - 1) // 2
            if idx_f[run_start[heap[hh]]] < idx_f[run_start[heap[p]]]:
                heap[hh], heap[p] = heap[p], heap[hh]
                hh = p
            else:
                break
    while h > 0:
        r = heap[0]
        pos = run_start[r] + run_pos[r]
        out_lab[m] = idx_f[pos]
        out_rid[m] = run_rid[r]
        out_w[m] = w_f[pos]
        m += 1
        run_pos[r] += 1
        if run_pos[r] >= run_cnt[r]:
            if h > 1:
                heap[0] = heap[h - 1]
            h -= 1
        hh = 0
        while h > 0:
            c = 2 * hh + 1
            if c >= h:
                break
            if c + 1 < h and idx_f[run_start[heap[c + 1]] + run_pos[heap[c + 1]]] < idx_f[run_start[heap[c]] + run_pos[heap[c]]]:
                c += 1
            if idx_f[run_start[heap[c]] + run_pos[heap[c]]] < idx_f[run_start[heap[hh]] + run_pos[heap[hh]]]:
                heap[hh], heap[c] = heap[c], heap[hh]
                hh = c
            else:
                break
    return m


class FastSparseEngine:
    """Vectorized sparse-label engine with emergent K (flat state, 2 paths)."""

    def __init__(self, inst, lam=0.4, theta=0.6, eps=0.95, seed=100,
                 use_numba=None, cold_order='cl', cand_mode='dominant_strict',
                 lazy_sweep=False, order_mode='degree_asc'):
        self.inst, self.lam, self.theta, self.eps = inst, lam, theta, eps
        self.cold_order = cold_order
        self.cand_mode = cand_mode
        self.lazy_sweep = lazy_sweep
        self.order_mode = order_mode
        self._abl_flags = 0
        self._sweeps_done = 0
        self.sweep_sizes = []
        # per-phase wall-time accumulation (self-timed: any driver loop gets
        # correct totals; keys: precompute, freeze, sweep, evolve)
        self.phase_times = {'freeze': 0.0, 'precompute': 0.0,
                            'sweep': 0.0, 'evolve': 0.0}
        self.floor_round = None
        n = inst.n
        self.n = n
        self.R = inst.pref.data.copy()
        self.p0 = inst.pref.data.copy()
        ip = inst.pref.indptr
        self.cell_dm, self.cell_ell = inst.cell_dm, inst.cell_ell
        self.ip = ip

        # weights
        d_cell = np.bincount(self.cell_ell, minlength=inst.l).astype(float)[self.cell_ell]
        sq = np.sqrt(d_cell)
        denom = np.repeat(np.add.reduceat(sq, ip[:-1]), np.diff(ip))
        self.alpha = sq / denom
        self.beta = np.sqrt(inst.m_row) / np.sqrt(inst.m_row).sum()

        # adjacency (CSR) + int64 views for the kernel
        self.out_ptr, self.out_idx = inst.adj.indptr, inst.adj.indices
        self.in_ptr, self.in_idx = inst.adj_t.indptr, inst.adj_t.indices
        self.dout = inst.d_out.astype(float)
        self.din = inst.d_in.astype(float)
        self.nE = float(self.dout.sum())
        self.ip64 = ip.astype(np.int64)
        self.out_ptr64 = self.out_ptr.astype(np.int64)
        self.out_idx64 = self.out_idx.astype(np.int32)
        self.in_ptr64 = self.in_ptr.astype(np.int64)
        self.in_idx64 = self.in_idx.astype(np.int32)
        self.m_row64 = inst.m_row.astype(np.int64)
        self.by_tgt_ptr64 = inst.by_tgt_ptr.astype(np.int64)
        self.by_tgt_idx64 = inst.by_tgt_idx.astype(np.int32)

        # arc-cell index (J) — precomputed lookups
        self.arc_row, self.arc_src, self.arc_cell = inst.arc_row, inst.arc_src, inst.arc_cell
        self.arc_src_cell = self._build_src_cell()
        self.cell_nf = np.diff(inst.cells_ptr).astype(float)  # |F| per cell (no self)
        self.cell_nf_safe = np.maximum(self.cell_nf, 1.0)
        self.arc_row64 = self.arc_row.astype(np.int32)
        self.arc_cell64 = self.arc_cell.astype(np.int32)
        self.arc_src_cell64 = self.arc_src_cell.astype(np.int32)
        self.arc_src64 = self.arc_src.astype(np.int32)
        # unique-arc view for phi maintenance: phi_ij is a property of the
        # trust arc alone (independent of the alternative), so all |A_i&cap;A_j|
        # J entries of one arc share one value. phi is stored once per
        # unique arc and gathered into J order on derivation.
        akeys = self.arc_row.astype(np.int64) * n + self.arc_src.astype(np.int64)
        ukeys, self.arc_eid = np.unique(akeys, return_inverse=True)
        self.arc_eid = self.arc_eid.astype(np.int32)
        self.u_row = (ukeys // n).astype(np.int32)
        self.u_src = (ukeys % n).astype(np.int32)
        self.u_row_ptr = np.concatenate((
            [0], np.cumsum(np.bincount(self.u_row, minlength=n)))).astype(np.int64)
        self.u_row_idx = np.argsort(self.u_row, kind='stable').astype(np.int32)
        self.u_src_ptr = np.concatenate((
            [0], np.cumsum(np.bincount(self.u_src, minlength=n)))).astype(np.int64)
        self.u_src_idx = np.argsort(self.u_src, kind='stable').astype(np.int32)
        # phi is incrementally maintained: singleton cold start => phi == 0
        # (distinct endpoints carry distinct singleton labels; no self-arcs)
        self._phi_arc = np.zeros(len(ukeys))
        self.cells_ptr = inst.cells_ptr
        self.arc_by_cell = inst.arc_by_cell

        # --- flat label state (single source of truth) ---
        # capacity = the support invariant's sharp bound 1+|N^out ∪ N^in|:
        # a reciprocal peer appears in both degree counts but contributes one
        # dominant label, so each reciprocal partner releases one slot
        # (Prop. support; fully reciprocal storage totals N+|E| slots,
        #  one-way arcs recover the difference one-for-one). Computed over
        # the full trust adjacency (co-expression-empty arcs carry no J
        # entry but still bound the candidate pool).
        if _HAVE_NUMBA:
            r = _recip_counts(self.out_ptr, self.out_idx,
                              self.in_ptr, self.in_idx)
        else:  # reference path: correctness over footprint
            oi = np.repeat(np.arange(n, dtype=np.int64),
                           np.diff(self.out_ptr))
            oj = self.out_idx.astype(np.int64)
            keys = np.sort(oi * n + oj)
            rev = oj * n + oi
            pos = np.searchsorted(keys, rev)
            np.minimum(pos, keys.size - 1, out=pos)
            r = np.bincount(oi[keys[pos] == rev], minlength=n)
        cap = (1 + inst.d_out.astype(np.int64)
               + inst.d_in.astype(np.int64) - r)
        if self.cand_mode == 'union':
            # union ablation: the second round's candidate base from the
            # singleton start is exactly the deduplicated 2-hop ball
            # |N_i ∪ (∪_{j∈N_i} N_j)| (arc symmetry covers {i} itself);
            # sizing regions to it keeps the overflow valve from firing
            # on the pools that actually occur, so the incremental phi
            # bookkeeping stays on the clean in-place commit path
            cap = np.maximum(
                cap, _ball2_counts(self.out_ptr, self.out_idx,
                                   self.in_ptr, self.in_idx))
        self._cap = cap
        self.lab_ptr = np.concatenate(([0], np.cumsum(cap))).astype(np.int64)
        self.lab_cnt = np.zeros(n, dtype=np.int64)
        self.lab_idx_flat = np.full(int(self.lab_ptr[-1]), -1, dtype=np.int32)
        self.lab_w_flat = np.zeros(int(self.lab_ptr[-1]), dtype=float)
        self.M_in = np.zeros(n)
        self.M_out = np.zeros(n)
        self.memb_count = np.zeros(n, dtype=np.int64)

        # binary support of P (denominator side of the S^T P centroid form)
        self._B = sparse.csr_matrix(
            (np.ones(len(self.R)), self.inst.pref.indices, self.inst.pref.indptr),
            shape=self.inst.pref.shape)

        # references / caches
        self.rbar = np.zeros(len(self.R))
        self.n_labels_history = []
        self._label_arrays_dirty = True
        self._dm_flat = None
        self._S_csr = None

        self._init_singleton_labels()

        # unique trust pairs for Q metrics (built once, static, vectorized)
        h_all = np.repeat(np.arange(n, dtype=np.int64),
                          np.diff(self.out_ptr).astype(np.int64))
        keys = np.unique(h_all * n + self.out_idx.astype(np.int64))
        self.trust_h = (keys // n).astype(np.int32)
        self.trust_j = (keys % n).astype(np.int32)

        # numba path + scratch buffers
        self.use_numba = _HAVE_NUMBA if use_numba is None else bool(use_numba)
        self._scratch = None

    # ------------------------------------------------------------- init utils
    def _init_singleton_labels(self):
        for i in range(self.n):
            self.lab_idx_flat[self.lab_ptr[i]] = i
            self.lab_w_flat[self.lab_ptr[i]] = 1.0
            self.lab_cnt[i] = 1
        self.memb_count[:] = 1
        self.M_in[:] = self.din
        self.M_out[:] = self.dout
        self._label_arrays_dirty = True

    def _build_src_cell(self):
        """Position of cell (arc_src, ell(arc_cell)) — vectorized lookup."""
        L = self.inst.l
        ckeys = self.cell_dm.astype(np.int64) * L + self.cell_ell
        if ckeys.size > 1 and np.any(np.diff(ckeys) <= 0):
            order = np.argsort(ckeys)
            ckeys = ckeys[order]
            base = order
        else:
            base = None
        akeys = self.arc_src.astype(np.int64) * L + self.cell_ell[self.arc_cell]
        pos = np.searchsorted(ckeys, akeys)
        if base is not None:
            pos = base[pos]
        return pos.astype(np.int64)

    # ---------------------------------------------- flat label arrays (cache)
    def _rebuild_label_arrays(self):
        """Build flat triples + sparse membership matrix S from flat state."""
        cnt = self.lab_cnt
        T = int(cnt.sum())
        dms = np.repeat(np.arange(self.n, dtype=np.int64), cnt)
        starts = np.repeat(self.lab_ptr[:-1], cnt)
        toff = np.arange(T) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        g = starts + toff
        self._dm_flat = (dms, self.lab_idx_flat[g], self.lab_w_flat[g])
        K_max = int(self._dm_flat[1].max()) + 1 if T else 1
        self._S_csr = sparse.csr_matrix(
            (self._dm_flat[2], (dms, self._dm_flat[1])), shape=(self.n, K_max))
        self._label_arrays_dirty = False

    def _pair_dots(self, h_ids, j_ids, chunk=500_000):
        """<s_h, s_j> for each pair, via a chunked sorted-key join.

        scipy's per-row fancy indexing (S[h].multiply(S[j])) costs tens of
        microseconds per row and materializes huge intermediates; here each
        chunk expands both endpoints' flat labels, joins on (pair, label)
        keys, and reduces with bincount.  Mathematically identical.
        """
        n_pairs = len(h_ids)
        n_lab = self.n
        out = np.empty(n_pairs)
        lp, cnt = self.lab_ptr, self.lab_cnt
        idx_f, w_f = self.lab_idx_flat, self.lab_w_flat
        for a0 in range(0, n_pairs, chunk):
            a1 = min(a0 + chunk, n_pairs)
            m = a1 - a0

            def side(ids):
                c = cnt[ids]
                t = int(c.sum())
                s = np.repeat(lp[ids], c)
                o = np.arange(t) - np.repeat(np.cumsum(c) - c, c)
                pl = np.repeat(np.arange(m, dtype=np.int64), c)
                return pl * n_lab + idx_f[s + o], w_f[s + o], pl

            kr, wr, pl_r = side(h_ids[a0:a1])
            ks, ws, pl_s = side(j_ids[a0:a1])
            o_r = np.argsort(kr, kind='stable')
            kr_sorted = kr[o_r]
            pos = np.minimum(np.searchsorted(kr_sorted, ks), len(kr_sorted) - 1)
            hit = kr_sorted[pos] == ks
            contrib = np.where(hit, ws * wr[o_r[pos]], 0.0)
            out[a0:a1] = np.bincount(pl_s, weights=contrib, minlength=m)
        return out

    def _precompute_arc_data(self):
        """Refresh dev/inflow/phisum from the incrementally-maintained phi.

        phi itself is never recomputed after the (zero) cold start: every
        commit applies <s_new - s_old, s_other> to its incident arcs, so the
        sweep-start bincounts below always see the current label state.
        """
        _t0 = time.time()
        if self._label_arrays_dirty:
            self._rebuild_label_arrays()
        phi = self._phi_arc[self.arc_eid]
        dev = phi * (self.R[self.arc_src_cell] - self.R[self.arc_cell]) \
              / self.cell_nf_safe[self.arc_cell]
        na = len(self.arc_row)
        inflow_all = np.bincount(self.arc_cell, weights=dev, minlength=len(self.R)) \
            if na > 0 else np.zeros(len(self.R))
        phi_sum_all = np.bincount(self.arc_cell,
                                  weights=phi / self.cell_nf_safe[self.arc_cell],
                                  minlength=len(self.R)) \
            if na > 0 else np.zeros(len(self.R))
        self._dev_arc = dev
        self._inflow_all = inflow_all
        self._phisum_all = phi_sum_all
        self.phase_times['precompute'] += time.time() - _t0

    # ------------------------------------------------------------- Phase 1
    def _expand_range(self, a, b):
        """(cell, label, weight) expansion for DMs in [a, b)."""
        cnt = self.lab_cnt[a:b]
        T = int(cnt.sum())
        if T == 0:
            e = np.empty(0, dtype=np.int64)
            return e, e, np.empty(0)
        td = np.repeat(np.arange(a, b, dtype=np.int64), cnt)
        tstart = np.repeat(self.lab_ptr[a:b], cnt)
        toff = np.arange(T) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        g = tstart + toff
        tlab = self.lab_idx_flat[g]
        tw = self.lab_w_flat[g]
        reps = self.m_row64[td]
        tot = int(reps.sum())
        if tot == 0:
            e = np.empty(0, dtype=np.int64)
            return e, e, np.empty(0)
        rstart = np.cumsum(reps) - reps
        off = np.arange(tot) - np.repeat(rstart, reps)
        c_cell = np.repeat(self.ip64[td], reps) + off
        c_lab = np.repeat(tlab, reps)
        c_w = np.repeat(tw, reps)
        return c_cell, c_lab, c_w

    def freeze(self):
        """Vectorized centroid + rbar in the S^T P sparse-product form.

        num = S^T P_R (values = current R), den = S^T B (binary support);
        both products share one structural pattern, so the centroid is an
        elementwise quotient on it.  rbar folds the centroid back over cells
        with a chunked (cell, label) expansion + bincount -- bounded transient
        memory at any label-explosion scale.
        """
        _t0 = time.time()
        if self._label_arrays_dirty:
            self._rebuild_label_arrays()
        L = self.inst.l
        nP = len(self.R)

        P_R = sparse.csr_matrix(
            (self.R, self.inst.pref.indices, self.inst.pref.indptr),
            shape=self.inst.pref.shape)
        S = self._S_csr
        num = (S.T @ P_R).tocsr()
        den = (S.T @ self._B).tocsr()
        # den's pattern is canonical (positive weights, nothing pruned); num
        # may drop entries whose sum is exactly 0 (normalized rating == 0),
        # so align num onto den's pattern with zeros filled in
        d_rows = np.repeat(np.arange(den.shape[0], dtype=np.int64),
                           np.diff(den.indptr))
        d_keys = d_rows * L + den.indices
        n_rows = np.repeat(np.arange(num.shape[0], dtype=np.int64),
                           np.diff(num.indptr))
        n_keys = n_rows * L + num.indices
        pos = np.searchsorted(d_keys, n_keys)
        num_at = np.zeros(len(den.data))
        num_at[pos] = num.data
        cent_data = np.where(den.data > 1e-12,
                             num_at / np.maximum(den.data, 1e-12), 0.0)
        # sorted global key array: rows ascending, cols ascending within row
        uk = d_keys
        cv = cent_data
        del num, den, P_R, d_rows, n_rows, n_keys, pos, num_at

        # pass B: rbar over cells, chunked
        self.rbar = np.zeros(nP)
        ROWS_PER_CHUNK = 8_000_000
        rows_per_dm = self.m_row64 * self.lab_cnt
        cum = np.cumsum(rows_per_dm)
        a = 0
        while a < self.n:
            base = int(cum[a - 1]) if a > 0 else 0
            b = int(np.searchsorted(cum, base + ROWS_PER_CHUNK, side='right'))
            if b <= a:
                b = a + 1
            b = min(b, self.n)
            c_cell, c_lab, c_w = self._expand_range(a, b)
            if c_cell.size:
                key = c_lab.astype(np.int64) * L + self.cell_ell[c_cell]
                pos = np.searchsorted(uk, key)
                self.rbar += np.bincount(c_cell, weights=c_w * cv[pos],
                                         minlength=nP)
            del c_cell, c_lab, c_w, key, pos
            a = b
        self.phase_times['freeze'] += time.time() - _t0

    def min_cl_com(self):
        dev = np.add.reduceat(self.alpha * np.abs(self.R - self.rbar), self.ip[:-1])
        return 1.0 - dev.max()

    # ------------------------------------------------------------- Phase 2
    def _candidate_labels(self, i):
        """Candidate base, sorted (reference path).

        cand_mode='union': all labels of self + neighbors (LPA-style; the
        pool grows like sum of neighborhood label counts).
        cand_mode='dominant': own labels (status quo) plus each neighbor's
        dominant label -- pool bounded by degree + own label count.
        """
        lp, cnt = self.lab_ptr, self.lab_cnt
        if self.cand_mode in ('dominant', 'dominant_strict'):
            def dom(v):
                a, b = lp[v], lp[v] + cnt[v]
                w = self.lab_w_flat[a:b]
                return self.lab_idx_flat[a + int(np.argmax(w))]
            if self.cand_mode == 'dominant_strict':
                arrs = [np.array([dom(i)])]
            else:
                arrs = [self.lab_idx_flat[lp[i]:lp[i] + cnt[i]]]
            arrs += [np.array([dom(j)]) for j in
                     self.out_idx[self.out_ptr[i]:self.out_ptr[i + 1]]]
            arrs += [np.array([dom(h)]) for h in
                     self.in_idx[self.in_ptr[i]:self.in_ptr[i + 1]]]
        else:
            arrs = [self.lab_idx_flat[lp[i]:lp[i] + cnt[i]]]
            for j in self.out_idx[self.out_ptr[i]:self.out_ptr[i + 1]]:
                arrs.append(self.lab_idx_flat[lp[j]:lp[j] + cnt[j]])
            for h in self.in_idx[self.in_ptr[i]:self.in_ptr[i + 1]]:
                arrs.append(self.lab_idx_flat[lp[h]:lp[h] + cnt[h]])
        return np.unique(np.concatenate(arrs))

    def _q_scores_all(self, i, qlab):
        """Q-scores for query labels (live labels, one neighbor table)."""
        out_nbrs = self.out_idx[self.out_ptr[i]:self.out_ptr[i + 1]]
        in_nbrs = self.in_idx[self.in_ptr[i]:self.in_ptr[i + 1]]
        lp, cnt = self.lab_ptr, self.lab_cnt
        labs = [self.lab_idx_flat[lp[j]:lp[j] + cnt[j]] for j in out_nbrs] \
            + [self.lab_idx_flat[lp[h]:lp[h] + cnt[h]] for h in in_nbrs]
        if labs:
            la = np.concatenate(labs)
            wa = np.concatenate([self.lab_w_flat[lp[j]:lp[j] + cnt[j]] for j in out_nbrs]
                                + [self.lab_w_flat[lp[h]:lp[h] + cnt[h]] for h in in_nbrs])
            order = np.argsort(la, kind='stable')
            la = la[order]
            cs = np.concatenate(([0.0], np.cumsum(wa[order])))
            lo = np.searchsorted(la, qlab, side='left')
            hi = np.searchsorted(la, qlab, side='right')
            obs = (cs[hi] - cs[lo]) / self.nE
        else:
            obs = np.zeros(len(qlab))
        null = (self.dout[i] * self.M_in[qlab]
                + self.din[i] * self.M_out[qlab]) / (self.nE * self.nE)
        return obs - null

    def _cells_of(self, hs):
        """Cells of DMs hs (order preserved) with beta*alpha weights."""
        ip = self.ip64
        lens = self.m_row64[hs]
        tot = int(lens.sum())
        if tot == 0:
            return (np.empty(0, dtype=np.int64), np.empty(0, dtype=float))
        starts = np.concatenate(([0], np.cumsum(lens)[:-1]))
        off = np.arange(tot) - np.repeat(starts, lens)
        cells = np.repeat(ip[hs], lens) + off
        wts = np.repeat(self.beta[hs], lens) * self.alpha[cells]
        return cells, wts

    def _lookahead_batch(self, i, cand_list):
        """Per-candidate adjustment scores gamma_k over impact cells only."""
        ip = self.ip
        t0, t1 = self.inst.by_tgt_ptr[i], self.inst.by_tgt_ptr[i + 1]
        farcs = self.inst.by_tgt_idx[t0:t1]
        fcells = self.arc_cell[farcs]
        frows = self.arc_row[farcs]
        own0, own1 = ip[i], ip[i + 1]

        inb = self.in_idx[self.in_ptr[i]:self.in_ptr[i + 1]]
        hs = np.empty(1 + len(inb), dtype=np.int64)
        hs[0] = i
        hs[1:] = inb
        imp_cells, imp_wt = self._cells_of(hs)
        p0_imp = self.p0[imp_cells]

        lens = self.m_row64[hs]
        block = np.concatenate(([0], np.cumsum(lens)))
        pos_o = np.arange(own1 - own0)
        lp, cnt = self.lab_ptr, self.lab_cnt
        i0 = lp[i]
        ci = cnt[i]
        i_k = self.lab_idx_flat[i0:i0 + ci]
        i_w = self.lab_w_flat[i0:i0 + ci]
        if len(fcells) > 0:
            pos_h = np.searchsorted(inb, frows) + 1
            pos_f = block[pos_h] + (fcells - ip[frows])
            nf_f = self.cell_nf_safe[fcells]
            fl = [self.lab_idx_flat[lp[r]:lp[r] + cnt[r]] for r in frows]
            fwl = [self.lab_w_flat[lp[r]:lp[r] + cnt[r]] for r in frows]
            la = np.concatenate(fl)
            wa = np.concatenate(fwl)
            rid = np.repeat(
                np.arange(len(frows)),
                np.fromiter((len(x) for x in fl), dtype=np.int64, count=len(fl)))
            order = np.argsort(la, kind='stable')
            la, wa, rid = la[order], wa[order], rid[order]
            phi_i_arc = np.zeros(len(frows))
            for k2, w2 in zip(i_k, i_w):
                lo2 = np.searchsorted(la, k2, side='left')
                hi2 = np.searchsorted(la, k2, side='right')
                phi_i_arc[rid[lo2:hi2]] += w2 * wa[lo2:hi2]
            r_i_at_fcell = self.R[self.arc_src_cell[farcs]]
            inflow_f = self._inflow_all[fcells] \
                - phi_i_arc * (r_i_at_fcell - self.R[fcells]) / nf_f
            phisum_f = self._phisum_all[fcells] - phi_i_arc / nf_f
            R_f = self.R[fcells]
            rbar_f = self.rbar[fcells]

        phibar_o = np.maximum(self._phisum_all[own0:own1], 0.0)
        new_o = (self.lam * self.rbar[own0:own1]
                 + (1 - self.lam) * ((1 - phibar_o) * self.R[own0:own1]
                                     + self._inflow_all[own0:own1]))

        t = self.R[imp_cells].copy()
        t[pos_o] = new_o

        gamma = {}
        for k in cand_list:
            if len(fcells) > 0:
                s_h_k = np.zeros(len(frows))
                lo3 = np.searchsorted(la, k, side='left')
                hi3 = np.searchsorted(la, k, side='right')
                s_h_k[rid[lo3:hi3]] = wa[lo3:hi3]
                phibar_excl = np.maximum(phisum_f - s_h_k / nf_f, 0.0)
                t[pos_f] = (self.lam * rbar_f
                            + (1 - self.lam) * ((1 - phibar_excl) * R_f + inflow_f))
            gamma[k] = -float(np.sum(imp_wt * np.abs(t - p0_imp)))
            if len(fcells) > 0:
                t[pos_f] = R_f
        return gamma

    def _commit(self, i, ks, ws):
        """Write new labels (sorted ks, aligned ws) into i's flat region."""
        i0 = self.lab_ptr[i]
        ci = self.lab_cnt[i]
        din_i, dout_i = self.din[i], self.dout[i]
        old_k = self.lab_idx_flat[i0:i0 + ci]
        old_w = self.lab_w_flat[i0:i0 + ci]
        for k, w in zip(old_k, old_w):
            self.M_in[k] -= din_i * w
            self.M_out[k] -= dout_i * w
        for k, w in zip(ks, ws):
            self.M_in[k] += din_i * w
            self.M_out[k] += dout_i * w
        old_set = set(old_k.tolist())
        new_set = set(int(k) for k in ks)
        for k in old_set - new_set:
            self.memb_count[k] -= 1
        for k in new_set - old_set:
            self.memb_count[k] += 1
        # incremental phi maintenance (mirrors the kernel)
        dlab = np.concatenate([old_k, ks])
        dw = np.concatenate([-old_w, ws])
        if len(dlab) and self._phi_arc is not None:
            def arc_dot(other):
                lp = self.lab_ptr[other]
                ok = self.lab_idx_flat[lp:lp + self.lab_cnt[other]]
                ow = self.lab_w_flat[lp:lp + self.lab_cnt[other]]
                pos = np.searchsorted(ok, dlab)
                pos = np.minimum(pos, len(ok) - 1)
                hit = ok[pos] == dlab
                return float(np.sum(dw[hit] * ow[pos[hit]]))
            for a in range(self.u_row_ptr[i], self.u_row_ptr[i + 1]):
                au = self.u_row_idx[a]
                self._phi_arc[au] += arc_dot(self.u_src[au])
            for a in range(self.u_src_ptr[i], self.u_src_ptr[i + 1]):
                au = self.u_src_idx[a]
                self._phi_arc[au] += arc_dot(self.u_row[au])
        self.lab_idx_flat[i0:i0 + len(ks)] = ks
        self.lab_w_flat[i0:i0 + len(ks)] = ws
        self.lab_cnt[i] = len(ks)
        self._label_arrays_dirty = True

    def _grow_regions(self, dms):
        """Double the capacity of the given DMs (overflow safety valve)."""
        factor = np.ones(self.n, dtype=np.int64)
        factor[dms] = 2
        self._rebuild_regions(self._cap * factor)

    def _grow_regions_to(self, need):
        """Grow specific regions to at least the requested sizes.

        Used by external seeds (_seed_labels): an imported membership row
        is outside the support invariant's scope -- the bound governs the
        process's own updates -- so its regions grow to the import size.
        """
        new_cap = self._cap.copy()
        for i, k in need.items():
            if k > new_cap[i]:
                new_cap[i] = k
        self._rebuild_regions(new_cap)

    def _rebuild_regions(self, new_cap):
        """Relayout the flat region arrays under a new capacity vector."""
        new_ptr = np.concatenate(([0], np.cumsum(new_cap))).astype(np.int64)
        new_idx = np.full(int(new_ptr[-1]), -1, dtype=np.int32)
        new_w = np.zeros(int(new_ptr[-1]))
        for i in range(self.n):
            s0, c = self.lab_ptr[i], self.lab_cnt[i]
            d0 = new_ptr[i]
            new_idx[d0:d0 + c] = self.lab_idx_flat[s0:s0 + c]
            new_w[d0:d0 + c] = self.lab_w_flat[s0:s0 + c]
        self._cap = new_cap
        self.lab_ptr = new_ptr
        self.lab_idx_flat = new_idx
        self.lab_w_flat = new_w
        self._label_arrays_dirty = True

    def _process_dm(self, i):
        """Reference-path processing of one DM (NumPy fallback). STALE for
        cand_mode='dominant_strict': it predates strict discovery and
        is not maintained against the kernel in that mode; all reported
        results use the compiled kernel."""
        i = int(i)
        if self.lab_cnt[i] == 0:
            return
        qlab = self._candidate_labels(i)
        if qlab.size == 0:
            return
        sc = self._q_scores_all(i, qlab)
        best = sc.max()
        keep = sc >= self.theta * best
        if not keep.any():
            keep[np.argmax(sc)] = True
        cand = qlab[keep]
        gamma = self._lookahead_batch(i, cand)
        g = np.array([gamma[int(k)] for k in cand])
        e = np.exp(g - g.max())
        w_new = e / e.sum()

        i0 = self.lab_ptr[i]
        ci = self.lab_cnt[i]
        own = self.lab_idx_flat[i0:i0 + ci]
        own_w = self.lab_w_flat[i0:i0 + ci]
        pos = np.searchsorted(qlab, own)
        old_q = float(np.sum(sc[pos] * own_w))
        new_q = float(np.sum(w_new * sc[keep]))
        if new_q < old_q - 1e-12:
            return
        while len(cand) > self._cap[i]:
            self._grow_regions([i])
        self._commit(i, cand, w_new)

    def _alloc_scratch(self):
        """Kernel scratch. Two sizing principles:

        - run/merge bookkeeping (s_run_*, s_heap) is per ARC, bounded by the
          max J-in-degree (or the E-degree sum for stage 1), never by label
          entries;
        - the follower merge OUTPUT (s_fls/s_frids/s_fws) is bounded by the
          live label mass crossing each DM's J-in-arcs, times a 2x growth
          headroom. The former cap-based bound (sum of neighbor capacities
          over all J-arcs) was 400x loose on hub DMs and allocated ~72 GB
          of (mostly untouched) address space. A kernel guard skips a DM if
          its merged table would exceed the allocation, and the wrapper
          re-checks the live bound before every sweep.
        """
        cap = self._cap
        m_row = self.m_row64

        def sum_over_in(vals):
            tgt = np.repeat(np.arange(self.n), np.diff(self.in_ptr64))
            return np.bincount(tgt, weights=vals[self.in_idx64].astype(float),
                               minlength=self.n).astype(np.int64)

        def sum_over_out(vals):
            src_ = np.repeat(np.arange(self.n), np.diff(self.out_ptr64))
            return np.bincount(src_, weights=vals[self.out_idx64].astype(float),
                               minlength=self.n).astype(np.int64)

        imp_size = m_row + sum_over_in(m_row)
        union_cap = cap + sum_over_in(cap) + sum_over_out(cap)
        max_imp = int(max(imp_size.max(), (np.diff(self.in_ptr64)).max() + 1,
                          cap.max()))
        max_cand = int(union_cap.max()) + 1
        # per-ARC run bound: J-in-degree or the E-degree sum, whichever larger
        nfarc = np.diff(self.by_tgt_ptr64)
        deg_sum = (np.diff(self.out_ptr64)).max() + (np.diff(self.in_ptr64)).max()
        max_runs = int(max(nfarc.max() if nfarc.size else 0, deg_sum)) + 2
        # follower merge output: live label mass x 2 headroom
        fw_live = _row_label_mass(self.by_tgt_ptr64, self.arc_row,
                                  self.lab_cnt)
        self._fw_alloc = max(int(fw_live.max()) * 2 + 16, 1 << 20)
        S = {}
        for name in ('s_qlab', 's_cand', 's_la', 's_las'):
            S[name] = np.zeros(max_cand, dtype=np.int64)
        for name in ('s_sc', 's_sc2', 's_gam', 's_wnew', 's_wa', 's_cs'):
            S[name] = np.zeros(max_cand)
        for name in ('s_imp_cells', 's_prefix', 's_posf'):
            S[name] = np.zeros(max_imp, dtype=np.int64)
        for name in ('s_fls', 's_frids'):
            S[name] = np.zeros(self._fw_alloc, dtype=np.int64)
        S['s_fws'] = np.zeros(self._fw_alloc)
        for name in ('s_imp_wt', 's_p0imp', 's_t', 's_phif', 's_nf',
                     's_inflowf', 's_phisumf', 's_Rf', 's_rbarf',
                     's_p0f', 's_wf', 's_shk', 's_dw'):
            S[name] = np.zeros(max_imp)
        s_dlab_size = 2 * max_cand + 2
        S['s_dlab'] = np.zeros(s_dlab_size, dtype=np.int64)
        S['s_dw'] = np.zeros(s_dlab_size)
        for name in ('s_run_start', 's_run_cnt', 's_run_pos', 's_run_rid',
                     's_heap'):
            S[name] = np.zeros(max_runs, dtype=np.int64)
        S['overflow_dms'] = np.zeros(self.n, dtype=np.int64)
        S['ovf_off'] = np.zeros(self.n, dtype=np.int64)
        S['ovf_cnt'] = np.zeros(self.n, dtype=np.int64)
        ovf_cap = min(16_000_000, max(1, int(union_cap.sum())))
        S['ovf_idx'] = np.zeros(ovf_cap, dtype=np.int64)
        S['ovf_w'] = np.zeros(ovf_cap)
        self._scratch = S

    def _absorb_overflow(self, dms, offs, cnts, ovf_idx, ovf_w):
        """Absorb in-kernel overflow commits: grow the affected regions and
        copy the buffered labels in (one rebuild, no per-DM python work)."""
        new_cap = self._cap.copy()
        need = np.maximum(2 * cnts + 8, new_cap[dms])
        new_cap[dms] = need
        new_ptr = np.concatenate(([0], np.cumsum(new_cap))).astype(np.int64)
        new_idx = np.full(int(new_ptr[-1]), -1, dtype=np.int32)
        new_w = np.zeros(int(new_ptr[-1]))
        old_ptr, old_cnt = self.lab_ptr, self.lab_cnt
        for i in range(self.n):
            s0, c = old_ptr[i], old_cnt[i]
            if c:
                d0 = new_ptr[i]
                new_idx[d0:d0 + c] = self.lab_idx_flat[s0:s0 + c]
                new_w[d0:d0 + c] = self.lab_w_flat[s0:s0 + c]
        for j in range(len(dms)):
            dm = dms[j]
            o, c = offs[j], cnts[j]
            d0 = new_ptr[dm]
            new_idx[d0:d0 + c] = ovf_idx[o:o + c]
            new_w[d0:d0 + c] = ovf_w[o:o + c]
            self.lab_cnt[dm] = c
        self._cap = new_cap
        self.lab_ptr = new_ptr
        self.lab_idx_flat = new_idx
        self.lab_w_flat = new_w
        self._label_arrays_dirty = True

    def set_ablation(self, skip_qprune=False, linear_weights=False,
                     always_accept=False):
        """Ablation switches for the four-stage membership update (all off =
        the bit-exact production path). skip_qprune: every discovered
        candidate joins the membership base (Q-scores are still computed,
        the acceptance test consumes them); linear_weights: linear shift
        normalization of the negated lookahead costs replaces the softmax
        (strictly positive weights, no per-visit annihilation); always_
        accept: each trial row is committed unconditionally."""
        self._abl_flags = ((1 if skip_qprune else 0)
                           | (2 if linear_weights else 0)
                           | (4 if always_accept else 0))

    def _sweep_numba(self, order):
        if self._scratch is None:
            self._alloc_scratch()
        s = self._scratch
        # pre-sweep check: live follower-mass bound vs allocation; grow the
        # three merge-output arrays if the 2x headroom is exceeded
        fw_live = _row_label_mass(self.by_tgt_ptr64, self.arc_row,
                                  self.lab_cnt)
        need_alloc = int(fw_live.max()) * 2 + 16
        if need_alloc > self._fw_alloc:
            self._fw_alloc = need_alloc
            s['s_fls'] = np.zeros(need_alloc, dtype=np.int64)
            s['s_frids'] = np.zeros(need_alloc, dtype=np.int64)
            s['s_fws'] = np.zeros(need_alloc)
            self._scratch = s
        n_ov, n_fwskip = _sweep_kernel(
            order, self.lam, self.theta, self.nE,
            2 if self.cand_mode == 'dominant_strict' else (1 if self.cand_mode == 'dominant' else 0),
            self._abl_flags,
            self.R, self.p0, self.rbar, self.alpha, self.beta,
            self.ip64, self.out_ptr64, self.out_idx64,
            self.in_ptr64, self.in_idx64, self.m_row64,
            self.dout, self.din,
            self.by_tgt_ptr64, self.by_tgt_idx64,
            self.arc_row64, self.arc_src64, self.arc_cell64, self.arc_src_cell64,
            self.cell_nf_safe, self._inflow_all, self._phisum_all,
            self.lab_ptr, self.lab_cnt, self.lab_idx_flat, self.lab_w_flat,
            self.M_in, self.M_out, self.memb_count,
            s['s_qlab'], s['s_sc'], s['s_sc2'], s['s_cand'], s['s_gam'],
            s['s_wnew'], s['s_la'], s['s_wa'], s['s_las'], s['s_cs'],
            s['s_imp_cells'], s['s_imp_wt'], s['s_p0imp'], s['s_t'], s['s_phif'],
            s['s_fls'], s['s_fws'], s['s_frids'], s['s_prefix'], s['s_posf'],
            s['s_nf'], s['s_inflowf'],
            s['s_phisumf'], s['s_Rf'], s['s_rbarf'], s['s_p0f'], s['s_wf'],
            s['s_shk'], s['s_dlab'], s['s_dw'],
            s['s_run_start'], s['s_run_cnt'], s['s_run_pos'],
            s['s_run_rid'], s['s_heap'],
            self._phi_arc, self.u_row_ptr, self.u_row_idx,
            self.u_src_ptr, self.u_src_idx, self.u_row, self.u_src,
            s['ovf_idx'], s['ovf_w'], s['ovf_off'], s['ovf_cnt'],
            s['overflow_dms'])
        if n_fwskip > 0:
            # mid-sweep label growth exceeded the headroom: grow to the full
            # capacity bound for future sweeps (skipped DMs untouched this
            # sweep; validated never to fire on all four datasets)
            print(f'warning: follower scratch overflow, {n_fwskip} DM(s) '
                  'skipped this sweep; growing allocation', flush=True)
            tgt_of_arc = np.repeat(np.arange(self.n, dtype=np.int64),
                                   np.diff(self.by_tgt_ptr64))
            fw_cap = np.bincount(tgt_of_arc,
                                 weights=self._cap.astype(float)[
                                     self.arc_row64.astype(np.int64)],
                                 minlength=self.n)
            big = int(fw_cap.max()) + 16
            s['s_fls'] = np.zeros(big, dtype=np.int64)
            s['s_frids'] = np.zeros(big, dtype=np.int64)
            s['s_fws'] = np.zeros(big)
            self._fw_alloc = big
            self._scratch = s
        if n_ov > 0:
            self._absorb_overflow(s['overflow_dms'][:n_ov].copy(),
                                  s['ovf_off'][:n_ov], s['ovf_cnt'][:n_ov],
                                  s['ovf_idx'], s['ovf_w'])
            self._scratch = None     # capacities changed -> resize scratch
        self._label_arrays_dirty = True

    def phase2(self):
        """Sequential membership sweep (Phase 2).

        Visit order by order_mode: 'degree_asc' (default; the paper's
        periphery-first schedule, ascending |N_i|), 'degree_desc' (hub-first
        ablation), 'natural' (node-id ablation), or the legacy CL-ordered sweep
        with the cold_order tie-break at t=0.
        """
        _t0 = time.time()
        self._precompute_arc_data()
        if self.order_mode == 'degree_desc':
            # ablation: hub-first schedule (descending total degree)
            if not hasattr(self, '_deg_desc_order'):
                self._deg_desc_order = np.argsort(self.dout + self.din,
                                                  kind='stable')[::-1].copy()
            order = self._deg_desc_order
            cc = None
        elif self.order_mode == 'degree_asc':
            # default: periphery-first schedule, ascending |N_i| (the
            # deduplicated trust neighborhood -- Algorithm 1's ranking; on
            # fully reciprocal storage it coincides with ascending degree)
            if not hasattr(self, '_deg_asc_order'):
                self._deg_asc_order = np.argsort(self._cap,
                                                 kind='stable').copy()
            order = self._deg_asc_order
            cc = None
        elif self.order_mode == 'natural':
            # ablation: persistent dataset (node-id) order
            if not hasattr(self, '_natural_order'):
                self._natural_order = np.arange(self.n, dtype=np.int64)
            order = self._natural_order
            cc = None
        elif self._sweeps_done == 0 and self.cold_order == 'degree':
            order = np.argsort(self.dout + self.din, kind='stable')
            cc = None
        else:
            cc = 1 - np.add.reduceat(self.alpha * np.abs(self.R - self.rbar), self.ip[:-1])
            order = np.argsort(cc)
        self._sweeps_done += 1
        if self.lazy_sweep and self._sweeps_done > 1:
            # serve only the below-floor DMs (ascending CL); at t=0 all CL=1,
            # so the filter starts from the second sweep on
            if cc is None:
                cc = 1 - np.add.reduceat(self.alpha * np.abs(self.R - self.rbar), self.ip[:-1])
            order = order[cc[order] < self.eps]
        self.sweep_sizes.append(int(len(order)))
        if len(order) > 0:
            if self.use_numba and _HAVE_NUMBA:
                self._sweep_numba(order)
            else:
                for i in order:
                    self._process_dm(i)
        self.phase_times['sweep'] += time.time() - _t0

    # ------------------------------------------------------------- Phase 3
    def phase3(self):
        """vectorized evolution sweep (reuses precomputed arc data if fresh)."""
        _t0 = time.time()
        if not hasattr(self, '_phi_arc') or self._label_arrays_dirty:
            self._precompute_arc_data()
        contrib = np.bincount(self.arc_cell, weights=self._dev_arc,
                              minlength=len(self.R))
        self.R = self.lam * self.rbar + (1 - self.lam) * (self.R + contrib)
        self.phase_times['evolve'] += time.time() - _t0

    # ------------------------------------------------------------- run
    def run(self, rounds=50, verbose=False, tol=1e-5, stop_at_floor=True):
        """Run the CRP. With stop_at_floor=False the loop continues to
        `rounds` even after the floor, recording the first attainment in
        self.floor_round (for fixed-point observation)."""
        t0 = time.time()
        prev_R = None
        prev_rbar = None
        self.floor_round = None
        for t in range(rounds + 1):
            self.freeze()
            mn = self.min_cl_com()
            n_active = int((self.memb_count > 0).sum())
            self.n_labels_history.append(n_active)
            if verbose:
                print(f"  round {t}: minCLcom={mn:.4f} active_labels={n_active}")
            if t > 0 and mn >= self.eps and n_active < self.n:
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
            self.phase2()
            self.phase3()
            gc.collect()
        return rounds, time.time() - t0

    # ------------------------------------------------------------- metrics
    def metrics(self):
        if self._label_arrays_dirty:
            self._rebuild_label_arrays()
        cc_arr = 1 - np.add.reduceat(self.alpha * np.abs(self.R - self.rbar), self.ip[:-1])
        gbar = np.bincount(self.cell_ell, weights=self.R, minlength=self.inst.l) \
            / np.maximum(np.bincount(self.cell_ell, minlength=self.inst.l), 1)
        cl_arr = 1 - np.add.reduceat(self.alpha * np.abs(self.R - gbar[self.cell_ell]), self.ip[:-1])
        gcl = float(self.beta @ cl_arr)
        gcc = float(self.beta @ cc_arr)

        # Q over trust arcs (sparse matrix product / chunked join when large)
        if len(self.trust_h) > 500_000:
            obs = float(self._pair_dots(self.trust_h.astype(np.int64),
                                        self.trust_j.astype(np.int64)).sum()) \
                / self.nE
        else:
            S = self._S_csr
            S_h = S[self.trust_h]
            S_j = S[self.trust_j]
            obs = float(S_h.multiply(S_j).sum()) / self.nE
        p_null = self.M_in * self.M_out
        null_total = float(p_null[p_null > 0].sum())
        null = null_total / self.nE ** 2
        q = obs - null

        adj = float(self.beta @ np.add.reduceat(self.alpha * np.abs(self.R - self.p0), self.ip[:-1]))
        n_active = int((self.memb_count > 0).sum())
        dms, labels, weights = self._dm_flat
        sizes = np.sort(np.bincount(labels))[::-1][:10].tolist()
        # per-DM top-2 weights via (dm asc, weight desc) ordering
        o = np.lexsort((-weights, dms))
        wd = dms[o]
        ww = weights[o]
        first = np.flatnonzero(np.concatenate(([True], wd[1:] != wd[:-1])))
        nxt = np.minimum(first + 1, len(wd) - 1)
        has2 = (first + 1 < len(wd)) & (wd[nxt] == wd[first])
        second = np.zeros(self.n)
        second[wd[first]] = np.where(has2, ww[nxt], 0.0)
        return dict(gcl=gcl, gcc=gcc, min_cc=cc_arr.min(), gap=gcc - gcl, q=q,
                    adj=adj, n_labels=n_active, sizes=sizes,
                    maxs_mean=float(ww[first].mean()),
                    overlap_01=float(np.mean(second > 0.1)),
                    labels_per_dm=float(self.lab_cnt.mean()))
