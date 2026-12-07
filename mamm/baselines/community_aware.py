"""Six community-aware baselines under the unified protocol.

Stopping (all six): alpha/beta-weighted GCL >= 0.95 evaluated on supp(P) with
the original weights, the traditional SNGDM mean-GCL criterion upgraded to the
paper's weighted protocol.  A mechanism that cannot reach it runs to its own
fixed point (attained=False is reported).

Four mechanisms (OC-CRP, OC-DC, OC-BC, DCBF) come from the vendored library in
./external: they are stepped round by round (feedback -> evolve_after_feedback)
so that the stopping rule is the unified one, not the library's internal
unweighted mean on the completed dense matrix.  Their LFM seeds nodes
degree-descending (id tie-break) and the alternative_mean completion is
deterministic, so no randomness enters.
Two are implemented here directly (GK-means, SH-BC): same stopping on top of
their own dynamics; every node-order entry point uses degree-descending order
(id tie-break), and the Leiden RNG is pinned (best-of-10), so all six are fully
deterministic given the instance.
All deliver (R, S) scored on supp(P) with the original alpha/beta through
mamm.metrics.assess.
"""

from __future__ import annotations
import time

import numpy as np

EPS = 0.95
MAX_ROUNDS = 60
MOVE_TOL = 1e-5


def _weighted_gcl(inst, R_sparse):
    """alpha/beta-weighted GCL vs the global reference on supp(P).

    Same formula as metrics.assess (global-reference branch): CL_i uses the
    alpha cell weights, the group level uses the beta dm weights.
    """
    ip = inst.pref.indptr
    cell_dm, cell_ell = inst.cell_dm, inst.cell_ell
    d_cell = np.bincount(cell_ell, minlength=inst.l).astype(float)[cell_ell]
    sq = np.sqrt(d_cell)
    denom = np.repeat(np.add.reduceat(sq, ip[:-1]), np.diff(ip))
    alpha = sq / denom
    beta = np.sqrt(inst.m_row) / np.sqrt(inst.m_row).sum()
    cnt = np.bincount(cell_ell, minlength=inst.l)
    gbar = np.bincount(cell_ell, weights=R_sparse, minlength=inst.l) \
        / np.maximum(cnt, 1)
    cl = 1 - np.add.reduceat(alpha * np.abs(R_sparse - gbar[cell_ell]), ip[:-1])
    return float(beta @ cl)


def _score_and_package(inst, R_dense, triples, t_complete, t_process, name,
                       attained, rounds, gcl_at_stop):
    R_sparse = R_dense[inst.cell_dm, inst.cell_ell]
    from ..metrics import assess
    sc = assess(inst, R_sparse, triples)
    dms = np.array([t[0] for t in triples], dtype=np.int32)
    labs = np.array([t[1] for t in triples], dtype=np.int32)
    ws = np.array([t[2] for t in triples], dtype=np.float64)
    return dict(name=name, scores=sc, attained=attained, rounds=rounds,
                gcl_at_stop=round(gcl_at_stop, 4),
                R_cells=R_sparse.astype(np.float64),
                S_dms=dms, S_labs=labs, S_ws=ws,
                t_complete_s=round(t_complete, 2),
                t_process_s=round(t_process, 2),
                t_total_s=round(t_complete + t_process, 2),
                storage_MB=round(inst.n * inst.l * 8 / 1e6, 1),
                storage_note='dense %dx%d' % (inst.n, inst.l))


def _build_crp(inst):
    from .external.data import complete_preferences
    from .external.instance import CRPInstance
    n, l = inst.n, inst.l
    observed = np.zeros((n, l))
    observed[inst.cell_dm, inst.cell_ell] = inst.pref.data
    mask = np.zeros((n, l))
    mask[inst.cell_dm, inst.cell_ell] = 1.0
    completed = complete_preferences(observed, mask, policy="alternative_mean")
    del observed
    return CRPInstance(adjacency=inst.adj.astype(float),
                       preferences=completed, observation_mask=mask,
                       memberships=np.ones((n, 1)), epsilon_w=1e-6,
                       consensus_threshold=EPS, max_rounds=MAX_ROUNDS)


def _extract_triples(mech, n):
    from collections import defaultdict
    if hasattr(mech, "_community_label_csr") and mech._community_label_csr is not None:
        coo = mech._community_label_csr.tocoo()
        dm_labels = defaultdict(list)
        for r, c in zip(coo.row.tolist(), coo.col.tolist()):
            dm_labels[r].append(c)
        triples = []
        for i in range(n):
            labs = dm_labels.get(i, [])
            if not labs:
                triples.append((i, i, 1.0))
            else:
                w = 1.0 / len(labs)
                for k in labs:
                    triples.append((i, int(k), w))
        return triples
    return [(i, i, 1.0) for i in range(n)]


class LibraryAdapter:
    """Steps a vendored mechanism; stopping = the unified weighted GCL >= 0.95."""
    def __init__(self, mechanism_name):
        self.mech_name = mechanism_name
    def run(self, inst):
        from .external import create_baseline
        from .external.backend import NumpyBackend
        t0 = time.time()
        crp = _build_crp(inst)
        t_c = time.time() - t0
        t0 = time.time()
        mech = create_baseline(self.mech_name)
        mech.initialize(crp, NumpyBackend())
        try:
            prefs = crp.preferences.copy()
            gcl = _weighted_gcl(inst, prefs[inst.cell_dm, inst.cell_ell])
            attained, rounds = gcl >= EPS, 0
            if not attained:
                pending = mech.feedback(prefs, 0)
                for t in range(1, MAX_ROUNDS + 1):
                    updated = np.asarray(mech.evolve_after_feedback(prefs),
                                         dtype=float)
                    gcl = _weighted_gcl(
                        inst, updated[inst.cell_dm, inst.cell_ell])
                    rounds = t
                    if gcl >= EPS:
                        attained = True
                        prefs = updated
                        break
                    if np.abs(updated - prefs).max() < MOVE_TOL:
                        prefs = updated
                        break
                    prefs = updated
                    pending = mech.feedback(prefs, t)
            triples = _extract_triples(mech, inst.n)
            return _score_and_package(inst, prefs, triples, t_c,
                                      time.time() - t0, self.mech_name,
                                      attained, rounds, gcl)
        finally:
            mech.close()


def _complete_dense(inst):
    n, l = inst.n, inst.l
    R = np.zeros((n, l))
    R[inst.cell_dm, inst.cell_ell] = inst.pref.data
    mask = np.zeros((n, l), dtype=bool)
    mask[inst.cell_dm, inst.cell_ell] = True
    cs = np.bincount(inst.cell_ell, weights=inst.pref.data, minlength=l)
    cc = np.bincount(inst.cell_ell, minlength=l).astype(float)
    cm = np.where(cc > 0, cs / np.maximum(cc, 1), 0.5)
    R[~mask] = np.broadcast_to(cm, (n, l))[~mask]
    return R


def _deg_desc_order(inst):
    """Degree-descending node order, id tie-break -- same convention as our
    engine (order_mode='degree_desc'). All node-order entry points in the
    direct adapters use this."""
    deg = inst.d_out.astype(np.int64) + inst.d_in.astype(np.int64)
    return np.lexsort((np.arange(inst.n), -deg))


class TKDE19Adapter:
    """GK-means (Bu et al. 2019), faithful to the original's three coupled
    phases per discrete-time period: Phase 1 re-identifies opinion leaders
    from the CURRENT opinion matrix (reputation = neighbor degree x opinion
    proximity); Phase 2 re-runs the dynamic game to a locally stable
    community assignment (move to the feasible community whose centroid is
    nearest in opinion space); Phase 3 applies the Eq. (11) opinion update:
    trusted set N_i = {j: squared-Euclidean(o_j, o_i) <= b r^t} with the
    defaults b = d (= L, the opinion dimension), r = 0.5; weights
    w_ij proportional to the LHN index times a same-community boost;
    self-weight e^{-a} with a ~ U(0,1) drawn from an RNG pinned at the
    seed (the paper's rand(1); the paper has no other randomness).
    Periods iterate until the unified weighted-GCL floor (this paper's
    protocol) or opinion convergence (the original's Theorem-3 stop)."""
    name = 'TKDE19'
    def __init__(self, game_rounds=20, max_periods=60):
        self.game_rounds = game_rounds
        self.max_periods = max_periods

    def run(self, inst):
        import random
        n, l = inst.n, inst.l
        rng = random.Random(42)
        t0 = time.time(); R = _complete_dense(inst); t_c = time.time() - t0
        t0 = time.time()
        adj = inst.adj; out_ptr, out_idx = adj.indptr, adj.indices
        deg = np.diff(out_ptr).astype(float)

        # LHN edge index theta_ij = |common nbrs| / (k_i k_j), static
        import scipy.sparse as sp
        h = np.repeat(np.arange(n), np.diff(out_ptr))
        common = (adj @ adj.T).tocsr()                # |common nbrs| matrix
        theta_rows = np.asarray(common[h, out_idx]).ravel() / np.maximum(
            deg[h] * deg[out_idx], 1.0)

        sweep = _deg_desc_order(inst)
        prev_R = None
        attained, rounds = False, 0
        for t in range(self.max_periods + 1):
            # ---- unified stop between periods ----
            gcl = _weighted_gcl(inst, R[inst.cell_dm, inst.cell_ell])
            if t % 5 == 0:
                print(f'  gkmeans period {t}: gcl={gcl:.4f}', flush=True)
            rounds = t
            if gcl >= EPS:
                attained = True
                break
            if prev_R is not None and np.abs(R - prev_R).max() < MOVE_TOL:
                break
            prev_R = R.copy()

            opn = R / (np.abs(R).max() + 1e-12)
            # ---- Phase 1: reputation + leader coloring on CURRENT R ----
            # proximity per edge (chunked over edges to bound the temp),
            # then reputation as in the original
            prox_e = np.empty(adj.nnz)
            for c0 in range(0, adj.nnz, 20000):
                c1 = min(c0 + 20000, adj.nnz)
                prox_e[c0:c1] = np.mean(
                    np.abs(opn[h[c0:c1]] - opn[out_idx[c0:c1]]), axis=1)
            prox_i = np.bincount(h, weights=prox_e,
                                 minlength=n) / np.maximum(deg, 1)
            rep = np.bincount(h, weights=deg[out_idx],
                              minlength=n) / np.maximum(deg, 1)                 * np.exp(-prox_i * 5)
            order = np.lexsort((np.arange(n), -rep))
            visited = np.zeros(n, dtype=bool)
            membership = np.full(n, -1, dtype=int)
            leaders = 0
            for i in order:
                if visited[i]:
                    continue
                membership[i] = leaders; leaders += 1; visited[i] = True
                visited[out_idx[out_ptr[i]:out_ptr[i + 1]]] = True
            K = leaders

            # ---- Phase 2: game to a locally stable assignment ----
            for _g in range(self.game_rounds):
                cents = np.zeros((K, l))
                for c in range(K):
                    sel = membership == c
                    if sel.any():
                        cents[c] = R[sel].mean(axis=0)
                changed = False
                for i in sweep:
                    nbrs = out_idx[out_ptr[i]:out_ptr[i + 1]]
                    if len(nbrs) == 0:
                        if membership[i] < 0:
                            membership[i] = 0
                        continue
                    feasible = set(int(c) for c in membership[nbrs] if c >= 0)
                    if not feasible:
                        feasible = {int(membership[i])} if membership[i] >= 0 else {0}
                    d_c = [np.mean(np.abs(R[i] - cents[c])) for c in feasible]
                    best = list(feasible)[int(np.argmin(d_c))]
                    if membership[i] != best:
                        membership[i] = best; changed = True
                if not changed:
                    break

            # ---- Phase 3: Eq. (11) opinion update, one parallel step ----
            thr = l * (0.5 ** t)                      # b = d, r = 0.5
            R_new = R.copy()
            for i in range(n):
                e0, e1 = out_ptr[i], out_ptr[i + 1]
                if e1 == e0:
                    continue
                nb = out_idx[e0:e1]
                d2 = np.mean((R[nb] - R[i]) ** 2, axis=1)
                keep = d2 <= thr
                nb = nb[keep]; th = theta_rows[e0:e1][keep]
                if nb.size == 0 or th.sum() <= 0:
                    continue                          # e^{-a} = 1: keep o_i
                boost = np.where(membership[nb] == membership[i],
                                 np.e, 1.0)
                w = th * boost; w = w / w.sum()
                a = rng.random()
                self_w = np.exp(-a)
                R_new[i] = self_w * R[i] + (1 - self_w) * (w @ R[nb])
            R = R_new

        triples_now = [(int(i), int(membership[i]), 1.0)
                       for i in range(n)]
        t_p = time.time() - t0
        return _score_and_package(inst, R, triples_now, t_c, t_p, self.name,
                                  attained, rounds, gcl)


def _leiden_membership(inst, runs=10, base_seed=42):
    """Best-of-runs Leiden on the trust topology with the igraph RNG pinned
    before every call: exactly reproducible (the native Leiden is random
    across calls otherwise), best modularity retained, lowest-seed run
    breaking ties."""
    import random
    import igraph as ig
    h = np.repeat(np.arange(inst.n), np.diff(inst.adj.indptr))
    j = inst.adj.indices
    g = ig.Graph(n=inst.n, edges=list(zip(h.tolist(), j.tolist())),
                 directed=True)
    best_m, best_mod = None, -np.inf
    for r in range(runs):
        ig.set_random_number_generator(random.Random(base_seed + r))
        comm = g.community_leiden(objective_function='modularity')
        mod = comm.modularity
        if mod > best_mod + 1e-12:
            best_mod, best_m = mod, np.array(comm.membership)
    ig.set_random_number_generator(random.Random(base_seed))
    return best_m, best_mod


class Hua26Adapter:
    """Leiden communities (RNG-pinned best-of-10) + bilevel (spanner /
    non-spanner) opinion update; stops at weighted GCL >= 0.95 (fixed point
    as fallback). Spanner sweep runs in degree-descending order."""
    name = 'Hua26'
    def __init__(self, reward_rate=0.1, intra_rate=0.3):
        self.reward = reward_rate; self.intra = intra_rate
    def run(self, inst):
        n, l = inst.n, inst.l
        t0 = time.time(); R = _complete_dense(inst); t_c = time.time() - t0
        t0 = time.time()
        membership, _mod = _leiden_membership(inst)
        K = int(membership.max()) + 1
        spanner_mask = np.zeros(n, dtype=bool)
        for i in range(n):
            nbrs = inst.adj.indices[inst.adj.indptr[i]:inst.adj.indptr[i+1]]
            if len(nbrs) > 0 and len(set(membership[nbrs].tolist())) >= 2:
                spanner_mask[i] = True
        dd = _deg_desc_order(inst)
        spanners = dd[spanner_mask[dd]]
        gcl = _weighted_gcl(inst, R[inst.cell_dm, inst.cell_ell])
        attained, rounds = gcl >= EPS, 0
        prev_R = R.copy()
        for t in range(1, MAX_ROUNDS + 1):
            cents = np.zeros((K, l))
            for k in range(K):
                sel = membership == k
                if sel.any(): cents[k] = R[sel].mean(axis=0)
            non_span = ~spanner_mask
            R[non_span] = (1 - self.intra) * R[non_span] \
                + self.intra * cents[membership[non_span]]
            for s in spanners:
                nbrs = inst.adj.indices[inst.adj.indptr[s]:inst.adj.indptr[s+1]]
                nbr_comms = set(membership[nbrs].tolist())
                mediate = cents[membership[s]].copy(); cnt = 1
                for nc in nbr_comms:
                    if 0 <= nc < K and nc != membership[s]:
                        mediate += cents[nc]; cnt += 1
                mediate /= cnt
                R[s] = 0.5 * R[s] + 0.5 * mediate
            gcl = _weighted_gcl(inst, R[inst.cell_dm, inst.cell_ell])
            rounds = t
            if gcl >= EPS:
                attained = True
                break
            if np.abs(R - prev_R).max() < MOVE_TOL:
                break
            prev_R = R.copy()
        t_p = time.time() - t0
        triples = [(int(i), int(membership[i]), 1.0) for i in range(n)]
        return _score_and_package(inst, R, triples, t_c, t_p, self.name,
                                  attained, rounds, gcl)


_CLASSES = {'OCRF': lambda: LibraryAdapter('OCRF'),
            'DCRTF': lambda: LibraryAdapter('DCRTF'),
            'OBCF': lambda: LibraryAdapter('OBCF'),
            'OCCF': lambda: LibraryAdapter('OCCF'),
            'TKDE19': TKDE19Adapter, 'Hua26': Hua26Adapter}
# paper name -> internal code of the reimplementation
PAPER_NAMES = {'OC-CRP': 'OCRF', 'OC-DC': 'DCRTF', 'OC-BC': 'OBCF',
               'DCBF': 'OCCF', 'GK-means': 'TKDE19', 'SH-BC': 'Hua26'}
CODES = {v: k for k, v in PAPER_NAMES.items()}
ALL_BASELINES = list(PAPER_NAMES)

def create_adapter(name):
    """Adapter for a baseline, by paper name ('OC-CRP') or internal code ('OCRF')."""
    code = PAPER_NAMES.get(name, name)
    if code not in _CLASSES:
        raise ValueError('unknown baseline %r' % name)
    return _CLASSES[code]()
