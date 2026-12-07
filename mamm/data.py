# -*- coding: utf-8 -*-
"""Sparse instance loading and the static trust-expression patterns.

Data layout, one directory per dataset under the data root::

    <root>/<Dataset>/edges.csv             source,target          one directed trust arc per row
    <root>/<Dataset>/preferences_full.csv  node,alternative,value  one expressed rating per row (raw scale)

A table may also be stored gzip-compressed (``edges.csv.gz``), which is how
the large Yelp tables are shipped. Both files are produced by
``data_prep/prepare.py`` from the public sources.
The data root is ``$MAMM_DATA_ROOT`` when set, else ``<repository>/data``.

Conventions (Sections III and IV of the paper):

* ``A[h, m] = 1`` means DM ``h`` trusts DM ``m``; a row of the adjacency is
  the source set of a DM, a column its recipient set.
* The co-expression index lists every triple ``(h, m, l)`` with
  ``A[h, m] = 1`` and both ``(h, l)`` and ``(m, l)`` expressed.  It is kept
  in one flat array with three groupings: by row DM ``h`` (reference
  maintenance), by target DM ``m`` (the follower side of a membership
  update), and by cell ``(h, l)`` (the evolution sweep).
* Every expressed preference is normalized to ``[0, 1]`` by its dataset's
  rating-scale mapping: affine on the three rating benchmarks, log-compressed
  on LastFM's implicit play counts.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy import sparse

DATASETS = ("FilmTrust", "LastFM", "Ciao", "Yelp")
DATASET_ROOT = Path(os.environ.get("MAMM_DATA_ROOT") or Path(__file__).resolve().parents[1] / "data")


def _log1p_minmax(v):
    # LastFM play counts are heavy-tailed (median 260, max 352,698): a linear
    # min-max leaves 99% of the mass below 0.02; log1p first restores spread.
    t = np.log1p(v)
    return (t - t.min()) / (t.max() - t.min())


# Rating-scale mappings registered per dataset.  The affine grids coincide
# with a min-max over the observed values because the extremes hit the scale
# bounds.
_NORMALIZATIONS = {
    "Yelp": lambda v: (v - 1.0) / 4.0,          # stars 1..5
    "FilmTrust": lambda v: (v - 0.5) / 3.5,     # ratings 0.5..4
    "Ciao": lambda v: (v - 1.0) / 4.0,          # ratings 1..5
    "LastFM": _log1p_minmax,                    # play counts
}


@dataclass
class SparseInstance:
    n: int                       # DMs
    l: int                       # alternatives
    m_edges: int                 # |E|
    pref: sparse.csr_matrix      # normalized expressed values, N x L
    adj: sparse.csr_matrix       # trust adjacency A (h trusts m)
    adj_t: sparse.csr_matrix     # A^T (followers)
    d_out: np.ndarray
    d_in: np.ndarray
    m_row: np.ndarray            # expressed-cell counts per DM
    # flat cell arrays (length nnz = |supp(P)|, CSR order)
    cell_dm: np.ndarray          # row DM of each cell
    cell_ell: np.ndarray         # alternative of each cell
    cell_beta: np.ndarray        # 1/m_i
    # co-expression index (length |J|): triples (row DM h, source DM m, cell of (h,l))
    arc_row: np.ndarray
    arc_src: np.ndarray
    arc_cell: np.ndarray
    by_row_ptr: np.ndarray       # per row DM h: slice of arcs with arc_row == h
    by_row_idx: np.ndarray
    by_tgt_ptr: np.ndarray       # per source DM m: slice of arcs with arc_src == m
    by_tgt_idx: np.ndarray
    cells_ptr: np.ndarray        # per cell: slice of the cell-grouped arc order
    arc_by_cell: np.ndarray      # arc indices grouped by cell
    obs_ptr: np.ndarray          # per alternative: slice of observer cell ids
    obs_idx: np.ndarray
    extras: dict = field(default_factory=dict)


def table_path(dataset_dir: Path | str, stem: str) -> Path:
    """Path of a dataset table: ``<stem>.csv``, or its gzip-compressed form
    ``<stem>.csv.gz`` when only that is present (both are read by pandas and
    numpy without extra code)."""
    plain = Path(dataset_dir) / f"{stem}.csv"
    if plain.exists():
        return plain
    packed = Path(dataset_dir) / f"{stem}.csv.gz"
    if packed.exists():
        return packed
    raise FileNotFoundError(f"{plain} (nor {packed.name}); build it with data_prep/prepare.py")


def load_dataset(name: str, root: Path | str | None = None) -> SparseInstance:
    """Load one dataset (``FilmTrust``, ``LastFM``, ``Ciao`` or ``Yelp``).

    ``root`` overrides the data root (default ``$MAMM_DATA_ROOT`` or
    ``<repository>/data``).  Ratings are normalized to ``[0, 1]`` and the
    static trust-expression patterns are built by :func:`build_instance`.
    """
    base = Path(root or DATASET_ROOT) / name
    edges_f, prefs_f = table_path(base, "edges"), table_path(base, "preferences_full")
    try:  # pandas reads tens of millions of rows in seconds; loadtxt takes minutes
        import pandas as pd
        edges = pd.read_csv(edges_f, dtype=np.int64).to_numpy()
        prefs = pd.read_csv(prefs_f).to_numpy(dtype=float)
    except ImportError:
        edges = np.loadtxt(edges_f, delimiter=",", skiprows=1, dtype=np.int64)
        prefs = np.loadtxt(prefs_f, delimiter=",", skiprows=1, dtype=float)
    if edges.ndim != 2 or edges.shape[1] != 2 or prefs.ndim != 2 or prefs.shape[1] != 3:
        raise ValueError(f"{base}: expected edges.csv with 2 columns and "
                         "preferences_full.csv with 3 columns (run data_prep/prepare.py)")
    n = int(max(edges[:, :2].max(initial=0), prefs[:, 0].max(initial=0))) + 1
    l = int(prefs[:, 1].max()) + 1

    adj = sparse.csr_matrix(
        (np.ones(len(edges), dtype=np.int8), (edges[:, 0], edges[:, 1])), shape=(n, n)
    )
    formula = _NORMALIZATIONS.get(name)
    values = prefs[:, 2].copy()
    if formula is not None:
        values = formula(values)
    else:  # generic min-max for a dataset without a registered mapping
        lo, hi = values.min(), values.max()
        values = (values - lo) / (hi - lo) if hi > lo else np.full_like(values, 0.5)
    values = np.clip(values, 0.0, 1.0)
    pref = sparse.csr_matrix(
        (values, (prefs[:, 0].astype(np.int64), prefs[:, 1].astype(np.int64))), shape=(n, l)
    )
    return build_instance(adj, pref)


def build_instance(adj: sparse.csr_matrix, pref: sparse.csr_matrix) -> SparseInstance:
    """Build the static trust-expression patterns from a trust adjacency and an
    expressed-value CSR matrix (one stored entry per expressed pair)."""
    adj = adj.tocsr()
    pref = pref.tocsr()
    pref.sort_indices()
    n, l = pref.shape
    d_out = np.asarray(adj.sum(axis=1)).ravel().astype(np.int64)
    d_in = np.asarray(adj.sum(axis=0)).ravel().astype(np.int64)
    m_row = np.diff(pref.indptr).astype(np.int64)
    nnz = pref.nnz
    cell_dm = np.repeat(np.arange(n, dtype=np.int64), m_row)
    cell_ell = pref.indices.astype(np.int64)
    cell_beta = 1.0 / m_row[cell_dm]

    # per alternative: the cells of the DMs that expressed it (observers)
    obs_idx = np.argsort(cell_ell, kind="stable")
    obs_ptr = np.concatenate([[0], np.cumsum(np.bincount(cell_ell, minlength=l))])

    arc_row, arc_src, arc_cell = _coexpression_triples(adj, obs_ptr, obs_idx, cell_dm)

    # groupings: by row DM, by target DM, and by cell
    by_row_idx = np.argsort(arc_row, kind="stable")
    by_row_ptr = np.concatenate([[0], np.cumsum(np.bincount(arc_row, minlength=n))])
    by_tgt_idx = np.argsort(arc_src, kind="stable")
    by_tgt_ptr = np.concatenate([[0], np.cumsum(np.bincount(arc_src, minlength=n))])
    arc_by_cell = np.argsort(arc_cell, kind="stable")
    cells_ptr = np.searchsorted(arc_cell[arc_by_cell], np.arange(nnz + 1))

    return SparseInstance(
        n=n, l=l, m_edges=int(d_out.sum()),
        pref=pref, adj=adj, adj_t=adj.T.tocsr(),
        d_out=d_out, d_in=d_in, m_row=m_row,
        cell_dm=cell_dm, cell_ell=cell_ell, cell_beta=cell_beta,
        arc_row=arc_row, arc_src=arc_src, arc_cell=arc_cell,
        by_row_ptr=by_row_ptr, by_row_idx=by_row_idx,
        by_tgt_ptr=by_tgt_ptr, by_tgt_idx=by_tgt_idx,
        cells_ptr=cells_ptr, arc_by_cell=arc_by_cell,
        obs_ptr=obs_ptr, obs_idx=obs_idx,
        extras={},
    )


def _coexpression_triples(adj, obs_ptr, obs_idx, cell_dm):
    """Triples (h, m, l) with A[h, m] = 1 and both (h, l), (m, l) expressed,
    built one alternative at a time: join the observer list of l with the
    observers' trust rows (binary search against the ascending observer ids),
    then sort everything into the canonical (row, cell, source) order the
    engine's segments assume.  Total work is sum_l sum_{h in D_l} d_h, i.e.
    proportional to |J|."""
    out_h, out_m, out_c = [], [], []
    src_dtype = adj.indices.dtype
    for ell in range(len(obs_ptr) - 1):
        cells = obs_idx[obs_ptr[ell]:obs_ptr[ell + 1]]
        if cells.size == 0:
            continue
        obs = cell_dm[cells]          # ascending: cells are stored row-major
        sub = adj[obs]                # trust rows of the observers
        if sub.indptr[-1] == 0:
            continue
        pos = np.searchsorted(obs, sub.indices)
        np.clip(pos, 0, obs.size - 1, out=pos)
        hit = obs[pos] == sub.indices
        if not hit.any():
            continue
        row_local = np.repeat(np.arange(obs.size), np.diff(sub.indptr))[hit]
        out_h.append(obs[row_local])
        out_m.append(obs[pos[hit]].astype(src_dtype, copy=False))
        out_c.append(cells[row_local])
    if not out_h:
        z64 = np.zeros(0, np.int64)
        return z64, np.zeros(0, src_dtype), z64
    arc_row = np.concatenate(out_h)
    arc_src = np.concatenate(out_m)
    arc_cell = np.concatenate(out_c)
    order = np.lexsort((arc_src, arc_cell, arc_row))
    return arc_row[order], arc_src[order], arc_cell[order]


def dataset_stats(inst: SparseInstance) -> dict:
    """The dataset statistics of the paper's data table."""
    return dict(N=inst.n, L=inst.l, P=int(inst.pref.nnz), E=int(inst.m_edges),
                J=int(len(inst.arc_row)), density=float(inst.pref.nnz / (inst.n * inst.l)))
