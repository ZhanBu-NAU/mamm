# mamm

**Minimum-Adjustment and Maximum-Modularity (MAMM) consensus reaching over sparse preferences.**

Reference implementation of the method in the manuscript
*Minimum-Adjustment and Maximum-Modularity Consensus Reaching on Social Rating Platforms*,
together with the four benchmark datasets, the script that rebuilds them from
their public sources, and the community-aware baselines used for comparison.

## What MAMM is

Consensus reaching in social network group decision making (SNGDM) presumes
complete preferences, a social structure settled independently of the
preferences, and decision makers (DMs) who revise on request. A rating platform
offers none of the three: ratings are sparse, the trust network is
self-organized, and users do not cooperate in consensus reaching. MAMM casts
consensus reaching as one
optimization problem in which the soft community memberships are decision
variables on an equal footing with the preferences:

```
minimize   Adj(R, P) - Q_dir(E, S)          preference adjustment minus directed soft modularity
subject to supp(R) = supp(P),               the delivered profile lives on the expressed ratings only
           S simplex,                       one membership vector per DM
           CL_hat_i(R, S) >= eps  for all i  an individual consensus floor against each DM's community references
```

It is solved by the **MAMM-enabled consensus-reaching process (CRP)**. Starting
from the singleton state in which every DM is its own community, each round

1. **freezes** the community references of the round-start state,
2. **updates the memberships**: the DMs are visited periphery first (ascending
   trust-neighborhood size) and each performs a four-stage local update
   (candidate discovery, Q-prune, adjustment softmax, acceptance test) that
   never increases the round objective,
3. **evolves the preferences** toward the references under co-membership
   calibrated influence,

until every DM reaches the floor. Communities therefore emerge as consensus is
reached, and nothing is completed: every phase reads only the expressed
ratings, the trust arcs and their co-expression entries.

| Manuscript | Code |
|---|---|
| Data model, consensus levels, modularity, Problem 1 (Eqs. 1-7) | `mamm/data.py`, `mamm/metrics.py` |
| Preference evolution (Eq. 8) | `mamm/engine_base.py`: `FastSparseEngine.freeze`, `phase3` |
| Four-stage membership update (Eqs. 9-15) | `mamm/engine_base.py`: `phase2` and the compiled sweep kernel |
| The CRP of Definition 1, Algorithm 1 | `mamm/engine.py`: `Engine.run` |
| Co-expression index and flat stores (Section V) | `mamm/data.py: build_instance`, the engine's flat arrays |
| Unified assessment, CPD and PDR | `mamm/metrics.py: assess` |
| Community-aware baselines | `mamm/baselines/community_aware.py` (+ the vendored library in `mamm/baselines/external/`) |

## Installation

Python 3.10 or later. The sweep kernel is compiled with
[Numba](https://numba.pydata.io/), which is required.

```bash
git clone <this repository> && cd mamm
python -m venv .venv && source .venv/bin/activate    # or: conda create -n mamm python=3.10
pip install -e ".[dev]"
```

Tested with Python 3.10, numpy 2.2, scipy 1.15, numba 0.62, igraph 1.0,
networkx 3.4, pandas 2.3.

## Datasets

Four public preference-and-trust benchmarks, each reduced to the largest
strongly connected component of its trust graph. All four are included under
`data/`; the Yelp tables are gzip-compressed (about 55 MB and 19 MB) and are
read directly in that form. To rebuild any of them from its public source:

```bash
python data_prep/prepare.py Yelp --src <yelp_dataset> --out data
```

The loader looks for the datasets under `data/`; set `MAMM_DATA_ROOT` to use
another location.

| Dataset | N | L | ratings | trust arcs | co-expression entries | density |
|---|---|---|---|---|---|---|
| FilmTrust | 244 | 1,511 | 7,514 | 1,038 | 9,137 | 2.0% |
| LastFM | 1,843 | 17,238 | 90,434 | 25,336 | 221,938 | 0.28% |
| Ciao | 6,535 | 102,730 | 269,681 | 109,766 | 224,428 | 0.040% |
| Yelp | 892,152 | 149,680 | 4,394,156 | 14,596,984 | 5,513,756 | 0.0033% |

## Quick start

```python
from mamm import load_dataset, Engine, assess

inst = load_dataset("FilmTrust")                     # sparse instance + co-expression index
eng = Engine(inst, lam=0.4, theta=0.6, eps=0.95)     # the reporting configuration
t_stop, wall = eng.run(rounds=100)                   # rounds to floor, wall seconds
scores = assess(inst, eng.R, list(zip(*eng._dm_flat)))   # GCL, min CL_hat, Adj, Q_dir, K, CPD, PDR, ...
print(t_stop, scores["min_cl_com"], scores["adj"], scores["q"])
```

The same from the command line:

```bash
python scripts/run_mamm.py FilmTrust
python scripts/run_mamm.py --stats          # the dataset table above
```

On FilmTrust the reporting configuration reaches the floor in 7 rounds and
delivers 49 communities; `pytest` checks this.

`Engine` takes the receptiveness `lam`, the pruning threshold `theta`, the
floor `eps` and the visit order (`degree_asc`, the default periphery-first
schedule; `degree_desc`; `natural`). `eng.set_ablation(skip_qprune=...,
linear_weights=..., always_accept=...)` and `cand_mode="union"` switch off one
stage of the membership update each.

### Seeded memberships

The CRP normally starts from the singleton state. A community structure
detected beforehand can be used instead, either held fixed (only the
preferences evolve) or as the starting point of the CRP:

```python
from mamm.baselines.detectors import leiden

triples, info = leiden(inst)                                 # (dm, label, weight) triples, K = info["n_labels"]
eng = Engine(inst, init_labels=triples, freeze_membership=True)   # or freeze_membership=False
```

`mamm.baselines.detectors` provides Leiden (hard), LFM (overlapping) and CPM
(crisp overlap) on the trust topology.

## Baselines

OC-CRP, OC-DC, OC-BC, DCBF, GK-means and SH-BC are reimplemented from their
source papers and run under one protocol: each receives the alternative-mean
completed preference matrix, stops when the weighted group consensus level
reaches 0.95 or at its own fixed point, and its delivered pair is scored
through the same assessment as MAMM.

```python
from mamm import load_dataset
from mamm.baselines.community_aware import create_adapter

inst = load_dataset("Ciao")
result = create_adapter("OC-CRP").run(inst)
print(result["attained"], result["scores"])
```

```bash
python scripts/run_baselines.py FilmTrust,LastFM
python scripts/run_baselines.py LastFM --methods GK-means,SH-BC
```

Four of the six step mechanisms of a vendored reimplementation library
(`mamm/baselines/external/`, a frozen snapshot whose internal names are
kept). The entry point is `mamm.baselines.community_aware.create_adapter`, by
manuscript name, and it exposes exactly the six baselines of the comparison.

Cost: FilmTrust takes seconds. LastFM takes about three minutes, with DCBF
peaking near 17 GB of memory. Ciao takes from 45 seconds (SH-BC) to five hours
(GK-means), with OC-DC and DCBF peaking above 180 GB. No baseline runs on
Yelp, where the completed input alone is 1.07 TB.

## Repository layout

```
mamm/
├── mamm/                     the library
│   ├── data.py               dataset loading, normalization, co-expression index
│   ├── engine_base.py        the engine: flat stores and the compiled four-stage sweep kernel
│   ├── engine.py             Engine: the CRP, seeded memberships, ablation switches
│   ├── metrics.py            unified assessment (GCL, CL_hat, Adj, Q_dir, CPD, PDR)
│   └── baselines/
│       ├── community_aware.py   six community-aware baselines under the unified protocol
│       ├── detectors.py          Leiden, LFM, CPM on the trust topology
│       └── external/             vendored mechanism library behind four baselines
├── data/                     the four datasets (the Yelp tables gzip-compressed)
├── data_prep/prepare.py      raw sources -> edges.csv and preferences_full.csv
├── scripts/
│   ├── run_mamm.py           one dataset, the reporting configuration
│   └── run_baselines.py      the six baselines on one or more datasets
└── tests/                    smoke tests and a regression test on FilmTrust
```

Run the tests with `pytest`.

## Citation

If you use this code, please cite the manuscript:

```bibtex
@article{mamm2026,
  title   = {Minimum-Adjustment and Maximum-Modularity Consensus Reaching on Social Rating Platforms},
  author  = {TODO: author list},
  journal = {TODO: venue},
  year    = {2026}
}
```

## License

MIT, see [LICENSE](LICENSE). The datasets under `data/` remain subject to the
terms of their sources.
