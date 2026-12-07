# -*- coding: utf-8 -*-
"""Run the community-aware baselines on one or more datasets.

Every baseline delivers a pair (R, S) under the unified protocol: it receives
the alternative-mean completed N x L preference matrix, stops when the
alpha/beta-weighted group consensus level reaches 0.95 or at its own fixed
point, and its delivered pair is scored through the same assessment as MAMM.
The result of each run holds the scores, the stopping state and the wall time.

The completed input grows with N x L.  A dataset whose completed matrix exceeds
--max-dense-gb (default 400 GB) is skipped with a message: on Yelp the matrix
alone is 1.07 TB, so no baseline runs there.  Cost guide: FilmTrust seconds;
LastFM about 3 minutes in total (DCBF peaks near 17 GB of memory); Ciao from
45 seconds (SH-BC) to 5 hours (GK-means), with peaks above 180 GB for OC-DC
and DCBF.

Usage:
  python scripts/run_baselines.py FilmTrust
  python scripts/run_baselines.py LastFM --methods GK-means,SH-BC
  python scripts/run_baselines.py Ciao --save baselines_ciao.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mamm import build_instance, load_dataset  # noqa: E402
from mamm.baselines.community_aware import ALL_BASELINES, create_adapter  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('datasets', nargs='?', default='FilmTrust,LastFM,Ciao')
    ap.add_argument('--methods', default=','.join(ALL_BASELINES))
    ap.add_argument('--max-dense-gb', type=float, default=400.0,
                    help='skip a dataset whose completed input exceeds this size')
    ap.add_argument('--save', help='write all results to this JSON file')
    args = ap.parse_args()
    methods = [m.strip() for m in args.methods.split(',') if m.strip()]
    bad = [m for m in methods if m not in ALL_BASELINES]
    if bad:
        sys.exit(f'unknown baseline(s) {bad}; choose from {ALL_BASELINES}')

    records = []
    for ds in [d.strip() for d in args.datasets.split(',') if d.strip()]:
        inst = load_dataset(ds)
        dense_gb = inst.n * inst.l * 8 / 1e9
        dense = f'{dense_gb * 1000:.3g} MB' if dense_gb < 1 else f'{dense_gb:.3g} GB'
        if dense_gb > args.max_dense_gb:
            print(f'{ds}: skipped, the completed {inst.n} x {inst.l} preference matrix alone '
                  f'is {dense_gb / 1000:.2f} TB')
            continue
        print(f'{ds}: N={inst.n:,} L={inst.l:,}   completed input {dense}')
        for m in methods:
            t0 = time.perf_counter()
            r = create_adapter(m).run(inst)
            wall = time.perf_counter() - t0
            sc = r['scores']
            rec = dict(dataset=ds, method=m, attained=bool(r['attained']), rounds=int(r['rounds']),
                       gcl_at_stop=round(float(r['gcl_at_stop']), 4), wall_s=round(wall, 1),
                       scores={k: (round(float(v), 4) if isinstance(v, (int, float))
                                   and not isinstance(v, bool) else v)
                               for k, v in sc.items() if not isinstance(v, (list, dict))})
            records.append(rec)
            print(f"  {m:<10} attained={str(rec['attained']):<5} rounds={rec['rounds']:<3} "
                  f"GCL={sc['gcl']:.4f} min CL_hat={(sc['min_cl_com'] or 0):.4f} "
                  f"Adj={sc['adj']:.4f} Q_dir={sc['q']:.4f} K={sc['n_labels']} "
                  f"overlap={sc['labels_per_dm']:.2f}   {wall:.1f}s")

    if args.save:
        Path(args.save).write_text(json.dumps(records, indent=1))
        print(f'saved {args.save}')


if __name__ == '__main__':
    main()
