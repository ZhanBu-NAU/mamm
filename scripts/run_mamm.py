# -*- coding: utf-8 -*-
"""Run the MAMM-enabled consensus-reaching process on one dataset and report
the delivered assessment.

Usage:
  python scripts/run_mamm.py FilmTrust                 # reporting configuration (lam=0.4, theta=0.6)
  python scripts/run_mamm.py Ciao --lam 0.4 --theta 0.6 --rounds 100 --save run.json
  python scripts/run_mamm.py --stats                   # dataset overview and exit

The first run on an installation pays the one-time compilation of the sweep
kernel (a few seconds); the reported run time includes it in that first run.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mamm import DATASETS, DATASET_ROOT, Engine, assess, load_dataset  # noqa: E402
from mamm.data import dataset_stats  # noqa: E402


def fmt(x, nd=4):
    return '-' if x is None else f'{x:.{nd}f}'


def percent(x):
    """A percentage with two significant digits (2.0%, 0.28%, 0.040%)."""
    p = 100 * x
    digits = max(1, 1 - min(0, math.floor(math.log10(p))))
    return f'{p:.{digits}f}%'


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('dataset', nargs='?', choices=DATASETS)
    ap.add_argument('--lam', type=float, default=0.4, help='receptiveness lambda')
    ap.add_argument('--theta', type=float, default=0.6, help='Q-prune threshold theta')
    ap.add_argument('--eps', type=float, default=0.95, help='consensus floor epsilon')
    ap.add_argument('--rounds', type=int, default=100, help='round cap')
    ap.add_argument('--order', default='degree_asc',
                    choices=['degree_asc', 'degree_desc', 'natural'],
                    help='visit order of the membership update')
    ap.add_argument('--save', help='write the result record to this JSON file')
    ap.add_argument('--stats', action='store_true',
                    help='print the dataset overview and exit')
    args = ap.parse_args()

    if args.stats:
        print(f'{"dataset":<10}{"N":>10}{"L":>10}{"ratings":>12}{"trust arcs":>12}'
              f'{"co-expression":>14}{"density":>10}')
        for ds in DATASETS:
            try:
                inst = load_dataset(ds)
            except FileNotFoundError:
                print(f'{ds:<10}   not found under {DATASET_ROOT / ds} (see data_prep/)')
                continue
            s = dataset_stats(inst)
            print(f'{ds:<10}{s["N"]:>10,}{s["L"]:>10,}{s["P"]:>12,}{s["E"]:>12,}'
                  f'{s["J"]:>14,}{percent(s["density"]):>10}')
        return
    if args.dataset is None:
        ap.error('give a dataset, or --stats for the dataset overview')

    t0 = time.perf_counter()
    inst = load_dataset(args.dataset)
    load_s = time.perf_counter() - t0
    s = dataset_stats(inst)
    print(f'{args.dataset}: N={s["N"]:,} L={s["L"]:,} ratings={s["P"]:,} trust arcs={s["E"]:,} '
          f'co-expression entries={s["J"]:,}   (load {load_s:.2f}s)')
    print(f'lam={args.lam} theta={args.theta} eps={args.eps} order={args.order} cap={args.rounds}')

    eng = Engine(inst, lam=args.lam, theta=args.theta, eps=args.eps, order_mode=args.order)
    t0 = time.perf_counter()
    t_stop, _ = eng.run(rounds=args.rounds)
    run_s = time.perf_counter() - t0

    sc = assess(inst, eng.R, list(zip(*eng._dm_flat)))
    attained = sc['min_cl_com'] >= args.eps
    print(f'rounds to floor t* = {t_stop}'
          + ('' if attained else '   (floor NOT attained within the cap)'))
    print(f'run {run_s:.2f}s')
    print(f'  GCL {fmt(sc["gcl"])}   min CL_hat {fmt(sc["min_cl_com"])}   Adj {fmt(sc["adj"])}   '
          f'Q_dir {fmt(sc["q"])}   K {sc["n_labels"]}   overlap {fmt(sc["labels_per_dm"], 2)}   '
          f'CPD {fmt(sc["cpd"])}   PDR {fmt(sc["pdr"], 3)}')

    if args.save:
        record = dict(dataset=args.dataset,
                      config=dict(lam=args.lam, theta=args.theta, eps=args.eps,
                                  order=args.order, rounds=args.rounds),
                      stats=s, t_stop=int(t_stop), attained=bool(attained), run_s=round(run_s, 3),
                      scores={k: (round(float(v), 6) if isinstance(v, float) else v)
                              for k, v in sc.items() if not isinstance(v, (list, dict))})
        Path(args.save).write_text(json.dumps(record, indent=1))
        print(f'saved {args.save}')


if __name__ == '__main__':
    main()
