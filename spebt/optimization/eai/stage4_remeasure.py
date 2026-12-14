#!/usr/bin/env python3
"""Re-measure one design on many noise seeds: CNR at 150 ML-EM iterations, the matrix read once.

Each seed calls compute_cnr.compute_cnr_for_work_dir, the in-loop pipeline's own function (seeded Poisson
data, ML-EM, CNR), so seed s gives the same image as run_iter_count_pair.py --seed s at iteration 150
(stage 2's re-measurements). compute_cnr.CachedH5 keeps the 16 PPDF files in memory across seeds. One row
per seed is appended to --out_csv as it finishes, and seeds already there are skipped, so a rerun resumes.
Seeds from 40 on are held out: only for the design named in --headline, or a --reference design.

  python stage4_remeasure.py --name NAME --work_dir DIR --seeds 0 39 --out_csv RUN/sel/NAME.csv \
      --phantom_path PHANTOM [--headline RUN/headline.txt | --reference]
"""
import argparse
import os
import shutil
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import compute_cnr  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
ap.add_argument("--name", required=True)
ap.add_argument("--work_dir", required=True)
ap.add_argument("--seeds", type=int, nargs=2, required=True, metavar=("FIRST", "LAST"))
ap.add_argument("--out_csv", required=True)
ap.add_argument("--phantom_path", required=True)
ap.add_argument("--T_sec", type=float, default=10.0)
ap.add_argument("--iterations", type=int, default=150)
ap.add_argument("--headline")
ap.add_argument("--reference", action="store_true", help="a reference design: held-out seeds allowed")
a = ap.parse_args()

if a.seeds[1] >= 40 and not a.reference:
    head = open(a.headline).readline().strip() if a.headline and os.path.exists(a.headline) else None
    if head != a.name:
        sys.exit(f"ERROR: seeds from 40 on are held out; {a.name} is not the headline ({head})")
done = set(pd.read_csv(a.out_csv).seed) if os.path.exists(a.out_csv) else set()
compute_cnr.rrc.h5py = compute_cnr.CachedH5()
for s in range(a.seeds[0], a.seeds[1] + 1):
    if s in done:
        continue
    sub = f"rm_T{a.T_sec:g}_seed{s}"
    pooled, sector_mean, sectors = compute_cnr.compute_cnr_for_work_dir(
        a.work_dir, a.phantom_path, iterations=a.iterations, T_sec=a.T_sec, out_subdir=sub, seed=s)
    if sector_mean != sector_mean:
        sys.exit(f"ERROR: no CNR for {a.name} seed {s}")
    row = pd.DataFrame([dict(name=a.name, seed=s, T_sec=a.T_sec, iterations=a.iterations,
                             cnr_sector_mean=sector_mean, cnr_pooled=pooled)])
    row.to_csv(a.out_csv, mode="a", header=not os.path.exists(a.out_csv), index=False)
    shutil.rmtree(os.path.join(a.work_dir, sub), ignore_errors=True)
    print(f"{a.name} seed {s}: CNR {sector_mean:.6f}", flush=True)
