#!/usr/bin/env python3
"""Stage 3 analysis, as fixed in make_stage3.py before any result.

Reads remeasure.sh's output folder (RUN stage3: <search>__<design>/remeasure_N150_T10_seed<s>/
dense_cnr.csv). A layout's score is its mean CNR at 150 iterations over its noise seeds; a
design's score is the mean over its layouts with a 95% t interval; differences are Welch.

  python analyze_stage3.py STAGE3_DIR [--out report.txt]
"""
import argparse
import glob
import os
import re

import numpy as np
import pandas as pd
from scipy import stats

UNIFORM = {"S": 4.9526, "H": 4.9477, "M": 4.6808, "B": 3.5728}   # selection means, seeds 0-39, 150 it.
PAIRS = [("S", "B"), ("H", "B"), ("M", "B"), ("S", "M"), ("H", "M"), ("S", "H")]


def layouts(root):
    rows = []
    for f in glob.glob(os.path.join(root, "stage3*__*_layout_*", "remeasure_N*_T10_seed*", "dense_cnr.csv")):
        m = re.search(r"stage3(\w)__\w_layout_(\d+)/remeasure_N\d+_T10_seed(\d+)/", f)
        rows.append(dict(design=m[1], layout=int(m[2]), seed=int(m[3]),
                         cnr=pd.read_csv(f).set_index("iteration").cnr_sector_mean[150]))
    d = pd.DataFrame(rows)
    return d.groupby(["design", "layout"]).agg(cnr=("cnr", "mean"), seeds=("seed", "size")).reset_index()


def ci(x):
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return x.mean(), x.mean() - h, x.mean() + h


def welch(a, b):
    r = stats.ttest_ind(a, b, equal_var=False)
    lo, hi = r.confidence_interval(0.95)
    return a.mean() - b.mean(), lo, hi, r.pvalue


def report(lay):
    out = [f"{len(lay)} layouts, {int(lay.seeds.sum())} runs; seeds per layout {sorted(lay.seeds.unique())}", "",
           "Random placement (mean over layouts, 95% interval), change from uniform:"]
    by = {k: g.cnr.values for k, g in lay.groupby("design")}
    for k in "SHMB":
        if k in by:
            m, lo, hi = ci(by[k])
            out.append(f"  {k}: {m:.4f} ({lo:.4f} to {hi:.4f}), layout SD {by[k].std(ddof=1):.4f}, "
                       f"n={len(by[k])}; uniform {UNIFORM[k]:.4f}, change {m - UNIFORM[k]:+.4f}")
    out += ["", "Differences under random placement (Welch, 95% interval):"]
    for a, b in PAIRS:
        if a in by and b in by:
            d, lo, hi, p = welch(by[a], by[b])
            verdict = "higher" if lo > 0 else "lower" if hi < 0 else "no difference claimed"
            out.append(f"  {a}-{b}: {d:+.4f} ({lo:+.4f} to {hi:+.4f}), {100 * d / by[b].mean():+.1f}%, "
                       f"p = {p:.2g}: {verdict}")
    return "\n".join(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("stage3_dir")
    ap.add_argument("--out")
    a = ap.parse_args()
    lay = layouts(a.stage3_dir)
    text = report(lay)
    print(text)
    if a.out:
        open(a.out, "w").write(text + "\n")
        lay.to_csv(os.path.splitext(a.out)[0] + "_layouts.csv", index=False)
