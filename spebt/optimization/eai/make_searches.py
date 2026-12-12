#!/usr/bin/env python3
"""Create the search directories for an Empire AI campaign (run_node_searches.sh).

Warm starts (paired with CCR): the 21 starting designs of each distinct CCR
head-to-head set, already evaluated on CCR, copied with all their metrics into
the search's results_summary_mobo.csv. The three distinct sets are those of arms
r0 (= the 5-objective r0), r1 (= r4) and r2 (= r5).

Fresh starts: 21 new Latin hypercube designs per search (make_lhs6d_seeds.py,
one LHS seed per search; --n_start for a test), written to lhs_pending.csv for
the launcher to evaluate before the search's controller starts. Set
MOBO_RING2_MAX, and MOBO_EXTRA_PARAMS for a stage 2 search, first so the designs
respect the same box as the search. lhs_pending.csv always lists the three
EXTRA_PARAMS after the six, at their built values when not searched.

Refuses to touch a directory that already exists.

Usage (from the repo's optimization/ directory):
  MOBO_RING2_MAX=960 python eai/make_searches.py --root /ddn/scratch/.../searches \\
      --warm 3 --fresh 9 --first_seed 10
"""
import argparse
import os
import subprocess
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import mobo_agent as ma  # noqa: E402  (reads MOBO_RING2_MAX and MOBO_EXTRA_PARAMS)

HERE = os.path.dirname(os.path.abspath(__file__))
OPT = os.path.dirname(HERE)
H2H = os.path.join(OPT, "..", "archive_backup", "h2h")
WARM_SOURCES = ["results_h2h_2obj.csv", "results_h2h_2obj_r1.csv", "results_h2h_2obj_r2.csv"]
PARAMS = ma.PARAM_NAMES[:6]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", required=True)
    ap.add_argument("--warm", type=int, default=3, choices=range(0, 4))
    ap.add_argument("--fresh", type=int, default=9)
    ap.add_argument("--first_seed", type=int, default=10)
    ap.add_argument("--seeds", type=int, nargs="+", default=None,
                    help="LHS seeds of the fresh searches, in place of --first_seed and --fresh (for a test "
                         "with few starts, where only some seeds pass the spread check)")
    ap.add_argument("--prefix", default="", help="Prepended to every search name")
    ap.add_argument("--n_start", type=int, default=21, help="LHS designs per fresh search")
    ap.add_argument("--warm_csv", default=None,
                    help="Evaluated rows copied into every fresh search's results table, so its optimizer "
                         "starts from them as well as its LHS designs (stage 4: the stage 2 search bests)")
    a = ap.parse_args()
    if not os.environ.get("MOBO_RING2_MAX"):
        sys.exit("ERROR: set MOBO_RING2_MAX (e.g. 960) so fresh designs use the search's box")
    if a.warm and ma.DIM > 6:
        sys.exit("ERROR: the warm starts are 6-D designs; use fresh starts with MOBO_EXTRA_PARAMS")

    made = []
    for i, src in enumerate(WARM_SOURCES[:a.warm]):
        d = pd.read_csv(os.path.join(H2H, src))
        lhs = d[d.config.astype(str).str.startswith("lhs")]
        if len(lhs) != 21:
            sys.exit(f"ERROR: {src} has {len(lhs)} starting designs, expected 21")
        name = f"{a.prefix}warm_{['r0', 'r1', 'r2'][i]}"
        path = os.path.join(a.root, name)
        os.makedirs(path)               # fails if it exists: never overwrite a search
        lhs.to_csv(os.path.join(path, "results_summary_mobo.csv"), index=False)
        made.append((name, f"21 evaluated rows from {src}"))

    for seed in a.seeds or [a.first_seed + j for j in range(a.fresh)]:
        name = f"{a.prefix}fresh_s{seed:02d}"
        path = os.path.join(a.root, name)
        os.makedirs(path)
        out = os.path.join(path, "lhs_seeds.csv")
        subprocess.run([sys.executable, os.path.join(OPT, "make_lhs6d_seeds.py"), "--n_seeds", str(a.n_start),
                        "--seed", str(seed), "--prefix", f"lhs{ma.DIM}d_e{seed:02d}_", "--out", out],
                       check=True, cwd=OPT, capture_output=True)
        seeds = pd.read_csv(out)
        for p, v in ma.EXTRA_PARAMS.items():         # fixed columns for run_node_searches.sh
            if p not in seeds:
                seeds[p] = v[2]
        seeds[["config"] + PARAMS + list(ma.EXTRA_PARAMS)].to_csv(os.path.join(path, "lhs_pending.csv"),
                                                                  index=False)
        if a.warm_csv:
            warm = pd.read_csv(a.warm_csv)
            missing = [c for c in ["config"] + ma.PARAM_NAMES + ["cnr_sector_mean"] if c not in warm]
            if missing:
                sys.exit(f"ERROR: {a.warm_csv} lacks {missing}")
            warm.to_csv(os.path.join(path, "results_summary_mobo.csv"), index=False)
        made.append((name, f"{a.n_start} LHS designs in {ma.DIM}-D, seed {seed}, "
                           f"n_det_ring2 <= {seeds.n_det_ring2.max()}"
                           + (f", plus the rows of {os.path.basename(a.warm_csv)}" if a.warm_csv else "")))

    for name, what in made:
        print(f"{name}: {what}")
    print(" ".join(os.path.join(a.root, n) for n, _ in made))


if __name__ == "__main__":
    main()
