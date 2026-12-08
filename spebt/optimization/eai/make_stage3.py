#!/usr/bin/env python3
"""Stage 3 of the Nov 2026 plan: the top designs with random aperture placement, as built.

The searches and their re-measurements placed the apertures uniformly; the built system
places them at random, at least 0.8 mm apart. In the stage 1 screen, four random layouts
cost the 6-D headline 0.11 to 0.33 CNR. Here each of four designs is built with the same
24 random layouts (aperture seeds 1001 to 1024) and scored on noise seeds 0 to 4 at 150
ML-EM iterations, T_sec 10:
  S  the stage 2b (9-D) headline, fresh_s114 mobo_0094 (headline_stage2b.txt, 3d1b1db)
  H  the 6-D headline, fresh_s28 mobo_0068 (headline.txt)
  M  the MIC 2026 design, nd2fine_960
  B  the built system as modelled, tmi_reference_000

Analysis, fixed before any result:
  A layout's score is its mean CNR over the five noise seeds at 150 iterations. A design's
  score is the mean over its 24 layouts, with a 95% t interval across layouts. Reported:
  S-B, H-B, M-B, S-M, H-M and S-H (Welch intervals), and each design's change from uniform
  placement (its selection mean on seeds 0 to 39: S 4.9526, H 4.9477, M 4.6808, B 3.5728).
  A difference is claimed only if its 95% interval excludes 0.

Writes rebuild.py's candidate files, stage3_all.csv and stage3_shard<k>.csv, each shard
with the same number of layouts of every design.

  python make_stage3.py --out_dir DIR [--shards 6] [--layouts 24]
"""
import argparse
import os

import pandas as pd

DESIGNS = {
    "S": dict(aperture_diam_mm=0.232573940772234, n_apertures=211, n_det_ring1=372, n_det_ring2=960,
              d2_inner_mm=410.1586783018397, d3_inner_mm=618.0,
              ring_thickness_mm=1.9343588103799367, coll_inner_diam_mm=85.0, d1_inner_mm=230.0),
    "H": dict(aperture_diam_mm=0.2785178672810654, n_apertures=191, n_det_ring1=414, n_det_ring2=960,
              d2_inner_mm=401.5339637511977, d3_inner_mm=512.3222874275268),
    "M": dict(aperture_diam_mm=0.2717795628467184, n_apertures=211, n_det_ring1=582, n_det_ring2=960,
              d2_inner_mm=393.1584022063654, d3_inner_mm=492.1966089700369),
    "B": dict(aperture_diam_mm=0.4, n_apertures=180, n_det_ring1=480, n_det_ring2=720,
              d2_inner_mm=390.0, d3_inner_mm=520.0),
}
FIRST_SEED = 1001


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--shards", type=int, default=6)
    ap.add_argument("--layouts", type=int, default=24)
    a = ap.parse_args()
    assert a.layouts % a.shards == 0, "every shard needs the same number of layouts of each design"
    d = pd.DataFrame([dict(name=f"stage3{b}__{b}_layout_{s}", design=b, search=f"stage3{b}",
                           config=f"{b}_layout_{s}", work_dir="", aperture_placement="random",
                           aperture_seed=s, **p)
                      for b, p in DESIGNS.items() for s in range(FIRST_SEED, FIRST_SEED + a.layouts)])
    assert d.name.is_unique
    os.makedirs(a.out_dir, exist_ok=True)
    d.to_csv(os.path.join(a.out_dir, "stage3_all.csv"), index=False)
    for k in range(a.shards):                   # design-major rows: each shard gets layouts/shards of each
        d.iloc[k::a.shards].to_csv(os.path.join(a.out_dir, f"stage3_shard{k}.csv"), index=False)
    print(f"{len(d)} designs ({len(DESIGNS)} x {a.layouts} layouts) in {a.shards} shards -> {a.out_dir}")


if __name__ == "__main__":
    main()
