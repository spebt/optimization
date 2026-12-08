#!/usr/bin/env python3
"""Stage 1 of the Nov 2026 plan: screen the hardware the searches held fixed.

One parameter at a time, four values each, around two designs: H, the best new design
(fresh_s28 mobo_0068), and M, the MIC 2026 design (nd2fine_960). The two bases are
rebuilt too; H keeps its campaign name, so its rebuild must reproduce its recorded
in-loop CNR and MPXI to 1e-6 (rebuild.py), which checks the new geometry code on Grace.
Writes rebuild.py's candidate files, one per Grace node: screen_shard<k>.csv.

  python make_screen.py --out_dir DIR [--shards 4]
"""
import argparse
import os

import pandas as pd

BASES = {
    "H": dict(search="fresh_s28", config="mobo_0068_ap0.2785_nap191_nd1_414_nd2_960_d2_402_d3_512",
              aperture_diam_mm=0.2785178672810654, n_apertures=191, n_det_ring1=414, n_det_ring2=960,
              d2_inner_mm=401.5339637511977, d3_inner_mm=512.3222874275268,
              inloop_cnr=5.202366908391316, mpxi=1.959433762941052),
    "M": dict(search="screenM", config="M_base",
              aperture_diam_mm=0.2717795628467184, n_apertures=211, n_det_ring1=582, n_det_ring2=960,
              d2_inner_mm=393.1584022063654, d3_inner_mm=492.1966089700369),
}
# built-system value -> four screen values (ring gaps, packing and aperture spacing checked by
# running the geometry generator on every design before submission)
SCREEN = {
    "ring_thickness_mm": (2.5, [1.5, 2.0, 3.0, 4.0]),
    "coll_inner_diam_mm": (67.5, [55.0, 60.0, 75.0, 85.0]),
    "d1_inner_mm": (260.0, [230.0, 245.0, 290.0, 330.0]),
    "d4_inner_mm": (650.0, [580.0, 610.0, 700.0, 760.0]),
    "n_det_ring3": (960, [720, 840, 1080, 1200]),
    "n_det_ring4": (1200, [960, 1080, 1320, 1440]),
    "scint_radial_mm": (6.0, [4.0, 5.0, 8.0, 10.0]),
    "aperture_seed": (None, [2025, 7, 11, 42]),          # random placement, as built; four draws
}


def rows():
    for b, base in BASES.items():
        yield dict(name=f"{base['search']}__{base['config']}", arm="screen", base=b, param="base", value="",
                   **base)
        for p, (_, values) in SCREEN.items():
            for v in values:
                cfg = f"{b}_{p}_{v}"
                r = {k: x for k, x in base.items() if k not in ("search", "config", "inloop_cnr", "mpxi")}
                r[p] = v
                if p == "aperture_seed":
                    r["aperture_placement"] = "random"
                yield dict(name=f"screen{b}__{cfg}", arm="screen", base=b, param=p, value=v,
                           search=f"screen{b}", config=cfg, **r)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--shards", type=int, default=4)
    a = ap.parse_args()
    d = pd.DataFrame(list(rows()))
    d["work_dir"] = ""
    assert d.name.is_unique and len(d) == 2 + 2 * sum(len(v) for _, v in SCREEN.values())
    os.makedirs(a.out_dir, exist_ok=True)
    d.to_csv(os.path.join(a.out_dir, "screen_all.csv"), index=False)
    for k in range(a.shards):                     # round-robin keeps each node's mix of parameters alike
        d.iloc[k::a.shards].to_csv(os.path.join(a.out_dir, f"screen_shard{k}.csv"), index=False)
    print(f"{len(d)} designs in {a.shards} shards -> {a.out_dir}")


if __name__ == "__main__":
    main()
