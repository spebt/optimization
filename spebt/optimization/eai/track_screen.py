#!/usr/bin/env python3
"""Pull the stage 1 screen's outputs from Empire AI and draw them, so progress can be watched.

Each call: rsync the builds' in-loop images, results and geometry logs
($I/rebuild_logs) and the re-measurement's dense_cnr.csv files ($P/screen1) into
OUT/raw, then write
  OUT/recon/<design>.png         each design's in-loop ML-EM image (one noise draw, 150 iterations)
  OUT/contact_<H|M>.png          one row per screened parameter: the base, then the four values
  OUT/summary.csv, OUT/effects.png   once seeds arrive: CNR at 150 iterations, mean and SE over
                                     the seeds measured so far, against the base's
Nothing is deleted on either side.

  python track_screen.py --out /Users/Omer/Desktop/RA/optimization_progress/stage1_screen
"""
import argparse
import glob
import os
import subprocess

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

P = "/projects/su/ryao1/develop/oshah"
I = f"{P}/remeasure_inputs/screen1"
SSH = "ssh -o ControlMaster=no -o ControlPath=none -o BatchMode=yes -o ConnectTimeout=20"
LABEL = {"ring_thickness_mm": "collimator thickness (mm)", "coll_inner_diam_mm": "collimator diameter (mm)",
         "d1_inner_mm": "ring I diameter (mm)", "d4_inner_mm": "ring IV diameter (mm)",
         "n_det_ring3": "ring III crystals", "n_det_ring4": "ring IV crystals",
         "scint_radial_mm": "crystal depth (mm)", "aperture_seed": "random apertures (seed)"}
IT = 150                                            # primary endpoint, as in ANALYSIS_PLAN


def sync(raw):
    os.makedirs(raw, exist_ok=True)
    for src, dst, filt in ((f"{I}/", raw + "/inputs/", ["--include=*.csv", "--include=rebuild_logs/***",
                                                         "--exclude=*"]),
                           (f"{P}/screen1/", raw + "/screen1/", ["--include=*/", "--include=dense_cnr.csv",
                                                                 "--exclude=*"])):
        subprocess.run(["rsync", "-a", "--prune-empty-dirs", *filt, "-e", SSH, f"alpha:{src}", dst],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def inloop(raw, name):
    p = f"{raw}/inputs/rebuild_logs/{name}.csv"
    if not os.path.exists(p):
        return None
    r = pd.read_csv(p).iloc[-1]
    return r.get("cnr_sector_mean"), r.get("mpxi_windowed_active_mean")


def remeasured(raw):
    rows = []
    for f in glob.glob(f"{raw}/screen1/*/remeasure_N*_seed*/dense_cnr.csv"):
        name = f.split("/")[-3]
        seed = int(f.split("_seed")[-1].split("/")[0])
        c = pd.read_csv(f).set_index("iteration").cnr_sector_mean
        if IT in c.index:
            rows.append((name, seed, c[IT]))
    return pd.DataFrame(rows, columns=["name", "seed", "cnr"])


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--no_sync", action="store_true")
    a = ap.parse_args()
    raw = os.path.join(a.out, "raw")
    if not a.no_sync:
        sync(raw)
    cand = pd.read_csv(f"{raw}/inputs/screen_all.csv")
    imgs = {}
    for f in glob.glob(f"{raw}/inputs/rebuild_logs/*.recon.npz"):
        imgs[os.path.basename(f)[:-len(".recon.npz")]] = np.load(f)["final"]
    vmax = float(np.percentile(np.concatenate([v.ravel() for v in imgs.values()]), 99.5)) if imgs else 1.0
    os.makedirs(f"{a.out}/recon", exist_ok=True)
    m = remeasured(raw)
    stats = m.groupby("name").cnr.agg(["count", "mean", "std"]) if len(m) else pd.DataFrame()

    def caption(name):
        il = inloop(raw, name)
        t = f"in-loop {il[0]:.2f}, MPXI {il[1]:.2f}" if il and pd.notna(il[0]) else "building"
        if name in stats.index:
            s = stats.loc[name]
            t += f"\n{int(s['count'])} seeds: {s['mean']:.3f}"
        return t

    for name, img in imgs.items():                      # one PNG per design
        png = f"{a.out}/recon/{name.split('__', 1)[1]}.png"
        fig, ax = plt.subplots(figsize=(3.2, 3.6))
        ax.imshow(img, cmap="hot", vmin=0, vmax=vmax, interpolation="nearest")
        ax.set_xticks([]), ax.set_yticks([])
        ax.set_title(name.split("__", 1)[1] + "\n" + caption(name), fontsize=8)
        fig.savefig(png, dpi=110, bbox_inches="tight")
        plt.close(fig)

    for b in ("H", "M"):                                # contact sheet per base
        c = cand[cand.base == b]
        base = c[c.param == "base"].name.iloc[0]
        params = [p for p in LABEL if p in set(c.param)]
        fig, axes = plt.subplots(len(params), 5, figsize=(12.5, 2.75 * len(params)))
        for i, p in enumerate(params):
            row = [(base, "base")] + [(n, str(v)) for n, v in c[c.param == p][["name", "value"]].values]
            for j, (n, v) in enumerate(row):
                ax = axes[i, j]
                ax.set_xticks([]), ax.set_yticks([])
                if n in imgs:
                    ax.imshow(imgs[n], cmap="hot", vmin=0, vmax=vmax, interpolation="nearest")
                else:
                    ax.text(0.5, 0.5, "pending", ha="center", va="center", color="0.5", transform=ax.transAxes)
                ax.set_title(f"{v}\n{caption(n)}", fontsize=7.5)
            axes[i, 0].set_ylabel(LABEL[p], fontsize=9)
        fig.suptitle(f"Stage 1 screen around {'the best new design (H)' if b == 'H' else 'the MIC 2026 design (M)'}:"
                     f" in-loop images, one noise draw", fontsize=12)
        fig.savefig(f"{a.out}/contact_{b}.png", dpi=80, bbox_inches="tight")
        plt.close(fig)

    if len(stats):                                       # effects once seeds arrive
        s = cand.set_index("name")[["base", "param", "value"]].join(stats, how="inner")
        s["se"] = s["std"] / np.sqrt(s["count"])
        for b in ("H", "M"):
            if (s.base == b).any() and ((s.base == b) & (s.param == "base")).any():
                ref = s[(s.base == b) & (s.param == "base")].iloc[0]
                s.loc[s.base == b, "diff_vs_base"] = s.loc[s.base == b, "mean"] - ref["mean"]
        s.sort_values(["base", "param"]).to_csv(f"{a.out}/summary.csv")
        params = list(LABEL)
        fig, axes = plt.subplots(2, len(params), figsize=(2.6 * len(params), 6), squeeze=False)
        for i, b in enumerate(("H", "M")):
            ref = s[(s.base == b) & (s.param == "base")]
            for j, p in enumerate(params):
                ax = axes[i, j]
                d = s[(s.base == b) & (s.param == p)]
                x = np.arange(len(d))
                ax.errorbar(x, d["mean"], yerr=1.96 * d["se"], fmt="o", color="#005BBB", ms=4, capsize=2)
                if len(ref):
                    ax.axhline(ref["mean"].iloc[0], color="#C0392B", lw=1, ls="--")
                ax.set_xticks(x, [str(v) for v in d.value], fontsize=7)
                ax.set_title(LABEL[p] if i == 0 else "", fontsize=8)
                if j == 0:
                    ax.set_ylabel(f"{b}: CNR at {IT} it.", fontsize=8)
        fig.suptitle("Stage 1 screen: mean CNR over the seeds so far (95% CI); dashed = base design", fontsize=11)
        fig.tight_layout()
        fig.savefig(f"{a.out}/effects.png", dpi=100)
        plt.close(fig)
    print(f"{len(imgs)} of {len(cand)} images; {len(m)} seed runs; outputs in {a.out}")


if __name__ == "__main__":
    main()
