#!/usr/bin/env python3
"""Pull the stage 2 searches' progress from Empire AI and draw it, so progress can be watched.

Each call:
  1. through a running stage 2 job (scratch is visible only from Grace nodes), copy each new
     design's in-loop image (cnr_inloop/recon_mlem_T8.npz, key final: noise draw 0) as float16
     into $P/progress_stage2b/<search>/<design>.npz; nothing on scratch is changed
  2. rsync those images and the searches' CSVs ($P/mirror_stage2b) into OUT/raw
  3. write
       OUT/recon/<search>/<design>.png   each design's in-loop image, drawn once
       OUT/progress.png                  best CNR so far inside the MPXI window, per search
       OUT/top.png                       the 12 best designs inside the window
       OUT/summary.csv                   every design, best first
Nothing is deleted on either side.

  python track_stage2.py --out /Users/Omer/Desktop/RA/optimization_progress/stage2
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
SSH = ["ssh", "-o", "ControlMaster=no", "-o", "ControlPath=none", "-o", "BatchMode=yes",
       "-o", "ConnectTimeout=40", "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=8"]
JOBS = ",".join(f"s2b_node{k}{b}" for k in range(1, 5) for b in ("", "b"))
N_START = 21
WINDOW = (1.5, 2.5)
PARAMS = ["aperture_diam_mm", "n_apertures", "n_det_ring1", "n_det_ring2", "d2_inner_mm", "d3_inner_mm",
          "ring_thickness_mm", "coll_inner_diam_mm", "d1_inner_mm"]
# Runs on a Grace node through srun; a file still being written fails to load and waits for the next call.
COPY = f"""
import glob, os, numpy as np
n = 0
for f in glob.glob("/ddn/scratch/suny/oshah/stage2b/node*/*/*/cnr_inloop/recon_mlem_T8.npz"):
    search, design = f.split("/")[-4], f.split("/")[-3]
    out = "{P}/progress_stage2b/" + search + "/" + design + ".npz"
    if os.path.exists(out):
        continue
    try:
        img = np.load(f)["final"]
    except Exception:
        continue
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.savez_compressed(out, final=img.astype(np.float16))
    n += 1
print(n, "new images")
"""


def sync(raw):
    remote = (f'J=$(squeue -u $USER -h -t R -n {JOBS} -o %i | head -1); '
              f'if [ -n "$J" ]; then srun --jobid=$J --overlap -N1 -n1 $HOME/venvs/spebt-arm64/bin/python -; '
              f'else echo "no running stage 2 job: images not copied"; fi')
    r = subprocess.run(SSH + ["alpha", remote], input=COPY, capture_output=True, text=True, timeout=900)
    print(r.stdout.strip().splitlines()[-1] if r.stdout.strip() else f"image copy failed: {r.stderr.strip()[-200:]}")
    e = " ".join(SSH)
    for src, dst, filt in ((f"{P}/mirror_stage2b/", f"{raw}/mirror/", ["--exclude=history/", "--include=*/",
                                                                      "--include=*.csv", "--exclude=*"]),
                           (f"{P}/progress_stage2b/", f"{raw}/images/", [])):
        subprocess.run(["rsync", "-a", "--prune-empty-dirs", *filt, "-e", e, f"alpha:{src}", dst],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=1800)


def load(raw):
    rows = []
    for f in sorted(glob.glob(f"{raw}/mirror/*/results_summary_mobo.csv")):
        if os.path.getsize(f) == 0:                       # emptied by a failed write (full scratch)
            continue
        d = pd.read_csv(f)
        d.insert(0, "search", os.path.basename(os.path.dirname(f)))
        d.insert(1, "eval", np.arange(1, len(d) + 1))    # rows are appended in evaluation order
        rows.append(d)
    if not rows:
        return pd.DataFrame()
    d = pd.concat(rows, ignore_index=True)
    # Metrics are written before the CNR; a design still being scored has no CNR yet.
    d = d.reindex(columns=[*d.columns, *{"cnr_sector_mean", "cnr_sector_mean_sd"} - set(d.columns)])
    d = d.dropna(subset=["cnr_sector_mean"])
    m = d.mpxi_windowed_active_mean
    d["in_window"] = (m >= WINDOW[0]) & (m <= WINDOW[1])
    return d


def short(config):
    return config.split("_ap")[0].replace("lhs9d_", "")


def caption(r):
    return (f"{r.search} {short(r.config)}\nCNR {r.cnr_sector_mean:.2f} ± {r.cnr_sector_mean_sd:.2f}, "
            f"MPXI {r.mpxi_windowed_active_mean:.2f}\nd {r.aperture_diam_mm:.2f}, n {r.n_apertures:.0f}, "
            f"t {r.ring_thickness_mm:.2f}, c {r.coll_inner_diam_mm:.0f}, d1 {r.d1_inner_mm:.0f}")


def image(raw, r):
    p = f"{raw}/images/{r.search}/{r.config}.npz"
    return np.load(p)["final"].astype(np.float32) if os.path.exists(p) else None


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--no_sync", action="store_true")
    a = ap.parse_args()
    raw = os.path.join(a.out, "raw")
    if not a.no_sync:
        sync(raw)
    d = load(raw)
    if d.empty:
        print("no results yet")
        return
    d.sort_values("cnr_sector_mean", ascending=False)[
        ["search", "eval", "config", *PARAMS, "cnr_sector_mean", "cnr_sector_mean_sd",
         "mpxi_windowed_active_mean", "in_window", "sensitivity_total"]].to_csv(f"{a.out}/summary.csv", index=False)

    n_new = 0
    for r in d.itertuples():                              # one PNG per design, drawn once
        png = f"{a.out}/recon/{r.search}/{r.config}.png"
        img = None if os.path.exists(png) else image(raw, r)
        if img is None:
            continue
        os.makedirs(os.path.dirname(png), exist_ok=True)
        fig, ax = plt.subplots(figsize=(3.2, 3.8))
        ax.imshow(img, cmap="hot", vmin=0, vmax=float(np.percentile(img, 99.5)), interpolation="nearest")
        ax.set_xticks([]), ax.set_yticks([])
        ax.set_title(caption(r), fontsize=7)
        fig.savefig(png, dpi=110, bbox_inches="tight")
        plt.close(fig)
        n_new += 1

    fig, ax = plt.subplots(figsize=(9, 5))                # best so far inside the window
    for s, g in d.groupby("search"):
        best = g.cnr_sector_mean.where(g.in_window).cummax().ffill()
        ax.plot(g["eval"], best, lw=1, alpha=0.6)
    ax.axvline(N_START + 0.5, color="0.4", ls="--", lw=1)
    ax.text(N_START + 1, ax.get_ylim()[0], " optimizer starts", color="0.4", fontsize=8, va="bottom")
    ax.set_xlabel("designs evaluated in the search")
    ax.set_ylabel(f"best CNR so far, MPXI {WINDOW[0]}-{WINDOW[1]}")
    ax.set_title(f"Stage 2: {d.search.nunique()} searches, {len(d)} designs evaluated")
    fig.tight_layout()
    fig.savefig(f"{a.out}/progress.png", dpi=110)
    plt.close(fig)

    top = d[d.in_window].nlargest(12, "cnr_sector_mean")  # the best designs, on one scale
    imgs = [image(raw, r) for r in top.itertuples()]
    have = [i for i in imgs if i is not None]
    vmax = float(np.percentile(np.concatenate([i.ravel() for i in have]), 99.5)) if have else 1.0
    fig, axes = plt.subplots(3, 4, figsize=(12.5, 11.5))
    for ax, r, img in zip(axes.ravel(), top.itertuples(), imgs):
        if img is not None:
            ax.imshow(img, cmap="hot", vmin=0, vmax=vmax, interpolation="nearest")
        else:
            ax.text(0.5, 0.5, "image pending", ha="center", va="center", color="0.5", transform=ax.transAxes)
        ax.set_title(caption(r), fontsize=7.5)
    for ax in axes.ravel():
        ax.set_xticks([]), ax.set_yticks([])
    fig.suptitle("Stage 2: best designs inside the MPXI window (in-loop images, noise draw 0, one scale)",
                 fontsize=11)
    fig.savefig(f"{a.out}/top.png", dpi=90, bbox_inches="tight")
    plt.close(fig)

    b = d[d.in_window].nlargest(1, "cnr_sector_mean")
    best = f"best {b.cnr_sector_mean.iloc[0]:.3f} ({b.search.iloc[0]} {short(b.config.iloc[0])})" if len(b) else "none in window"
    print(f"{len(d)} designs in {d.search.nunique()} searches; {n_new} new images; {best}; outputs in {a.out}")


if __name__ == "__main__":
    main()
