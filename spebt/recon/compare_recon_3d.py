"""Compare 3D reconstructions from mlem_sparse_3d.py: timing, contrast, CNR and a figure.

CNR as the 2D pipeline (run_recon_comparison.compute_cnr), on each plane that holds rods: rods are the voxels
more than 10% inside a rod, background the voxels without rod in the annulus 1.0 to 4.5 mm from the centre,
CNR_k = (mean rod_k - mean background) / SD background for the six 60-degree sectors, then their mean; the
table gives the mean over the rod planes. Containment: rod-to-background ratio over the planes without rods.

  python compare_recon_3d.py --out fig.png A.npz [B.npz ...]
"""
import argparse
import math
import os

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plane_cnr(img, frac, fov_xy=10.0):
    n = img.shape[0]
    c = (np.arange(n) + 0.5) * fov_xy / n - fov_xy / 2
    x, y = np.meshgrid(c, c, indexing="ij")
    r, phi = np.hypot(x, y), np.degrees(np.arctan2(y, x)) % 360
    rod, bg = frac > 0.1, (frac == 0) & (r >= 1.0) & (r <= 4.5)
    m, sd = img[bg].mean(), img[bg].std()
    cnr = [(img[rod & (phi >= a) & (phi < a + 60)].mean() - m) / sd for a in range(0, 360, 60)]
    return float(np.mean(cnr))


def summary(z):
    t, r = z["x_true"], z[sorted((k for k in z.files if k.startswith("iter_")), key=lambda k: int(k[5:]))[-1]]
    frac = (t - t.min()) / (t.max() - t.min())
    rod_planes = [k for k in range(t.shape[0]) if frac[k].max() > 0.99 * frac.max()]   # planes fully in the rods
    edge = [k for k in range(t.shape[0]) if 0 < frac[k].max() <= 0.99 * frac.max()]
    other = [k for k in range(t.shape[0]) if k not in rod_planes + edge]
    rod2d = frac[rod_planes[0]] > 0.1
    ratio = lambda img: img[..., rod2d].mean() / img[..., ~rod2d].mean()
    return dict(r=r, t=t, frac=frac, rod_planes=rod_planes,
                cnr=np.mean([plane_cnr(r[k], frac[k]) for k in rod_planes]),
                contrast=ratio(r[rod_planes]), true_contrast=ratio(t[rod_planes]),
                outside=ratio(r[other]) if other else math.nan)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("files", nargs="+")
    a = ap.parse_args()
    rows = []
    for f in a.files:
        z = np.load(f)
        s = summary(z)
        label = (f"{str(z['model'])} model, " if 'model' in z.files else "") + f"{float(z['voxel_mm']):g} mm, " + \
                f"{str(z['data']) if 'data' in z.files else 'dense'} data, " + \
                ("no noise" if 'no_noise' in z.files and bool(z["no_noise"]) else f"Poisson {float(z['counts']):.3g} counts")
        rows.append((label, s))
        print(f"{os.path.basename(f)}: {label}; device {z['device']}, {np.median(z['times']):.3f} s per iteration, "
              f"GPU peak {float(z['gpu_peak_gb']):.1f} GB, load {float(z['load_s']):.0f} s; "
              f"CNR {s['cnr']:.2f}; rod/background {s['contrast']:.2f} (true {s['true_contrast']:.2f}); "
              f"outside the rods' planes {s['outside']:.2f}")
    t, frac = rows[0][1]["t"], rows[0][1]["frac"]
    rp = rows[0][1]["rod_planes"]
    fig, ax = plt.subplots(2, len(rows) + 1, figsize=(3.2 * (len(rows) + 1), 6.4))
    imgs = [("phantom", t)] + [(lab, s["r"]) for lab, s in rows]
    for j, (lab, v) in enumerate(imgs):
        ax[0, j].imshow(v[rp].mean(0).T, origin="lower", cmap="hot", extent=(-5, 5, -5, 5))
        ax[0, j].set_title(lab + "\nmean of the rod planes", fontsize=8)
        ax[1, j].imshow(v[:, v.shape[1] // 2, :], origin="lower", cmap="hot", extent=(-5, 5, -3, 3), aspect="auto")
        ax[1, j].set_title("x = +0.1 mm: y across, z up", fontsize=8)
        for b in ax[:, j]:
            b.set_xticks([]); b.set_yticks([])
    fig.tight_layout()
    fig.savefig(a.out, dpi=110)
    print("saved", a.out)


if __name__ == "__main__":
    main()
