"""3D ML-EM on the GPU with a sparse system matrix, from the dense 3D PPDF chunks of pymatcal/arg_ppdf_3d.py.

One pass over the dense files (all rotations, T8 poses and crystal chunks in --ppdf_dir):
  - noise-free data from the full dense matrix (tungsten penetration included), y = A x;
  - the sparse model keeps, in each detector row, the entries >= --rel times the row's largest entry
    (stored per chunk as row (int16, within the chunk), column (int32) and value (float32): 10 bytes an entry).
Then Poisson noise and ML-EM from a uniform start, with the sparse model only, so the data hold the
penetration the model leaves out.

Phantom: 3D hot rods sized for 0.2 mm voxels (6 sectors, rod diameters 0.4 to 0.9 mm, gap one diameter),
rods along z over |z| <= --rod_half_mm, in a uniform warm background over the whole voxel grid; drawn at a
quarter voxel and averaged. Activity: rods --e_hot, background --e_bg (5:1, as the 2D pipeline), scaled so the
16 projection sets hold --counts expected counts in all (the 2D pipeline's T_sec units give few counts in 3D,
where a detector sees a 4 pi solid-angle fraction). Voxel order as arg_ppdf_3d.py: z * n_xy^2 + ix * n_xy + iy.

  python mlem_sparse_3d.py --ppdf_dir DIR --out recon.npz [--iters 150] [--rel 1e-3] [--counts 1e7] [--seed 0]
"""
import argparse
import glob
import math
import os
import re
import time

import h5py
import numpy as np
import torch

RADII = (0.20, 0.25, 0.30, 0.35, 0.40, 0.45)   # mm
LAYERS = (5, 4, 3, 3, 2, 2)                     # rows of rods per sector: all within 4.5 mm of the centre
SHIFT = 1.0                                     # mm, centre to the first rod of each sector


def hot_rods_3d(n_xy, n_z, fov_xy, fov_z, rod_half, sub=4):
    """Fraction of each voxel inside a rod: (n_z, n_xy, n_xy), indexed [z, ix, iy]."""
    h = fov_xy / (n_xy * sub)
    c = (np.arange(n_xy * sub) + 0.5) * h - fov_xy / 2
    x, y = np.meshgrid(c, c, indexing="ij")
    img = np.zeros_like(x, dtype=bool)
    for k, (r, n) in enumerate(zip(RADII, LAYERS)):
        th = math.radians(60 * k + 30)
        ax, ay, px, py = math.cos(th), math.sin(th), -math.sin(th), math.cos(th)
        s = 4 * r                                                   # centre-to-centre: a gap of one diameter
        for i in range(n):
            d = SHIFT + r + i * s * math.sqrt(3) / 2
            for j in range(i + 1):
                o = (j - i / 2) * s
                img |= (x - d * ax - o * px) ** 2 + (y - d * ay - o * py) ** 2 <= r * r
    assert np.hypot(x[img], y[img]).max() <= fov_xy / 2 - 0.3, "rods leave the FOV"
    frac = img.reshape(n_xy, sub, n_xy, sub).mean(axis=(1, 3))
    zc = (np.arange(n_z) + 0.5) * (fov_z / n_z) - fov_z / 2
    return np.where(np.abs(zc)[:, None, None] <= rod_half, frac[None], 0.0)


def chunk_files(ppdf_dir):
    """Dense chunk files sorted by (rotation, pose, first crystal); each (rotation, pose) must be complete."""
    pat = re.compile(r"position_(\d+)_ppdfs3d_t8_(\d+)_v([\d.]+)_c(\d+)-(\d+)\.hdf5$")
    files = sorted((tuple(int(g) for g in m.group(1, 2, 4, 5)), f) for f in glob.glob(os.path.join(ppdf_dir, "*.hdf5"))
                   if (m := pat.search(os.path.basename(f))))
    assert files, f"no chunk files in {ppdf_dir}"
    combos = {}
    for (lay, pose, a, b), f in files:
        combos.setdefault((lay, pose), []).append((a, b))
    for k, ranges in combos.items():
        assert ranges[0][0] == 0 and all(p[1] == q[0] for p, q in zip(ranges, ranges[1:])), f"gap in {k}: {ranges}"
    ends = {r[-1][1] for r in combos.values()}
    assert len(ends) == 1, f"rotations/poses cover different crystals: {ends}"
    return [f for _, f in files], sorted(combos)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ppdf_dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--iters", type=int, default=150)
    ap.add_argument("--rel", type=float, default=1e-3, help="keep entries >= rel x row max (0 keeps all nonzero)")
    ap.add_argument("--counts", type=float, default=1e7, help="expected counts, all projection sets")
    ap.add_argument("--e_hot", type=float, default=10.0)
    ap.add_argument("--e_bg", type=float, default=2.0)
    ap.add_argument("--rod_half_mm", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data", choices=["dense", "sparse"], default="dense",
                    help="project the phantom with the full dense matrix (default) or the sparse model itself")
    ap.add_argument("--no_noise", action="store_true", help="reconstruct the expected counts, without Poisson noise")
    ap.add_argument("--save_every", type=int, default=50)
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    files, combos = chunk_files(a.ppdf_dir)
    with h5py.File(files[0], "r") as h:
        n_xy, n_z, fov_xy, fov_z = (h.attrs[k] for k in ("n_xy", "n_z", "fov_xy_mm", "fov_z_mm"))
        voxel = float(h.attrs["voxel_mm"])
    n_vox = int(n_z * n_xy * n_xy)
    frac = hot_rods_3d(int(n_xy), int(n_z), float(fov_xy), float(fov_z), a.rod_half_mm)
    x_true = torch.from_numpy(a.e_bg + (a.e_hot - a.e_bg) * frac).float().reshape(-1).to(dev)
    print(f"{len(files)} chunk files, {len(combos)} projection sets, {n_xy}x{n_xy}x{n_z} voxels of {voxel} mm, "
          f"device {dev}", flush=True)

    # ---- one pass over the dense matrix: noise-free data and the sparse model
    t0 = time.time()
    chunks, y_true, nnz, kept, total, n_rows = [], [], 0, 0.0, 0.0, 0
    for k, f in enumerate(files):
        with h5py.File(f, "r") as h:
            assert int(h.attrs["n_xy"]) == n_xy and int(h.attrs["n_z"]) == n_z
            d = torch.from_numpy(h["ppdfs"][:]).to(dev)
        assert d.shape[1] == n_vox
        keep = (d > 0) & (d >= a.rel * d.amax(dim=1, keepdim=True))
        y_true.append(d @ x_true if a.data == "dense" else (d * keep) @ x_true)
        r, c = keep.nonzero(as_tuple=True)
        v = d[r, c]
        assert d.shape[0] < 2 ** 15
        chunks.append((r.short(), c.int(), v, d.shape[0]))
        nnz += v.numel()
        kept += float(v.double().sum())
        total += float(d.double().sum())
        n_rows += d.shape[0]
        del d, keep
        if (k + 1) % 10 == 0 or k + 1 == len(files):
            print(f"  read {k + 1}/{len(files)} files, {time.time() - t0:.0f} s, nnz {nnz:,}", flush=True)
    t_load = time.time() - t0
    scale = a.counts / float(sum(float(y.sum()) for y in y_true))
    x_true *= scale
    y_true = [y * scale for y in y_true]
    gen = torch.Generator(device=dev).manual_seed(a.seed)
    ys = y_true if a.no_noise else [torch.poisson(y, generator=gen) for y in y_true]
    counts = float(sum(float(y.sum()) for y in ys))
    print(f"sparse model: {nnz:,} of {n_rows * n_vox:,} entries ({nnz / (n_rows * n_vox):.2%}), "
          f"{kept / total:.2%} of the matrix sum, {nnz * 10 / 1e9:.1f} GB; data ({a.data} matrix, {'no noise' if a.no_noise else 'Poisson'}) {counts:,.0f} counts", flush=True)

    # ---- ML-EM with the sparse model
    sens = torch.zeros(n_vox, device=dev)
    for r, c, v, n in chunks:
        sens.index_add_(0, c, v)
    sens = sens.clamp(min=1e-12)
    x = torch.ones(n_vox, device=dev)
    diffs, times, snaps = [], [], {}
    for it in range(1, a.iters + 1):
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t = time.time()
        bp = torch.zeros(n_vox, device=dev)
        for (r, c, v, n), y in zip(chunks, ys):
            r = r.int()
            p = torch.zeros(n, device=dev).index_add_(0, r, v * x[c]).clamp(min=1e-12)
            bp.index_add_(0, c, v * (y / p)[r])
        x_new = x * bp / sens
        diffs.append(float((x_new - x).norm() / x.norm()))
        x = x_new
        if dev.type == "cuda":
            torch.cuda.synchronize()
        times.append(time.time() - t)
        if it % a.save_every == 0 or it == a.iters:
            snaps[f"iter_{it}"] = x.view(int(n_z), int(n_xy), int(n_xy)).cpu().numpy()
            print(f"  iteration {it}: change {diffs[-1]:.2e}, {np.median(times):.3f} s per iteration", flush=True)
    np.savez_compressed(a.out, x_true=x_true.view(int(n_z), int(n_xy), int(n_xy)).cpu().numpy(), diffs=np.array(diffs),
                        times=np.array(times), nnz=nnz, n_rows=n_rows, n_vox=n_vox, kept_sum_fraction=kept / total,
                        counts=counts, rel=a.rel, activity_scale=scale, seed=a.seed, voxel_mm=voxel, load_s=t_load,
                        device=str(torch.cuda.get_device_name() if dev.type == "cuda" else dev),
                        data=a.data, no_noise=a.no_noise, sens=sens.view(int(n_z), int(n_xy), int(n_xy)).cpu().numpy(),
                        gpu_peak_gb=(torch.cuda.max_memory_allocated() / 1e9 if dev.type == "cuda" else 0.0), **snaps)
    print(f"saved {a.out}; load {t_load:.0f} s, ML-EM {sum(times):.1f} s", flush=True)


if __name__ == "__main__":
    main()
