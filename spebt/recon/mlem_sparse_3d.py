"""3D ML-EM on the GPU with a sparse system matrix, from the dense 3D PPDF chunks of pymatcal/arg_ppdf_3d.py.

One pass over the dense files (all rotations, T8 poses and crystal chunks in --ppdf_dir):
  - noise-free data from the full dense matrix (tungsten penetration included), y = A x;
  - the sparse model keeps, in each detector row, the entries >= --rel times the row's largest entry
    (stored per chunk as row (int16, within the chunk), column (int32) and value (float32): 10 bytes an entry).
Then Poisson noise and ML-EM from a uniform start, with the sparse model only, so the data hold the
penetration the model leaves out. --model dense keeps the full matrix on the GPU instead (when it fits), and
--model stream keeps it in host memory and copies it to the GPU block by block in every iteration (blockwise,
for matrices larger than the GPU); --model sparse_stream does the same with the sparse model (0.1 mm voxels).
The matrix is read once for all runs: one per --counts level and --seed.

Phantom: 3D hot rods sized for 0.2 mm voxels (6 sectors, rod diameters 0.4 to 0.9 mm, gap one diameter),
rods along z over |z| <= --rod_half_mm, in a uniform warm background over the whole voxel grid; drawn on a
0.05 mm (or finer) sub-grid and averaged, with the rods' axial overlap of each plane. Activity: rods --e_hot,
background --e_bg (5:1, as the 2D pipeline), scaled so the 16 projection sets hold --counts expected counts in
all (the 2D pipeline's T_sec units give few counts in 3D, where a detector sees a 4 pi solid-angle fraction).
Voxel order as arg_ppdf_3d.py: z * n_xy^2 + ix * n_xy + iy.

  python mlem_sparse_3d.py --ppdf_dir DIR --out recon.npz [--iters 150] [--rel 1e-3] [--counts 1e7] [--seed 0]
  python mlem_sparse_3d.py --ppdf_dir DIR --out 'r_c{counts:.0e}_s{seed}.npz' --counts 1e6 1e7 --seed 0 1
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


def hot_rods_3d(n_xy, n_z, fov_xy, fov_z, rod_half, sub=None):
    """Fraction of each voxel inside a rod: (n_z, n_xy, n_xy), indexed [z, ix, iy]."""
    sub = sub or max(4, math.ceil(fov_xy / n_xy / 0.05 - 1e-9))   # 4 at 0.2 mm voxels, as before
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
    dz = fov_z / n_z
    lo = np.arange(n_z) * dz - fov_z / 2
    w = np.round(np.clip(np.minimum(lo + dz, rod_half) - np.maximum(lo, -rod_half), 0, None) / dz, 6)
    return w[:, None, None] * frac[None]


def pinned(t):
    """Page-locked copy for fast copies to the GPU; the plain tensor if the node refuses to lock that much."""
    try:
        return t.pin_memory()
    except RuntimeError as e:
        print(f"  pin_memory failed ({e}); streaming from pageable memory", flush=True)
        return t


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
    ap.add_argument("--out", required=True, help="may hold {counts} and {seed}; it must when there are several runs")
    ap.add_argument("--iters", type=int, default=150)
    ap.add_argument("--model", choices=["sparse", "dense", "stream", "sparse_stream"], default="sparse",
                    help="sparse: entries >= rel x row max, on the GPU; dense: the full matrix on the GPU; "
                         "stream: the full matrix in host memory, copied to the GPU block by block each iteration; "
                         "sparse_stream: the sparse model in host memory, copied the same way")
    ap.add_argument("--rel", type=float, default=1e-3, help="sparse model: keep entries >= rel x row max (0: all nonzero)")
    ap.add_argument("--counts", type=float, nargs="+", default=[1e7], help="expected counts, all projection sets")
    ap.add_argument("--e_hot", type=float, default=10.0)
    ap.add_argument("--e_bg", type=float, default=2.0)
    ap.add_argument("--rod_half_mm", type=float, default=2.0)
    ap.add_argument("--seed", type=int, nargs="+", default=[0])
    ap.add_argument("--data", choices=["dense", "sparse"], default="dense",
                    help="project the phantom with the full dense matrix (default) or the sparse model itself")
    ap.add_argument("--no_noise", action="store_true", help="reconstruct the expected counts, without Poisson noise")
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    ap.add_argument("--save_every", type=int, default=50)
    a = ap.parse_args()
    sparse = a.model.startswith("sparse")
    if not sparse and a.data == "sparse":
        ap.error("--data sparse needs --model sparse")
    runs = [(c, s) for c in a.counts for s in (a.seed[:1] if a.no_noise else a.seed)]
    if len({a.out.format(counts=c, seed=s) for c, s in runs}) < len(runs):
        ap.error(f"{len(runs)} runs need {{counts}} and/or {{seed}} in --out")
    dev = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device)
    files, combos = chunk_files(a.ppdf_dir)
    with h5py.File(files[0], "r") as h:
        n_xy, n_z, fov_xy, fov_z = (h.attrs[k] for k in ("n_xy", "n_z", "fov_xy_mm", "fov_z_mm"))
        voxel = float(h.attrs["voxel_mm"])
    n_vox = int(n_z * n_xy * n_xy)
    frac = hot_rods_3d(int(n_xy), int(n_z), float(fov_xy), float(fov_z), a.rod_half_mm)
    x_true = torch.from_numpy(a.e_bg + (a.e_hot - a.e_bg) * frac).float().reshape(-1).to(dev)
    print(f"{len(files)} chunk files, {len(combos)} projection sets, {n_xy}x{n_xy}x{n_z} voxels of {voxel} mm, "
          f"device {dev}", flush=True)

    # ---- one pass over the dense matrix: noise-free data, the model and the sensitivity image
    t0 = time.time()
    chunks, y_true, nnz, kept, total, n_rows = [], [], 0, 0.0, 0.0, 0
    sens = torch.zeros(n_vox, device=dev)
    for k, f in enumerate(files):
        with h5py.File(f, "r") as h:
            assert int(h.attrs["n_xy"]) == n_xy and int(h.attrs["n_z"]) == n_z
            host = torch.from_numpy(h["ppdfs"][:])
        d = host.to(dev)
        assert d.shape[1] == n_vox
        total += float(d.double().sum())
        n_rows += d.shape[0]
        if sparse:
            keep = (d > 0) & (d >= a.rel * d.amax(dim=1, keepdim=True))
            y_true.append(d @ x_true if a.data == "dense" else (d * keep) @ x_true)
            r, c = keep.nonzero(as_tuple=True)
            v = d[r, c]
            assert d.shape[0] < 2 ** 15
            sens.index_add_(0, c.int(), v)
            trip = (r.short(), c.int(), v)
            if a.model == "sparse_stream":
                trip = tuple(pinned(t.cpu()) if dev.type == "cuda" else t for t in trip)
            chunks.append((*trip, d.shape[0]))
            nnz += v.numel()
            kept += float(v.double().sum())
            del keep
        else:
            y_true.append(d @ x_true)
            sens += d.sum(dim=0)
            chunks.append(d if a.model == "dense" else (pinned(host) if dev.type == "cuda" else host))
            nnz += d.numel()
            kept = total
        del d, host
        if (k + 1) % 10 == 0 or k + 1 == len(files):
            print(f"  read {k + 1}/{len(files)} files, {time.time() - t0:.0f} s, nnz {nnz:,}", flush=True)
    t_load = time.time() - t0
    sens = sens.clamp(min=1e-12)
    model_gb = nnz * (10 if sparse else 4) / 1e9
    base = float(sum(float(y.sum()) for y in y_true))
    print(f"{a.model} model: {nnz:,} of {n_rows * n_vox:,} entries ({nnz / (n_rows * n_vox):.2%}), "
          f"{kept / total:.2%} of the matrix sum, {model_gb:.1f} GB{' in host memory' if 'stream' in a.model else ''}; "
          f"data from the {a.data} matrix; {len(runs)} run(s)", flush=True)

    # ---- ML-EM, one run per (counts, seed)
    for counts_target, seed in runs:
        scale = counts_target / base
        gen = torch.Generator(device=dev).manual_seed(seed)
        ys = [y * scale for y in y_true]
        if not a.no_noise:
            ys = [torch.poisson(y, generator=gen) for y in ys]
        counts = float(sum(float(y.sum()) for y in ys))
        x = torch.ones(n_vox, device=dev)
        diffs, times, snaps = [], [], {}
        for it in range(1, a.iters + 1):
            if dev.type == "cuda":
                torch.cuda.synchronize()
            t = time.time()
            bp = torch.zeros(n_vox, device=dev)
            for ch, y in zip(chunks, ys):
                if sparse:
                    r, c, v = (t.to(dev, non_blocking=True) for t in ch[:3])   # no copy for the sparse model
                    n, r = ch[3], r.int()
                    p = torch.zeros(n, device=dev).index_add_(0, r, v * x[c]).clamp(min=1e-12)
                    bp.index_add_(0, c, v * (y / p)[r])
                else:
                    d = ch.to(dev, non_blocking=True)        # no copy for the dense model
                    bp += (y / (d @ x).clamp(min=1e-12)) @ d
            x_new = x * bp / sens
            diffs.append(float((x_new - x).norm() / x.norm()))
            x = x_new
            if dev.type == "cuda":
                torch.cuda.synchronize()
            times.append(time.time() - t)
            if it % a.save_every == 0 or it == a.iters:
                snaps[f"iter_{it}"] = x.view(int(n_z), int(n_xy), int(n_xy)).cpu().numpy()
                print(f"  counts {counts:,.0f} seed {seed} iteration {it}: change {diffs[-1]:.2e}, "
                      f"{np.median(times):.3f} s per iteration", flush=True)
        out = a.out.format(counts=counts_target, seed=seed)
        np.savez_compressed(out, x_true=(x_true * scale).view(int(n_z), int(n_xy), int(n_xy)).cpu().numpy(),
                            diffs=np.array(diffs), times=np.array(times), nnz=nnz, n_rows=n_rows, n_vox=n_vox,
                            kept_sum_fraction=kept / total, counts=counts, counts_target=counts_target, rel=a.rel,
                            model=a.model, model_gb=model_gb, activity_scale=scale, seed=seed, voxel_mm=voxel,
                            load_s=t_load, device=str(torch.cuda.get_device_name() if dev.type == "cuda" else dev),
                            data=a.data, no_noise=a.no_noise, sens=sens.view(int(n_z), int(n_xy), int(n_xy)).cpu().numpy(),
                            gpu_peak_gb=(torch.cuda.max_memory_allocated() / 1e9 if dev.type == "cuda" else 0.0), **snaps)
        print(f"saved {out}; load {t_load:.0f} s, ML-EM {sum(times):.1f} s", flush=True)


if __name__ == "__main__":
    main()
