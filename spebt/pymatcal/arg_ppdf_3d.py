#!/usr/bin/env python3
"""3D PPDFs (scanner_modeling/raytracer_3d.py) of one layout and T8 bed position, for a range of crystals.

  python arg_ppdf_3d.py LAYOUT_IDX --layout_file F --output_dir D [--pose_idx 0] [--voxel_mm 0.2]
      [--n_fine 32] [--n_coarse 2] [--crystals 0:3360] [--mode pinhole]

Writes position_<layout>_ppdfs3d_t8_<pose>_v<voxel>_c<start>-<stop>.hdf5 with dataset "ppdfs",
(n_crystals * 10, n_voxels) float32: row = crystal * 10 + axial bin (bin 0 at z = -10 mm), voxel =
z * n_xy^2 + ix * n_xy + iy. The FOV is 10 mm x 10 mm in xy, as in 2D, and 6 mm long, centred on the
bed position; the grid and the geometry are in the file's attributes.
"""
import argparse
import os
import time

import h5py
import torch

from arg_ppdf_t8 import ellipse_offsets_t8
from scanner_modeling import raytracer_3d as r3
from scanner_modeling.geometry_2d import fov_tensor_dict, load_scanner_geometry_from_layout, load_scanner_layouts

FOV_XY_MM, FOV_Z_MM, SFOV_SUBDIV = 10.0, 6.0, (5, 5)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("layout_idx", type=int)
    ap.add_argument("--layout_file", required=True)
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--pose_idx", type=int, default=0, help="T8 bed position, 0 to 7")
    ap.add_argument("--a_mm", type=float, default=0.2)
    ap.add_argument("--b_mm", type=float, default=0.2)
    ap.add_argument("--voxel_mm", type=float, default=0.2)
    ap.add_argument("--n_fine", type=int, default=32, help="z' nodes inside the hole window, per bin")
    ap.add_argument("--n_coarse", type=int, default=2, help="z' nodes on each side of the window, per bin")
    ap.add_argument("--crystals", default=None, help="START:STOP (default: all)")
    ap.add_argument("--mode", default="pinhole", choices=["pinhole", "slit"])
    a = ap.parse_args()

    full = torch.load(a.layout_file, weights_only=False)
    cfg = full["paper_config"]
    r_in = cfg["ring_inner_diameter_mm"] / 2
    r_shell = (r_in, r_in + cfg["ring_thickness_mm"])
    layouts, md5 = load_scanner_layouts(os.path.dirname(a.layout_file), os.path.basename(a.layout_file))
    geom = load_scanner_geometry_from_layout(a.layout_idx, layouts)
    circles = layouts[f"position {a.layout_idx:03d}"]["plate circles"]
    n_cr = geom[1].shape[0]
    start, stop = (int(x) for x in a.crystals.split(":")) if a.crystals else (0, n_cr)

    n_xy, n_z = round(FOV_XY_MM / a.voxel_mm), round(FOV_Z_MM / a.voxel_mm)
    dx, dy = ellipse_offsets_t8(a.a_mm, a.b_mm)[a.pose_idx]
    fov = fov_tensor_dict((n_xy, n_xy), (FOV_XY_MM, FOV_XY_MM), (dx, dy), SFOV_SUBDIV)
    z_vox = (torch.arange(n_z, dtype=torch.float64) + 0.5) * a.voxel_mm - FOV_Z_MM / 2

    os.makedirs(a.output_dir, exist_ok=True)
    out = os.path.join(a.output_dir, f"position_{a.layout_idx:03d}_ppdfs3d_t8_{a.pose_idx:02d}_"
                                     f"v{a.voxel_mm:g}_c{start}-{stop}.hdf5")
    t0 = time.time()
    with h5py.File(out + ".part", "w") as h:
        h.attrs.update(dict(layout_idx=a.layout_idx, layouts_md5=md5, pose_idx=a.pose_idx, dx_mm=dx, dy_mm=dy,
                            voxel_mm=a.voxel_mm, n_xy=n_xy, n_z=n_z, fov_xy_mm=FOV_XY_MM, fov_z_mm=FOV_Z_MM,
                            n_doi=r3.N_DOI, scint_axial_mm=r3.SCINT_AXIAL_MM, n_fine=a.n_fine, n_coarse=a.n_coarse, mode=a.mode,
                            r_shell_mm=r_shell, hole_radius_mm=float(circles["radius_mm"]),
                            mu_per_mm=(r3.MU_TUNGSTEN, r3.MU_GAGG), crystals=(start, stop)))
        d = h.create_dataset("ppdfs", ((stop - start) * r3.N_DOI, n_z * n_xy * n_xy), dtype="f",
                             chunks=(r3.N_DOI, n_z * n_xy * n_xy))
        for k, c in enumerate(range(start, stop)):
            d[k * r3.N_DOI:(k + 1) * r3.N_DOI] = r3.ppdf_3d_crystal(
                c, geom, fov, z_vox, circles["centers"], float(circles["radius_mm"]), r_shell, a.mode, a.n_coarse,
                a.n_fine).numpy()
            if (k + 1) % 50 == 0:
                print(f"  {k + 1}/{stop - start} crystals, {time.time() - t0:.0f} s", flush=True)
    os.replace(out + ".part", out)                       # only finished files get the final name
    print(f"wrote {out} in {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
