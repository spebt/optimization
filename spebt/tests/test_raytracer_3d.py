"""Checks of the 3D ray tracer (pymatcal/scanner_modeling/raytracer_3d.py) on the benchmark layout.

  ../../.venv/bin/python -m pytest -q test_raytracer_3d.py
"""
import math
import os
import sys

import numpy as np
import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "pymatcal"))
from scanner_modeling import raytracer_3d as r3  # noqa: E402
from scanner_modeling._raytracer_2d._local_functions import (  # noqa: E402
    ppdf_2d_local, reduced_edges_2d_local, sfov_properties, subdivision_grid_rectangle)
from scanner_modeling.geometry_2d import (  # noqa: E402
    fov_tensor_dict, load_scanner_geometry_from_layout, load_scanner_layouts)

LAYOUT = "scanner_layouts_24a4365260a3f68491dfa8ca55e0ecc2_rot2_ang1p0deg_trans1x1_step0p0x0p0.tensor"
R_SHELL = (33.75, 36.25)                      # benchmark: 67.5 mm inner diameter, 2.5 mm wall
CRYSTALS = [0, 700, 1500, 3000]               # one in each ring (480, 720, 960, 1200 crystals)


@pytest.fixture(scope="module")
def scanner():
    layouts, _ = load_scanner_layouts(os.path.join(HERE, "..", "geometry"), LAYOUT)
    geom = load_scanner_geometry_from_layout(0, layouts)
    circles = layouts["position 000"]["plate circles"]
    fov = fov_tensor_dict((50, 50), (10, 10), (0.0, 0.0), (5, 5))
    return geom, circles["centers"], float(circles["radius_mm"]), fov


def test_inplane_lengths_rebuild_the_2d_ppdf(scanner):
    (plate_v, cryst_v, plate_e, cryst_e), _, _, fov = scanner
    ids, pix, corners = sfov_properties(fov)
    grid, mu = subdivision_grid_rectangle((1, 5)), torch.tensor([3.5, 0.5])
    for c in CRYSTALS:
        for s in (0, 12, 24):
            pl, cr = reduced_edges_2d_local(s, c, corners, plate_v, plate_e, cryst_v, cryst_e)
            ref = ppdf_2d_local(s, c, pix, cryst_v, pl, cr, grid, mu, torch.device("cpu"))
            got = r3.ppdf_2d_from_lengths(r3.inplane_lengths(pix[s], cryst_v[c], pl, cr), pix[s])
            assert ref.abs().max() > 0
            torch.testing.assert_close(got, ref, rtol=1e-5, atol=1e-12)


def test_slit_mode_in_the_midplane_is_the_2d_model(scanner):
    """At zero elevation, Omega/4pi = (in-plane projected width) h_z / (4 pi rho^2) and the 2D angular
    fraction is (projected width) / (2 pi rho): the 3D value is the 2D value times h_z / (2 rho). Up to
    about 1e-3: 2D takes each sub-element's exact polygon angle, 3D its projected area at the centroid,
    which differ at first order in depth over distance (1.2 mm over 95 mm or more), times obliquity."""
    (plate_v, cryst_v, plate_e, cryst_e), _, _, fov = scanner
    ids, pix, corners = sfov_properties(fov)
    grid, mu, h_z = subdivision_grid_rectangle((1, 5)), torch.tensor([3.5, 0.5]), 0.01
    for c in CRYSTALS:
        for s in (0, 12, 24):
            pl, cr = reduced_edges_2d_local(s, c, corners, plate_v, plate_e, cryst_v, cryst_e)
            ref = ppdf_2d_local(s, c, pix, cryst_v, pl, cr, grid, mu, torch.device("cpu")).double()
            lengths = r3.inplane_lengths(pix[s], cryst_v[c], pl, cr)
            zp = torch.zeros(len(pix[s]), 5, 1, 1, dtype=torch.float64)
            v = r3.ppdf_3d_nodes(lengths, pix[s], torch.zeros(1), zp, zp + h_z, cryst_v[c], None, 0.2, R_SHELL,
                                 "slit")[..., 0, 0]                                     # (P, S)
            cen = lengths["centroids"].double()
            rho = (cen.unsqueeze(0) - pix[s].double().unsqueeze(1)).norm(dim=2)
            got = (v * 2 * rho / h_z).sum(dim=1)
            torch.testing.assert_close(got, ref, rtol=2e-3, atol=1e-9)


def _tungsten_by_sampling(p0, p1, holes, radius, n=400_001):
    t = np.linspace(0, 1, n)
    x = p0[None] + t[:, None] * (p1 - p0)[None]
    rxy = np.hypot(x[:, 0], x[:, 1])
    shell = (rxy > R_SHELL[0]) & (rxy < R_SHELL[1])
    in_hole = np.zeros(n, bool)
    for a in holes / np.linalg.norm(holes, axis=1, keepdims=True):
        along = x[:, :2] @ a
        dist2 = (x[:, :2] ** 2).sum(1) - along ** 2 + x[:, 2] ** 2
        in_hole |= (along > 0) & (dist2 < radius ** 2)
    return (shell & ~in_hole).mean() * np.linalg.norm(p1 - p0)


def test_tungsten_path_through_the_holes_matches_sampling(scanner):
    _, holes, radius, _ = scanner
    rng = np.random.default_rng(1)
    h = holes.double().numpy()
    for _ in range(40):
        p0 = np.r_[rng.uniform(-4, 4, 2), rng.uniform(-3, 3)]
        aim = np.r_[h[rng.integers(len(h))] + rng.uniform(-0.3, 0.3, 2), rng.uniform(-0.3, 0.3)]  # near a hole
        p1 = p0 + (aim - p0) * 133.0 / np.linalg.norm(aim[:2] - p0[:2])          # on to r_xy ~ 133 mm
        got = r3.tungsten_pinhole(torch.tensor(p0[None, :2]), torch.tensor((p1 - p0)[None, None, :2]),
                                  torch.tensor([p0[2]]), torch.tensor([[[[p1[2] - p0[2]]]]]), holes, radius,
                                  R_SHELL)
        assert abs(float(got) - _tungsten_by_sampling(p0, p1, h, radius)) < 0.003


def _solid_angle_numeric(center, dims, n=200):
    """Solid angle of the side faces (normals along x and y) of an axis-aligned box seen from the origin."""
    total = 0.0
    for ax in range(2):
        for sgn in (-1, 1):
            nrm = np.zeros(3)
            nrm[ax] = sgn
            fc = center + nrm * dims[ax] / 2
            if nrm @ (-fc) <= 0:
                continue
            a, b = [k for k in range(3) if k != ax]
            u = (np.arange(n) + 0.5) / n - 0.5
            g = np.zeros((n, n, 3)) + fc
            g[..., a] += u[:, None] * dims[a]
            g[..., b] += u[None, :] * dims[b]
            d = -g
            total += ((d @ nrm) / np.linalg.norm(d, axis=2) ** 3).sum() * dims[a] * dims[b] / n ** 2
    return total


def test_column_slice_solid_angle_matches_integration():
    rng = np.random.default_rng(2)
    for _ in range(20):
        dims = np.array([0.84, 1.2, rng.uniform(0.02, 2.0)])                        # the model's cross-section
        u = rng.normal(size=3)
        u[2] *= 0.3                                                                  # elevations as in the system
        u /= np.linalg.norm(u)
        r = rng.uniform(95, 330)
        got = r3.column_solid_angle_fraction(torch.tensor(u[0]), torch.tensor(u[1]), torch.tensor(r), dims[0],
                                             dims[1], dims[2]) * 4 * math.pi
        # projected area over the centre's distance: each visible face is up to half a depth (0.6 mm)
        # nearer, so the formula is off by up to about (0.6 / 95) x obliquity, 0.1% to 0.4% here
        assert float(got) == pytest.approx(_solid_angle_numeric(u * r, dims), rel=5e-3)


def test_pinhole_projects_a_point_through_the_aperture(scanner):
    """A point at (0, 0.3, z0) seen by crystal 0 (ring I, about 133 mm out) through the aperture at
    (35, 0, 0): the ray through the hole centre lands at z' = z0 (1 - 133/35) = -2.8 z0, so z0 = +1 mm
    peaks in the bin [-4, -2] mm (bin 3) and z0 = -1 mm in bin 6, and the two profiles mirror."""
    (plate_v, cryst_v, plate_e, cryst_e), holes, radius, _ = scanner
    corners = torch.tensor([[[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]]])
    pl, cr = reduced_edges_2d_local(0, 0, corners, plate_v, plate_e, cryst_v, cryst_e)
    v = r3.ppdf_3d_local(torch.tensor([[0.0, 0.3]]), torch.tensor([1.0, -1.0]), cryst_v[0], pl, cr, holes, radius,
                         R_SHELL)[0]                                                   # (z0, bin)
    assert int(v[0].argmax()) == 3 and int(v[1].argmax()) == 6
    torch.testing.assert_close(v[0], v[1].flip(0), rtol=1e-9, atol=0)
    assert float(v[0, 3]) > 20 * float(v[0, 8])                                       # the far bins see the wall


def test_crystal_ppdf_runs_end_to_end(scanner):
    geom, holes, radius, _ = scanner
    fov = fov_tensor_dict((10, 10), (10, 10), (0.0, 0.0), (5, 5))
    z = torch.tensor([-2.0, 0.0, 2.0])
    p = r3.ppdf_3d_crystal(0, geom, fov, z, holes, radius, R_SHELL)
    assert p.shape == (r3.N_DOI, 3 * 100) and torch.isfinite(p).all() and (p >= 0).all() and p.max() > 0


def test_axial_quadrature_converges(scanner):
    """Default nodes (2 coarse, 32 fine in the bins the hole window overlaps) against a converged reference
    (8, 256): every bin within 1% of the crystal's largest value, in each ring."""
    (plate_v, cryst_v, plate_e, cryst_e), holes, radius, _ = scanner
    corners = torch.tensor([[[-5.0, -5.0], [5.0, -5.0], [5.0, 5.0], [-5.0, 5.0]]])
    pa = torch.tensor([[0.0, 0.0], [2.1, -1.3], [-3.0, 2.5]])
    z = torch.tensor([-2.9, -0.7, 1.5, 2.9])
    for c in CRYSTALS:
        pl, cr = reduced_edges_2d_local(0, c, corners, plate_v, plate_e, cryst_v, cryst_e)
        got = r3.ppdf_3d_local(pa, z, cryst_v[c], pl, cr, holes, radius, R_SHELL)
        ref = r3.ppdf_3d_local(pa, z, cryst_v[c], pl, cr, holes, radius, R_SHELL, n_coarse=8, n_fine=256)
        assert ref.max() > 0
        assert float((got - ref).abs().max() / ref.max()) < 0.01
