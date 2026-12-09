"""3D PPDFs of the small-animal SC-SPECT system, built on the 2D ray tracer.

Geometry (Zhang et al., TMI 2026, Sec. II-A): one axial ring of crystals 20 mm long, each read
out in 10 axial (DOI) bins of 2 mm; the tungsten ring's apertures are circular holes, all in the
central transverse plane (z = 0); FOV 10 mm (diameter) x 6 mm (length).

Every object except the apertures is uniform along z over the range a ray can reach: rays run
from voxels with |z| <= 3 mm to crystals within |z| <= 10 mm, so every point of a ray lies inside
the axial extent of the crystals and of the tungsten ring. The path of a 3D ray through a crystal
is therefore the path of its xy projection, which is the 2D ray, times sec(elevation) = |D|/|D_xy|.
The 2D lengths come from the 2D ray tracer's own functions; the solid angle, the path through the
holes and the integration along z are new:

  a_(i,b),j = integral over z' in axial bin b, summed over the in-plane sub-elements k of crystal i, of
      dOmega_k / 4pi * exp(-mu_W l_W - mu_G (l_other + l_pre)) * (1 - exp(-mu_G l_target))

dOmega_k = (|u_t| h_r + |u_r| w_t) dz' / R^2: the side faces of the crystal column between z' and
z' + dz' projected on the plane normal to the ray, as the 2D model's angular span is the projected
width over the distance. A crystal is one continuous bar, so slicing it along z adds no faces, and
no ray from the FOV enters through its end faces (it would have to come from |z| > 10 mm). Rays go
from voxel centres to points on the line through each sub-element's centroid, as in 2D.

Along z' the integrand is smooth except where a ray meets the hole plane (z = 0 at the wall): a
0.4 mm hole in a 2.5 mm wall passes a narrow window of z' that shrinks for steep rays. Each 2 mm
bin is therefore split where that window (any ray reaching |z| <= hole radius somewhere in the wall)
starts and ends, with n_fine midpoints inside the window and n_coarse in each part outside.

Tungsten: "pinhole", the built system (the wall shell minus a radial cylinder of the layout's hole
radius through each aperture centre), or "slit", the 2D plates extended along z (the 2D model's own
geometry, for checking this code against it).
"""
import math

import torch
from torch import Tensor

from ._raytracer_2d._local_functions import (
    line_segments_t,
    rays_2d_batch,
    rays_edges_t_subdivisions,
    rays_intersection_lengths,
    reduced_edges_2d_local,
    sfov_properties,
    subdivision_grid_rectangle,
    subdivision_vertices_rectangle,
)
from .geometry_2d import polygon_edges_from_vertices_2d_batch, polygon_to_points_angular_span_2d_batch

MU_TUNGSTEN, MU_GAGG = 3.5, 0.5        # /mm at 140 keV, as the 2D model (arg_ppdf_t8.py)
CRYSTAL_SUBS = (1, 5)                   # tangential x radial sub-elements, as the 2D model
SCINT_AXIAL_MM, N_DOI = 20.0, 10        # SAI paper: 20 mm crystals, 10 axial bins of 2 mm
F64 = torch.float64


def inplane_lengths(pa: Tensor, crystal_vertices: Tensor, plate_edges: Tensor, crystal_edges: Tensor,
                    crystal_subs=CRYSTAL_SUBS) -> dict:
    """Path lengths of the 2D rays from pixels `pa` (P, 2) to the centroids of one crystal's
    sub-elements, computed exactly as ppdf_2d_local computes them: through the plates and the
    other crystals (per object, (P, S, n)), through the crystal's own sub-elements before the
    target (P, S), and through the target (extended ray, (P, S))."""
    sub_v = subdivision_vertices_rectangle(crystal_vertices, subdivision_grid_rectangle(crystal_subs))
    sub_e = polygon_edges_from_vertices_2d_batch(sub_v)
    pb = sub_v.mean(dim=1)
    n_pix, n_sub = pa.shape[0], pb.shape[0]
    rays = rays_2d_batch(pa, pb)
    flat = rays.view(-1, 2, 2)
    plates = rays_intersection_lengths(rays, line_segments_t(flat, plate_edges.view(-1, 2, 2)))
    crystals = rays_intersection_lengths(rays, line_segments_t(flat, crystal_edges.view(-1, 2, 2)))
    pb_ext = 2 * pb.unsqueeze(0).expand(n_pix, -1, -1) - pa.unsqueeze(1).expand(-1, n_sub, -1)
    rays_ext = torch.stack((pa.unsqueeze(1).expand(-1, n_sub, -1), pb_ext), dim=2)
    target = rays_intersection_lengths(rays_ext, rays_edges_t_subdivisions(rays_ext, sub_e)).view(n_pix, n_sub)
    l_all = rays_intersection_lengths(rays, line_segments_t(flat, sub_e.view(-1, 2, 2))).view(n_pix, n_sub, n_sub)
    d = torch.arange(n_sub)
    return dict(sub_vertices=sub_v, centroids=pb, plates=plates.view(n_pix, n_sub, -1),
                crystals=crystals.view(n_pix, n_sub, -1), self=l_all.sum(dim=2) - l_all[:, d, d], target=target)


def ppdf_2d_from_lengths(lengths: dict, pa: Tensor, mu=(MU_TUNGSTEN, MU_GAGG)) -> Tensor:
    """The 2D PPDF of ppdf_2d_local, rebuilt from inplane_lengths (the check that they are its lengths)."""
    ang = polygon_to_points_angular_span_2d_batch(lengths["sub_vertices"], pa) / (2 * math.pi)
    return ((-(lengths["plates"] * mu[0]).sum(2) - (lengths["crystals"] * mu[1]).sum(2) - lengths["self"] * mu[1]).exp()
            * (1 - (-lengths["target"] * mu[1]).exp()) * ang).sum(dim=1)


def column_solid_angle_fraction(u_t, u_r, r, w_t: float, h_r: float, dz):
    """Omega / 4pi of a slice dz long of a crystal column (w_t x h_r cross-section) at distance r,
    seen along direction cosines (u_t, u_r) in its own frame: its side faces projected on the
    plane normal to the ray, over r^2. Taking r to the centre rather than to each visible face costs
    0.1% to 0.4% at the system's distances (95 mm and more), the same order as 2D's centroid ray."""
    return (u_t.abs() * h_r + u_r.abs() * w_t) * dz / (4 * math.pi * r ** 2)


def _circle_exit(pa: Tensor, dxy: Tensor, r: float) -> Tensor:
    """Parameter t at which the ray pa + t dxy leaves the circle of radius r about the axis (pa inside)."""
    a = (dxy ** 2).sum(-1)
    b = 2 * (pa.unsqueeze(1) * dxy).sum(-1)
    c = (pa ** 2).sum(-1).unsqueeze(1) - r ** 2
    return (-b + (b ** 2 - 4 * a * c).sqrt()) / (2 * a)


def tungsten_pinhole(pa: Tensor, dxy: Tensor, z_vox: Tensor, dz: Tensor, holes: Tensor, hole_radius: float,
                     r_shell: tuple, n_near: int = 3) -> Tensor:
    """Path in tungsten of the rays from voxels (pa (P, 2), z_vox (Z,)) along (dxy (P, S, 2), dz (P, S, Z, K)):
    the path through the wall shell r_shell[0] < r_xy < r_shell[1], minus the path inside the holes,
    radial cylinders of radius hole_radius through the hole centres `holes` (A, 2) at z = 0. Only the
    n_near holes nearest the ray's mid-wall crossing can be reached (rays from the FOV cross the 2.5 mm
    wall within 0.4 mm of where they enter it, and holes are at least 0.8 mm apart). Returns (P, S, Z, K)."""
    t_in, t_out = (_circle_exit(pa, dxy, r) for r in r_shell)                          # (P, S)
    xm = pa.unsqueeze(1) + _circle_exit(pa, dxy, sum(r_shell) / 2).unsqueeze(-1) * dxy  # mid-wall crossing
    phi_a = torch.atan2(holes[:, 1], holes[:, 0]).to(F64)
    dphi = torch.remainder(phi_a.view(1, 1, -1) - torch.atan2(xm[..., 1], xm[..., 0]).unsqueeze(-1) + math.pi,
                           2 * math.pi) - math.pi
    ang = phi_a[dphi.abs().topk(n_near, dim=-1, largest=False).indices]                  # (P, S, H)
    ax = torch.stack((ang.cos(), ang.sin()), dim=-1)                                    # hole axis directions
    da = (dxy.unsqueeze(2) * ax).sum(-1)                                                # (P, S, H)
    va = (pa.view(-1, 1, 1, 2) * ax).sum(-1)
    vd = (pa.unsqueeze(1) * dxy).sum(-1)                                                # (P, S)
    z = z_vox.view(1, 1, 1, -1, 1)
    dzz = dz.unsqueeze(2)                                                               # (P, S, 1, Z, K)
    # squared distance from the hole axis minus radius^2 along the ray: a t^2 + b t + c
    a = (((dxy ** 2).sum(-1).unsqueeze(-1) - da ** 2)[..., None, None] + dzz ** 2).clamp(min=1e-12)
    b = 2 * ((vd.unsqueeze(-1) - va * da)[..., None, None] + z * dzz)
    c = (((pa ** 2).sum(-1).view(-1, 1, 1) - va ** 2)[..., None, None] + z ** 2) - hole_radius ** 2
    disc = b ** 2 - 4 * a * c
    sq = disc.clamp(min=0).sqrt()
    lo = torch.maximum((-b - sq) / (2 * a), t_in[..., None, None, None])
    hi = torch.minimum((-b + sq) / (2 * a), t_out[..., None, None, None])
    in_holes = ((hi - lo).clamp(min=0) * (disc > 0)).sum(dim=2)                         # (P, S, Z, K), in t
    length = ((dxy ** 2).sum(-1)[..., None, None] + dz ** 2).sqrt()                     # |D|
    return ((t_out - t_in)[..., None, None] - in_holes) * length


def axial_nodes(z_vox: Tensor, t_in: Tensor, t_out: Tensor, hole_radius: float, n_coarse: int, n_fine: int,
                length: float = SCINT_AXIAL_MM, n_doi: int = N_DOI):
    """Integration nodes, weights and axial bin indices in z' (each (P, S, Z, K)).
    Each bin [b_lo, b_hi] is split at the window [lo, hi] of z' whose rays reach |z| <= hole_radius at
    some point of the wall (t_in <= t <= t_out along the ray): n_coarse midpoints in each part outside
    it, and n_fine inside it. Fine nodes go only to the bins the window overlaps (1 to 4 of the 10),
    up to the most any (pixel, sub-element, plane) of the batch needs."""
    z = z_vox.view(1, 1, -1)
    ti, to = t_in.unsqueeze(-1), t_out.unsqueeze(-1)                                    # (P, S, 1)
    lo = z + torch.minimum((-hole_radius - z) / ti, (-hole_radius - z) / to)            # (P, S, Z)
    hi = z + torch.maximum((hole_radius - z) / ti, (hole_radius - z) / to)
    bw = length / n_doi
    edges = -length / 2 + torch.arange(n_doi + 1, dtype=F64) * bw
    b_lo, b_hi = edges[:-1], edges[1:]                                                  # (B,)
    w_lo = torch.minimum(torch.maximum(lo.unsqueeze(-1), b_lo), b_hi)                   # (P, S, Z, B)
    w_hi = torch.minimum(torch.maximum(hi.unsqueeze(-1), w_lo), b_hi)
    first, last = (((x + length / 2) / bw).floor().clamp(0, n_doi - 1).long() for x in (lo, hi))
    slots = first.unsqueeze(-1) + torch.arange(int((last - first).max()) + 1)          # (P, S, Z, M)
    inside = slots <= last.unsqueeze(-1)
    slots = slots.clamp(max=n_doi - 1)
    f_lo = w_lo.gather(-1, slots)
    f_hi = torch.where(inside, w_hi.gather(-1, slots), f_lo)                             # empty past `last`
    every = torch.arange(n_doi).expand_as(w_lo)
    nodes, weights, bins = [], [], []
    for a, b, idx, n in ((b_lo.expand_as(w_lo), w_lo, every, n_coarse), (f_lo, f_hi, slots, n_fine),
                         (w_hi, b_hi.expand_as(w_hi), every, n_coarse)):
        frac = (torch.arange(n, dtype=F64) + 0.5) / n
        nodes.append((a.unsqueeze(-1) + (b - a).unsqueeze(-1) * frac).flatten(-2))
        weights.append(((b - a) / n).unsqueeze(-1).expand(*a.shape, n).flatten(-2))
        bins.append(idx.unsqueeze(-1).expand(*a.shape, n).flatten(-2))
    return torch.cat(nodes, dim=-1), torch.cat(weights, dim=-1), torch.cat(bins, dim=-1)


def ppdf_3d_nodes(lengths: dict, pa: Tensor, z_vox: Tensor, zp: Tensor, w: Tensor, crystal_vertices: Tensor,
                  holes: Tensor, hole_radius: float, r_shell: tuple, mode: str, mu=(MU_TUNGSTEN, MU_GAGG),
                  crystal_subs=CRYSTAL_SUBS) -> Tensor:
    """The integrand times its weight at nodes zp (P, S, Z, K) of weight w (same shape): (P, S, Z, K)."""
    pa = pa.to(F64)
    dxy = lengths["centroids"].to(F64).unsqueeze(0) - pa.unsqueeze(1)                   # (P, S, 2)
    rho = dxy.norm(dim=2)
    v = crystal_vertices.to(F64)
    e_t, e_r = v[1] - v[0], v[3] - v[0]
    w_t, h_r = float(e_t.norm()) / crystal_subs[0], float(e_r.norm()) / crystal_subs[1]
    dz = zp - z_vox.to(F64).view(1, 1, -1, 1)                                           # (P, S, Z, K)
    r = (rho[..., None, None] ** 2 + dz ** 2).sqrt()
    cos_el = rho[..., None, None] / r
    u_t = ((dxy @ (e_t / e_t.norm())).abs() / rho)[..., None, None] * cos_el
    u_r = ((dxy @ (e_r / e_r.norm())).abs() / rho)[..., None, None] * cos_el
    omega = column_solid_angle_fraction(u_t, u_r, r, w_t, h_r, w)
    gagg = mu[1] * (lengths["crystals"].sum(2) + lengths["self"]).to(F64)[..., None, None] / cos_el
    target = 1 - (-mu[1] * lengths["target"].to(F64)[..., None, None] / cos_el).exp()
    if mode == "slit":
        l_w = lengths["plates"].sum(2).to(F64)[..., None, None] / cos_el
    elif mode == "pinhole":
        l_w = tungsten_pinhole(pa, dxy, z_vox.to(F64), dz, holes, hole_radius, r_shell)
    else:
        raise ValueError(f"mode {mode!r}: 'pinhole' or 'slit'")
    return omega * (-mu[0] * l_w - gagg).exp() * target


def ppdf_3d_local(pa: Tensor, z_vox: Tensor, crystal_vertices: Tensor, plate_edges: Tensor, crystal_edges: Tensor,
                  holes: Tensor, hole_radius: float, r_shell: tuple, mode: str = "pinhole", n_coarse: int = 2,
                  n_fine: int = 32, mu=(MU_TUNGSTEN, MU_GAGG), crystal_subs=CRYSTAL_SUBS) -> Tensor:
    """3D PPDF of one crystal for pixels pa (P, 2) on voxel planes z_vox (Z,), in its N_DOI axial bins:
    (P, Z, N_DOI). plate_edges and crystal_edges: as reduced_edges_2d_local returns them."""
    lengths = inplane_lengths(pa, crystal_vertices, plate_edges, crystal_edges, crystal_subs)
    pa64 = pa.to(F64)
    dxy = lengths["centroids"].to(F64).unsqueeze(0) - pa64.unsqueeze(1)
    t_in, t_out = (_circle_exit(pa64, dxy, r) for r in r_shell)
    zp, w, bins = axial_nodes(z_vox.to(F64), t_in, t_out, hole_radius, n_coarse, n_fine)
    val = ppdf_3d_nodes(lengths, pa, z_vox, zp, w, crystal_vertices, holes, hole_radius, r_shell, mode, mu,
                        crystal_subs)                                                     # (P, S, Z, K)
    out = torch.zeros(*val.shape[:3], N_DOI, dtype=val.dtype).scatter_add_(-1, bins, val)
    return out.sum(dim=1)


def ppdf_3d_crystal(crystal_idx: int, geometry: tuple, fov_dict: dict, z_vox: Tensor, holes: Tensor,
                    hole_radius: float, r_shell: tuple, mode: str = "pinhole", n_coarse: int = 2,
                    n_fine: int = 32, z_chunk: int = 10) -> Tensor:
    """3D PPDF of crystal crystal_idx in its N_DOI axial bins: (N_DOI, Z * n_pixels), voxel index
    z * n_pixels + pixel, pixels indexed as in 2D (ix * ny + iy). geometry: the four tensors of
    load_scanner_geometry_from_layout. The FOV is processed by sub-FOV, as in 2D, with the same culling
    of plates and crystals (a 3D ray's xy projection is the 2D ray, so the 2D culling holds)."""
    plate_v, cryst_v, plate_e, cryst_e = geometry
    ids, pix, corners = sfov_properties(fov_dict)
    ny, n_pix = int(fov_dict["n pixels"][1]), int(fov_dict["n pixels"].prod())
    out = torch.zeros(N_DOI, len(z_vox), n_pix, dtype=torch.float32)
    for s in range(ids.shape[0]):
        pl, cr = reduced_edges_2d_local(s, crystal_idx, corners, plate_v, plate_e, cryst_v, cryst_e)
        v = torch.cat([ppdf_3d_local(pix[s], z_vox[i:i + z_chunk], cryst_v[crystal_idx], pl, cr, holes, hole_radius,
                                     r_shell, mode, n_coarse, n_fine)
                       for i in range(0, len(z_vox), z_chunk)], dim=1)                  # (P, Z, N_DOI)
        out[:, :, ids[s, :, 0] * ny + ids[s, :, 1]] = v.permute(2, 1, 0).float()
    return out.view(N_DOI, -1)
