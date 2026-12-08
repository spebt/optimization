import os
import math
import random
import argparse
import torch
from typing import List, Tuple, Dict
from torch import save as torch_save, Tensor

# --- project helpers ---
# helper.py provides:
# - generate_md5_from_tensors: creates a unique hash for geometry identification
# - plot_polygons_from_vertices_2d_mpl: draws (N,4,2) polygons on a Matplotlib axis
# - positions_parameters: creates motion poses (rotation + translation grid)
# - transform_to_positions_2d_batch: applies each pose transform to a batch of 2D points
# - OutDataDict: type alias for the output dictionary format
try:
    from helper import (
        generate_md5_from_tensors,          # hash id unique to geometry
        plot_polygons_from_vertices_2d_mpl, # draws (N,4,2) polygons on matplotlib axis
        positions_parameters,               # motion poses
        transform_to_positions_2d_batch,    # transforms points by poses
        OutDataDict,
    )
except ImportError as e:
    print(f"Error importing from helper.py: {e}")
    raise  # if helper.py can't be imported, script stops


# -------------------------------
# Geometry builders
# -------------------------------

def build_sc_spect_detector_rings(
    ring_inner_diameters_mm: List[float],
    detectors_per_ring: List[int],
    scint_tangential_mm: float = 0.84,      # width around the ring (tangential width)
    intra_cell_gap_mm: float = 0.84,        # air gap between the pair of crystals in the same cell
    scint_radial_thickness_mm: float = 6.0, # thickness in radial direction (toward/away from center)
    dtype=torch.float32,
    device: str = "cpu",
) -> Tuple[Tensor, Dict]:
    """
    Create (N,4,2) rectangles for each scintillator on 4 concentric rings.

    Output:
      - base_detector_units: shape (N,4,2)
        N = total scintillators (expected 3360)
        4 vertices per rectangle
        2 coordinates per vertex (x,y)

    Enforces non-overlap by checking:
      arc_per_cell >= (2*W + gap)
      because each cell has 2 crystals placed tangentially with a gap.
    """
    assert len(ring_inner_diameters_mm) == 4
    assert len(detectors_per_ring) == 4

    W = scint_tangential_mm
    H = scint_radial_thickness_mm
    gap = intra_cell_gap_mm

    # each "cell" contains 2 crystals (left/right tangentially)
    # their centers are separated by:
    pair_sep = W + gap
    half_pair = pair_sep / 2.0

    polys: List[Tensor] = []   # collects all crystal rectangles (each as (4,2))
    stats: List[Dict] = []     # per-ring diagnostic info

    for ring_idx, (inner_d, n_scint) in enumerate(zip(ring_inner_diameters_mm, detectors_per_ring)):
        n_cells = int(n_scint) // 2  # 2 crystals per cell
        r_in = inner_d / 2.0
        r_c = r_in + H / 2.0         # radius of rectangle centers
        dtheta = 2.0 * math.pi / n_cells
        arc_per_cell = r_c * dtheta

        required_span = 2 * W + gap
        clearance = arc_per_cell - required_span
        if clearance <= 0:
            raise ValueError(
                f"Ring {ring_idx+1}: overlap (arc/cell={arc_per_cell:.3f} < {required_span:.3f} mm)"
            )

        stats.append({
            "ring": ring_idx + 1,
            "inner_diameter_mm": inner_d,
            "n_scintillators": n_scint,
            "n_cells": n_cells,
            "radius_center_mm": r_c,
            "arc_per_cell_mm": arc_per_cell,
            "required_span_mm": required_span,
            "clearance_mm": clearance
        })

        for i in range(n_cells):
            th = i * dtheta

            # unit vectors at angle th:
            # r_hat points outward (radial)
            # t_hat points tangentially (perpendicular to r_hat)
            t_hat = torch.tensor([-math.sin(th), math.cos(th)], dtype=dtype, device=device)
            r_hat = torch.tensor([ math.cos(th), math.sin(th)], dtype=dtype, device=device)

            # center of the cell before splitting into 2 crystals
            slot_center = r_hat * r_c

            # place two crystals per cell at +/- half_pair along tangential direction
            for sgn in (-1.0, 1.0):
                c = slot_center + (sgn * half_pair) * t_hat

                # rectangle vertices (W tangential, H radial)
                v1 = c + (W/2.0)*t_hat + (H/2.0)*r_hat
                v2 = c - (W/2.0)*t_hat + (H/2.0)*r_hat
                v3 = c - (W/2.0)*t_hat - (H/2.0)*r_hat
                v4 = c + (W/2.0)*t_hat - (H/2.0)*r_hat

                polys.append(torch.stack([v1, v2, v3, v4], dim=0))

    base_detector_units = (
        torch.stack(polys, dim=0)
        if polys else torch.zeros((0, 4, 2), dtype=dtype, device=device)
    )

    return base_detector_units, {"rings": stats, "total_scintillators": base_detector_units.shape[0]}


def sample_apertures_uniform_ring(
    n: int,
    r_in: float,           # inner radius of metal ring (mm)
    thickness: float,      # ring thickness (mm)
    d_min: float,          # min center spacing (mm) (diagnostic check only)
    r_ap: float,           # aperture radius (mm)
    seed: int | None = None
) -> Tensor:
    """
    Place apertures evenly around the ring at the mid-thickness radius.

    Output:
      - centers_tensor: (n,2) with (x,y) aperture centers
    """
    if seed is not None:
        random.seed(seed)  # kept for reproducibility (even though placement is deterministic here)

    r_center = r_in + thickness / 2.0
    angles = [2.0 * math.pi * i / n for i in range(n)]

    centers: List[Tuple[float, float]] = []
    for a in angles:
        centers.append((r_center * math.cos(a), r_center * math.sin(a)))

    centers_tensor = torch.tensor(centers, dtype=torch.float32)

    # diagnostic: chord spacing between adjacent apertures
    if n > 1:
        chord = 2.0 * r_center * math.sin(math.pi / n)
        if chord < d_min:
            print(
                f"[warn] even-angle spacing chord={chord:.3f} mm < d_min={d_min:.3f} mm "
                f"(n={n}, r_center={r_center:.3f} mm)"
            )

    return centers_tensor


# -------------------------------
# Main (SC-SPECT: detectors fixed, collimator can rotate)
# -------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate SC-SPECT scanner geometry")
    parser.add_argument("--aperture_diam", type=float, default=0.4,
                        help="Aperture diameter in mm (default: 0.4)")
    parser.add_argument("--n_apertures", type=int, default=180,
                        help="Number of apertures on HR ring (default: 180)")
    parser.add_argument("--scint_radial_mm", type=float, default=6.0,
                        help="Scintillator radial thickness in mm (default: 6.0)")
    parser.add_argument("--ring_thickness", type=float, default=2.5,
                        help="HR collimator ring thickness in mm (default: 2.5)")
    parser.add_argument("--n_det_ring1", type=int, default=480,
                        help="Number of crystals on detector ring 1 (default: 480, must be even)")
    parser.add_argument("--n_det_ring2", type=int, default=720,
                        help="Number of crystals on detector ring 2 (default: 720, must be even)")
    parser.add_argument("--d2_inner", type=float, default=390.0,
                        help="Inner diameter of detector ring 2 in mm (default: 390.0)")
    parser.add_argument("--d3_inner", type=float, default=520.0,
                        help="Inner diameter of detector ring 3 in mm (default: 520.0)")
    # Hardware held fixed until the Nov 2026 screen; the defaults reproduce the built
    # system's rings and collimator, so existing invocations are unaffected.
    parser.add_argument("--n_det_ring3", type=int, default=960, help="Crystals on ring 3 (even)")
    parser.add_argument("--n_det_ring4", type=int, default=1200, help="Crystals on ring 4 (even)")
    parser.add_argument("--d1_inner", type=float, default=260.0, help="Inner diameter of ring 1 (mm)")
    parser.add_argument("--d4_inner", type=float, default=650.0, help="Inner diameter of ring 4 (mm)")
    parser.add_argument("--coll_inner_diam", type=float, default=67.5,
                        help="Inner diameter of the tungsten collimator ring (mm)")
    parser.add_argument("--aperture_placement", choices=["uniform", "random"], default="uniform",
                        help="uniform: evenly spaced; random: uniformly random with at least 0.8 mm between "
                             "centres, as in the built system")
    parser.add_argument("--aperture_seed", type=int, default=int(os.getenv("HR_APERTURE_SEED", "2025")),
                        help="Seed for random placement")
    parser.add_argument("--output_dir", type=str, default=None,
                        help="Output directory for .tensor file (default: current dir)")
    cli_args = parser.parse_args()

    # ===== HR ring parameters =====
    RING_INNER_DIAM_MM = cli_args.coll_inner_diam
    RING_THICKNESS_MM  = cli_args.ring_thickness
    APERTURE_DIAM_MM   = cli_args.aperture_diam
    MIN_SPACING_MM     = 0.8
    APERTURE_COUNT     = cli_args.n_apertures
    FOV_DIAMETER_MM    = 10.0

    SEED = int(os.getenv("HR_APERTURE_SEED", "2025"))

    # ===== Detector ring parameters =====
    # Rings 1 and 4 are fixed; rings 2 and 3 are MOBO design variables. Defaults
    # reproduce the original fixed [260, 390, 520, 650] layout exactly, so
    # existing invocations are unaffected.
    D1_INNER_MM = cli_args.d1_inner
    D4_INNER_MM = cli_args.d4_inner
    MIN_RING_GAP_MM = 10.0   # RY, Jul 2026: 10 mm covers mounting and cooling
    RING_INNER_DIAMS_MM = [D1_INNER_MM, cli_args.d2_inner, cli_args.d3_inner, D4_INNER_MM]

    # Rings must not interpenetrate, and must leave clearance for mounting and
    # cooling. This compares RADIAL SPANS, not inner diameters: a ring occupies
    # r_in .. r_in + scint_radial_mm, so a 10 mm difference in diameter is only
    # 5 mm of radius and leaves a 6 mm deep crystal overlapping its neighbour by
    # 1 mm. An earlier version of this check compared diameters and happily
    # produced overlapping scanners; the per-ring check further down would not
    # have caught it either, since that one tests tangential packing within a
    # ring rather than radial separation between rings.
    _h = cli_args.scint_radial_mm   # SCINT_RADIAL_MM is not bound until later
    _radial = [(d / 2.0, d / 2.0 + _h) for d in RING_INNER_DIAMS_MM]
    for i in range(len(_radial) - 1):
        clearance = _radial[i + 1][0] - _radial[i][1]
        if clearance < MIN_RING_GAP_MM:
            raise ValueError(
                f"Ring {i + 1} and ring {i + 2} have {clearance:.1f} mm radial "
                f"clearance (need {MIN_RING_GAP_MM:.0f} mm). Ring {i + 1} spans "
                f"r={_radial[i][0]:.1f}-{_radial[i][1]:.1f} mm, ring {i + 2} "
                f"starts at r={_radial[i + 1][0]:.1f} mm."
                + (" The rings physically overlap." if clearance < 0 else "")
            )

    N_DET_RING1 = cli_args.n_det_ring1
    N_DET_RING2 = cli_args.n_det_ring2
    if N_DET_RING1 % 2 != 0:
        raise ValueError(f"--n_det_ring1 must be even (got {N_DET_RING1}), each cell has 2 crystals")
    if N_DET_RING2 % 2 != 0:
        raise ValueError(f"--n_det_ring2 must be even (got {N_DET_RING2}), each cell has 2 crystals")
    for _k, _n in ((3, cli_args.n_det_ring3), (4, cli_args.n_det_ring4)):
        if _n % 2 != 0:
            raise ValueError(f"--n_det_ring{_k} must be even (got {_n}), each cell has 2 crystals")
    DETS_PER_RING       = [N_DET_RING1, N_DET_RING2, cli_args.n_det_ring3, cli_args.n_det_ring4]
    SCINT_TANGENT_MM    = 0.84
    SCINT_RADIAL_MM     = cli_args.scint_radial_mm
    INTRA_GAP_MM        = 0.84
    SCINT_AXIAL_MM      = 20.0

    print("Generating SC-SPECT base geometry")

    # --- 1) Build detector rectangles (fixed across poses) ---
    base_detector_units, geom_stats = build_sc_spect_detector_rings(
        ring_inner_diameters_mm=RING_INNER_DIAMS_MM,
        detectors_per_ring=DETS_PER_RING,
        scint_tangential_mm=SCINT_TANGENT_MM,
        intra_cell_gap_mm=INTRA_GAP_MM,
        scint_radial_thickness_mm=SCINT_RADIAL_MM,
        dtype=torch.float32,
        device="cpu",
    )

    print("\n=== Detector geometry summary ===")
    for rs in geom_stats["rings"]:
        print(
            f"Ring {rs['ring']}: inner Ø {rs['inner_diameter_mm']} mm | R_center={rs['radius_center_mm']:.2f} mm | "
            f"cells={rs['n_cells']} | scint={rs['n_scintillators']} | "
            f"arc/cell={rs['arc_per_cell_mm']:.3f} mm | clearance={rs['clearance_mm']:.3f} mm"
        )
    print(f"Total scintillators: {geom_stats['total_scintillators']} (expected 3360)")

    # --- 2) Build analytic aperture centers (base, before motion) ---
    r_in = RING_INNER_DIAM_MM / 2.0
    r_out = r_in + RING_THICKNESS_MM
    r_ap = APERTURE_DIAM_MM / 2.0

    base_aperture_centers = sample_apertures_uniform_ring(
        n=APERTURE_COUNT,
        r_in=r_in,
        thickness=RING_THICKNESS_MM,
        d_min=MIN_SPACING_MM,
        r_ap=r_ap,
        seed=SEED
    )  # (180,2)

    # --- 2b) Build tungsten plate segments (the actual attenuating geometry for raytracer) ---
    r_center_ap = r_in + RING_THICKNESS_MM / 2.0
    dtheta_cell = 2.0 * math.pi / APERTURE_COUNT
    dtheta_open = APERTURE_DIAM_MM / r_center_ap  # approximate angular opening for 0.4mm arc length

    if dtheta_open >= dtheta_cell:
        raise ValueError(
            f"Aperture angular width ({dtheta_open:.4f} rad) "
            f"is not smaller than cell width ({dtheta_cell:.4f} rad)."
        )

    plate_segments_list: List[Tensor] = []

    def make_wedge_quad(r_in_val: float, r_out_val: float, th1: float, th2: float) -> Tensor:
        """
        Create a quadrilateral approximating a ring sector between angles th1 and th2.
        Vertex order: inner-th1, outer-th1, outer-th2, inner-th2.
        """
        v1 = torch.tensor([r_in_val * math.cos(th1), r_in_val * math.sin(th1)], dtype=torch.float32)
        v2 = torch.tensor([r_out_val * math.cos(th1), r_out_val * math.sin(th1)], dtype=torch.float32)
        v3 = torch.tensor([r_out_val * math.cos(th2), r_out_val * math.sin(th2)], dtype=torch.float32)
        v4 = torch.tensor([r_in_val * math.cos(th2), r_in_val * math.sin(th2)], dtype=torch.float32)
        return torch.stack([v1, v2, v3, v4], dim=0)

    # Aperture angles: evenly spaced (the original path, kept bit for bit), or random with
    # each wall then running from the opening to the midpoint with its neighbour.
    th_centers = [i * dtheta_cell for i in range(APERTURE_COUNT)]
    if cli_args.aperture_placement == "random":
        rng = random.Random(cli_args.aperture_seed)
        # 0.8 mm between centres, as in the built system: the chord (what the check below measures),
        # not the arc, plus 1 um so float32 rounding cannot fail a gap drawn at the minimum
        min_ang = 2.0 * math.asin((MIN_SPACING_MM + 1e-3) / (2.0 * r_center_ap))
        free = 2.0 * math.pi - APERTURE_COUNT * min_ang
        if free <= 0:
            raise ValueError(f"{APERTURE_COUNT} apertures do not fit {MIN_SPACING_MM} mm apart")
        e = [rng.expovariate(1.0) for _ in range(APERTURE_COUNT)]   # uniform over valid spacings
        th = rng.uniform(0.0, 2.0 * math.pi)
        th_centers = []
        for g in e:
            th_centers.append(th)
            th += min_ang + free * g / sum(e)
        gaps = [(th_centers[(i + 1) % APERTURE_COUNT] - th_centers[i]) % (2.0 * math.pi)
                for i in range(APERTURE_COUNT)]
        if min(gaps) < min_ang or min(gaps) <= dtheta_open:
            raise ValueError(f"apertures {min(gaps) * r_center_ap:.3f} mm apart (need {MIN_SPACING_MM} mm "
                             f"and more than the {APERTURE_DIAM_MM} mm opening)")
        base_aperture_centers = torch.tensor(
            [(r_center_ap * math.cos(t), r_center_ap * math.sin(t)) for t in th_centers], dtype=torch.float32)
        print(f"Aperture placement: random (seed {cli_args.aperture_seed}); centre gaps "
              f"{min(gaps) * r_center_ap:.3f} to {max(gaps) * r_center_ap:.3f} mm")

    # for each cell: make left wall and right wall around the aperture opening
    for i in range(APERTURE_COUNT):
        th_center = th_centers[i]

        if cli_args.aperture_placement == "uniform":
            th_left_mid  = th_center - 0.5 * dtheta_cell
            th_right_mid = th_center + 0.5 * dtheta_cell
        else:
            gap_l = (th_center - th_centers[i - 1]) % (2.0 * math.pi)
            gap_r = (th_centers[(i + 1) % APERTURE_COUNT] - th_center) % (2.0 * math.pi)
            th_left_mid, th_right_mid = th_center - 0.5 * gap_l, th_center + 0.5 * gap_r

        th_open_left  = th_center - 0.5 * dtheta_open
        th_open_right = th_center + 0.5 * dtheta_open

        plate_segments_list.append(make_wedge_quad(r_in, r_out, th_left_mid,  th_open_left))
        plate_segments_list.append(make_wedge_quad(r_in, r_out, th_open_right, th_right_mid))

    plate_segments = torch.stack(plate_segments_list, dim=0)  # (360,4,2)
    print(f"Created {plate_segments.shape[0]} tungsten plate segments "
          f"({plate_segments.shape[0]//2} cells with 2 walls each).")

    # --- 3) MD5 over detectors + analytic circles (centers + radius column) ---
    centers_with_r = torch.cat(
        [base_aperture_centers, torch.full((APERTURE_COUNT, 1), r_ap)],
        dim=1
    )
    base_scanner_md5 = generate_md5_from_tensors(base_detector_units, centers_with_r)
    print(f"MD5 of base scanner (detectors + analytic apertures): {base_scanner_md5}")

    # --- 4) Motion: 2 rotations (0° and 1°), no translations ---
    # IMPORTANT:
    # - We want the collimator (apertures + tungsten segments) to rotate
    # - The detectors remain fixed (same base_detector_units used in every layout)
    n_rotations_for_motion = 2
    angle_step_deg_for_motion = 1.0
    n_shifts_grid_for_motion = [1, 1]
    shift_step_mm_for_motion = [0.0, 0.0]
    print("\nDefining motion: rotate collimator (2 steps), detectors fixed")

    motion_positions = positions_parameters(
        n_rotations_for_motion,
        angle_step_deg_for_motion,
        n_shifts_grid_for_motion,
        shift_step_mm_for_motion
    )
    n_total_positions = int(motion_positions.shape[0])
    assert n_total_positions == n_rotations_for_motion * (n_shifts_grid_for_motion[0] * n_shifts_grid_for_motion[1])

    # --- 4a) Rotate aperture centers for each pose ---
    transformed_centers_flat = transform_to_positions_2d_batch(
        motion_positions,
        base_aperture_centers.reshape(-1, 2)
    )
    transformed_centers = transformed_centers_flat.reshape(n_total_positions, APERTURE_COUNT, 2)

    # --- 4b) Rotate tungsten plate segments for each pose (THIS is what raytracer uses) ---
    transformed_segments_flat = transform_to_positions_2d_batch(
        motion_positions,
        plate_segments.reshape(-1, 2)
    )
    transformed_plate_segments = transformed_segments_flat.reshape(
        n_total_positions,
        plate_segments.shape[0],
        plate_segments.shape[1],  # 4 vertices
        2
    )

    print("motion_positions:", motion_positions.shape)
    print("base_aperture_centers:", base_aperture_centers.shape)
    print("transformed_centers:", transformed_centers.shape)
    print("plate_segments:", plate_segments.shape)
    print("transformed_plate_segments:", transformed_plate_segments.shape)

    # --- 5) Package + save layouts ---
    out_data: OutDataDict = {  # type: ignore
        "scanner MD5": base_scanner_md5,
        "paper_config": {
            "detector_rings_inner_diameters_mm": RING_INNER_DIAMS_MM,
            "detectors_per_ring": DETS_PER_RING,
            "scintillator_mm": [SCINT_TANGENT_MM, SCINT_RADIAL_MM, SCINT_AXIAL_MM],
            "intra_cell_gap_mm": INTRA_GAP_MM,
            "ring_inner_diameter_mm": RING_INNER_DIAM_MM,
            "ring_thickness_mm": RING_THICKNESS_MM,
            "aperture_diameter_mm": APERTURE_DIAM_MM,
            "aperture_min_spacing_mm": MIN_SPACING_MM,
            "aperture_count": APERTURE_COUNT,
            "fov_diameter_mm": FOV_DIAMETER_MM,
            # only when random, so a default run writes the same file as before
            **({"aperture_placement": "random", "aperture_seed": cli_args.aperture_seed}
               if cli_args.aperture_placement == "random" else {}),
        },
        "motion_parameters": {
            "n_rotational_steps_defined": n_rotations_for_motion,
            "rotation_step_deg": angle_step_deg_for_motion,
            "n_translational_shifts_grid": n_shifts_grid_for_motion,
            "translational_step_size_mm": shift_step_mm_for_motion,
            "generated_n_positions": n_total_positions
        },
        "layouts": {}
    }

    # store each pose as one layout entry
    for p in range(n_total_positions):
        layout_key = f"position {p:03d}"
        out_data["layouts"][layout_key] = {
            "position": motion_positions[p],                 # [angle_rad, x_mm, y_mm]
            "detector units": base_detector_units,           # FIXED
            "plate circles": {
                "centers": transformed_centers[p],           # ROTATED
                "radius_mm": r_ap
            },
            "plate segments": transformed_plate_segments[p]  # ROTATED (important for raytracer)
        }

    # filename reflects motion
    def _fmt(x: float) -> str:
        return f"{x}".replace("-", "m").replace(".", "p")

    motion_id = (
        f"rot{n_rotations_for_motion}"
        f"_ang{_fmt(angle_step_deg_for_motion)}deg"
        f"_trans{n_shifts_grid_for_motion[0]}x{n_shifts_grid_for_motion[1]}"
        f"_step{_fmt(shift_step_mm_for_motion[0])}x{_fmt(shift_step_mm_for_motion[1])}"
    )

    out_file_name = f"scanner_layouts_{base_scanner_md5}_{motion_id}.tensor"
    if cli_args.output_dir:
        os.makedirs(cli_args.output_dir, exist_ok=True)
        out_file_name = os.path.join(cli_args.output_dir, out_file_name)
    print(f"\nSaving SC-SPECT layouts to:\n  {out_file_name}")
    torch_save(out_data, out_file_name)
    print("Saved.")

    # --- 6) Visualization (cosmetic only) ---
    # NOTE: this plot shows the BASE (unrotated) drawing for quick sanity check.
    import matplotlib.pyplot as plt
    from matplotlib.patches import Wedge, Circle as MplCircle

    fig, ax = plt.subplots(figsize=(12, 12))

    # Draw detectors (fixed)
    if base_detector_units.numel() > 0:
        plot_polygons_from_vertices_2d_mpl(
            base_detector_units, ax,
            facecolor='lightblue', edgecolor='blue', alpha=0.7,
            label="Detectors (Rings 1–4, 3,360)"
        )

    # Draw HR ring annulus (base)
    ann = Wedge((0, 0), r_out, 0, 360, width=(r_out - r_in),
                facecolor='0.85', edgecolor='0.4', linewidth=1.0, zorder=2)
    ax.add_patch(ann)

    # Draw analytic apertures as circles (base)
    bg = ax.figure.get_facecolor()
    for cx, cy in base_aperture_centers.tolist():
        ax.add_patch(MplCircle((cx, cy), r_ap, facecolor=bg,
                               edgecolor='black', linewidth=1.0, zorder=3))

    # FOV circle (10 mm)
    fov_r = FOV_DIAMETER_MM / 2.0
    ax.add_patch(MplCircle((0, 0), fov_r, edgecolor='red', facecolor='none',
                           linestyle='--', linewidth=2,
                           label=f'Effective FOV (D={FOV_DIAMETER_MM} mm)'))

    ax.set_aspect('equal', adjustable='box')
    max_coord_det = torch.abs(base_detector_units).max().item() if base_detector_units.numel() else 0.0
    plot_lim = max(max_coord_det, r_out + 50, fov_r + 50) * 1.05
    ax.set_xlim([-plot_lim, plot_lim])
    ax.set_ylim([-plot_lim, plot_lim])
    ax.set_xlabel("X (mm)")
    ax.set_ylabel("Y (mm)")
    ax.set_title("SC-SPECT (Top View) — HR Ring with 180 Apertures (Base Pose)")
    ax.legend(fontsize='small')
    ax.grid(True)
    plt.savefig("scspect_hr_stationary.png")
    print("Saved top-view figure to scspect_hr_stationary.png")

    # --- 7) Geometry self-checks ---
    print("\n=== GEOMETRY CHECKS ===")
    print("detectors tensor:", tuple(base_detector_units.shape))          # expect (3360,4,2)
    print("aperture centers:", tuple(base_aperture_centers.shape))        # expect (180,2)
    print("plate segments:", tuple(plate_segments.shape))                 # expect (360,4,2)
    print("n_positions:", n_total_positions)                               # expect 2

    # min center spacing among apertures
    D = torch.cdist(base_aperture_centers, base_aperture_centers)
    D.fill_diagonal_(1e9)
    dmin = float(D.min().item())
    print(f"min center spacing among apertures: {dmin:.4f} mm (>= {MIN_SPACING_MM} mm)")
    assert dmin >= MIN_SPACING_MM - 1e-6, "Aperture spacing violated!"

    # ring-wall radial clearance
    R_mid = r_in + RING_THICKNESS_MM / 2.0
    print(f"radial clearance (inner/outer): {(R_mid - r_ap) - r_in:.3f} mm / {r_out - (R_mid + r_ap):.3f} mm")

    # detector-cell clearance (no overlap)
    W = SCINT_TANGENT_MM
    H = SCINT_RADIAL_MM
    gap = INTRA_GAP_MM
    required_span = 2 * W + gap
    ring_centers = [d/2.0 + H/2.0 for d in RING_INNER_DIAMS_MM]
    cells = [n//2 for n in DETS_PER_RING]
    min_clear = min(r_c * (2*math.pi / n_cell) - required_span for r_c, n_cell in zip(ring_centers, cells))
    print(f"min detector cell clearance: {min_clear:.3f} mm (> 0 means no overlap)")
    assert min_clear > 0.0, "Detector cell overlap!"

    print("GEOMETRY OK ✅")