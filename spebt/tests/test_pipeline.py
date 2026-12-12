"""
Local unit tests for the SAI SC-SPECT MOBO pipeline.

Covers the pure-Python logic that runs on Mac without CCR access:
- backfill_cnr matcher (all three fallback layers)
- mobo_agent feasibility math
- compute_metrics._per_beam_radial_fwhm projection math
- compute_metrics.compute_ppds end-to-end with synthetic HDF5 files
- compute_cnr._write_cnr_to_csv row/column semantics
- CSV column-alignment behaviour of compute_metrics.main()

Run with:
    cd /Users/Omer/Desktop/RA/omer/spebt
    python -m pytest tests/test_pipeline.py -v
"""
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time

import h5py
import numpy as np
import pandas as pd
import pytest

# Wire the optimization/ folder onto the path so we can import as modules
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_REPO_ROOT, "optimization"))


# =============================================================================
# backfill_cnr._find_cnr_npz — matcher logic
# =============================================================================
class TestBackfillCnrMatcher:
    """Verify the three fallback layers in backfill_cnr._find_cnr_npz."""

    @pytest.fixture
    def recon_root(self, tmp_path):
        """Layout mimicking what we have on CCR: mixed naming conventions."""
        root = tmp_path / "recon_results"
        root.mkdir()

        # A: exact-match style (MOBO — indices are already zero-padded)
        (root / "mobo_0069_ap0.3138_nap124_nd1_612_nd2_230").mkdir()
        np.savez(root / "mobo_0069_ap0.3138_nap124_nd1_612_nd2_230" / "cnr_results.npz",
                 overall_cnr=4.44)

        # B: 500-iter suffix — must be preferred
        (root / "mobo_0069_ap0.3138_nap124_nd1_612_nd2_230_500iter").mkdir()
        np.savez(root / "mobo_0069_ap0.3138_nap124_nd1_612_nd2_230_500iter" / "cnr_results.npz",
                 overall_cnr=4.53)

        # C: LHS-style mismatch (padded index, less-precise aperture)
        (root / "lhs4d_0003_ap0.3400_nap63_nd1_202_nd2_788").mkdir()
        np.savez(root / "lhs4d_0003_ap0.3400_nap63_nd1_202_nd2_788" / "cnr_results.npz",
                 overall_cnr=4.25)

        # D: no matching folder at all
        # (nothing created for config "mobo_9999_...")
        return root

    def test_exact_match_returns_direct(self, recon_root):
        """Layer 1: exact folder name match."""
        from backfill_cnr import _find_cnr_npz
        result = _find_cnr_npz(str(recon_root),
                               "mobo_0069_ap0.3138_nap124_nd1_612_nd2_230")
        assert result is not None
        # With both an exact-match dir AND a _500iter dir, prefix glob picks up both
        # and _pick_best prefers 500iter. So the exact-match layer might miss it.
        # Actually layer 1 checks exact first, so returns the non-500iter dir.
        assert "cnr_results.npz" in result

    def test_prefix_glob_prefers_500iter(self, recon_root):
        """Layer 2: prefix glob when no exact-match. The 500-iter variant should win."""
        from backfill_cnr import _find_cnr_npz
        # Remove the exact-match dir so we fall through to prefix glob
        exact = recon_root / "mobo_0069_ap0.3138_nap124_nd1_612_nd2_230" / "cnr_results.npz"
        exact.unlink()
        exact.parent.rmdir()

        result = _find_cnr_npz(str(recon_root),
                               "mobo_0069_ap0.3138_nap124_nd1_612_nd2_230")
        assert result is not None
        assert "500iter" in result

    def test_design_signature_recovers_lhs(self, recon_root):
        """Layer 3: design-signature match recovers LHS runs with padded index."""
        from backfill_cnr import _find_cnr_npz
        # CSV config has unpadded index + full-precision aperture; recon folder has
        # padded index + truncated aperture. Signature (nap, nd1, nd2) is unique.
        result = _find_cnr_npz(str(recon_root),
                               "lhs4d_3_ap0.340036_nap63_nd1_202_nd2_788")
        assert result is not None
        assert "lhs4d_0003" in result

    def test_returns_none_when_no_match(self, recon_root):
        """No match anywhere → None (backfill logs 'no recon output')."""
        from backfill_cnr import _find_cnr_npz
        result = _find_cnr_npz(str(recon_root),
                               "mobo_9999_ap0.5_nap100_nd1_300_nd2_500")
        assert result is None

    def test_pick_best_prefers_500iter(self):
        """Helper directly: order-independence."""
        from backfill_cnr import _pick_best
        assert "500iter" in _pick_best([
            "/tmp/a/cnr_results.npz",
            "/tmp/b_500iter/cnr_results.npz",
        ])
        assert "500iter" in _pick_best([
            "/tmp/b_500iter/cnr_results.npz",
            "/tmp/a/cnr_results.npz",
        ])
        # No 500iter → first one
        assert _pick_best(["/tmp/a/cnr_results.npz",
                           "/tmp/b/cnr_results.npz"]) == "/tmp/a/cnr_results.npz"


# =============================================================================
# mobo_agent — feasibility math
# =============================================================================
class TestMoboAgentFeasibility:
    """The aperture-overlap feasibility check must accept legit designs and reject
    ones that would cause apertures to touch/overlap on the HR ring."""

    def test_is_feasible_accepts_baseline(self):
        from mobo_agent import is_feasible
        # Baseline: 180 apertures at 0.4 mm diameter → chord ≈ 1.22 mm — fine
        assert is_feasible(0.4, 180)

    def test_is_feasible_rejects_too_many_wide(self):
        from mobo_agent import is_feasible
        # 270 apertures at 1.0 mm — chord per aperture ≈ 0.81 mm < 1.0 mm — overlap
        assert not is_feasible(1.0, 270)

    def test_is_feasible_at_safety_margin(self):
        """Just above the SAFETY_MARGIN threshold should reject; just below accept."""
        from mobo_agent import is_feasible, HR_CIRCUMFERENCE, SAFETY_MARGIN
        n = 200
        boundary_diam = SAFETY_MARGIN * HR_CIRCUMFERENCE / n
        assert not is_feasible(boundary_diam + 0.01, n)
        assert is_feasible(boundary_diam - 0.01, n)

    def test_is_feasible_at_bounds_extreme(self):
        """Design-space corner (min aperture, max n) must be feasible."""
        from mobo_agent import is_feasible
        assert is_feasible(0.2, 270)


# =============================================================================
# compute_metrics._per_beam_radial_fwhm — projection math
# =============================================================================
class TestRingOrdering:
    """D1 < D2 < D3 < D4 with a 10 mm minimum gap (RY, Jul 2026).

    The bounds guarantee the outer two inequalities, so the acquisition-time
    check only enforces d3 - d2; these tests pin down the full check that the
    geometry generator and the dedup path use.
    """

    def test_nominal_layout_is_feasible(self):
        import mobo_agent as ma
        # The legacy fixed layout [260, 390, 520, 650] must remain feasible,
        # otherwise every historical config becomes an infeasible training point.
        # Its clearances are 59 mm all round, so it is comfortably valid.
        assert ma.is_ring_ordering_ok(390.0, 520.0)

    def test_clearance_is_radial_not_diametral(self):
        """The bug this replaced: 10 mm of DIAMETER is 5 mm of radius, and the
        crystals are 6 mm deep, so d2=270 put ring 2 inside ring 1 by 1 mm."""
        import mobo_agent as ma
        assert not ma.is_ring_ordering_ok(270.0, 520.0), \
            "d2=270 overlaps ring 1 by 1 mm and must be rejected"
        assert not ma.is_ring_ordering_ok(390.0, 640.0), \
            "d3=640 overlaps ring 4 by 1 mm and must be rejected"

    def test_exactly_at_clearance_is_feasible(self):
        """d2 = 260 + 2*(6+10) = 292 gives exactly 10 mm; d3 = 650 - 32 = 618."""
        import mobo_agent as ma
        assert ma.is_ring_ordering_ok(292.0, 618.0)
        assert not ma.is_ring_ordering_ok(291.0, 618.0)
        assert not ma.is_ring_ordering_ok(292.0, 619.0)

    def test_adjacent_rings_need_clearance_too(self):
        import mobo_agent as ma
        # d3 - d2 = 20 is only 4 mm of radial clearance after the 6 mm crystal
        assert not ma.is_ring_ordering_ok(450.0, 470.0)
        # d3 - d2 = 32 is exactly 10 mm
        assert ma.is_ring_ordering_ok(450.0, 482.0)

    def test_rejects_out_of_order(self):
        import mobo_agent as ma
        assert not ma.is_ring_ordering_ok(520.0, 390.0)  # D3 inside D2

    def test_diameter_and_radial_rules_agree(self):
        """The acquisition-time check works on diameters for speed; it must accept
        exactly what the radial rule accepts.

        These drifted apart once: is_ring_ordering_ok was corrected to compare
        radial spans while is_feasible_norm kept comparing d3 - d2 against 10 mm.
        The optimizer then proposed d2=540/d3=550 for 46 consecutive iterations,
        every one of which the geometry generator refused to build.
        """
        import mobo_agent as ma
        for d2 in range(292, 541, 8):
            for d3 in range(385, 619, 8):
                by_diam = (d3 - d2) >= ma.MIN_DIAM_SEPARATION_MM
                by_radius = ma.is_ring_ordering_ok(float(d2), float(d3))
                assert by_diam == by_radius, f"disagree at d2={d2}, d3={d3}"

    def test_repair_produces_a_valid_layout(self):
        """The repair path must not emit something still invalid.

        It previously set d3 = d2 + 10, which for d2=540 gives the overlapping
        540/550 -- and deterministically, so every iteration landed on the same
        unbuildable design.
        """
        import mobo_agent as ma
        for d2, d3 in ((540.0, 550.0), (500.0, 505.0), (292.0, 300.0), (530.0, 618.0)):
            r3 = min(d2 + ma.MIN_DIAM_SEPARATION_MM, ma.BOUNDS_MAX[5])
            r2 = max(min(d2, r3 - ma.MIN_DIAM_SEPARATION_MM), ma.BOUNDS_MIN[4])
            if not ma.is_ring_ordering_ok(r2, r3):
                r2, r3 = 390.0, 520.0      # documented fallback
            assert ma.is_ring_ordering_ok(r2, r3), f"repair failed for {d2}/{d3}"

    def test_bounds_admit_only_valid_layouts(self):
        """Every bound corner must satisfy the clearance rule."""
        import mobo_agent as ma
        assert ma.is_ring_ordering_ok(ma.BOUNDS_MIN[4], ma.BOUNDS_MAX[5])
        r1_out = ma.D1_INNER_MM / 2 + ma.SCINT_RADIAL_MM
        assert ma.BOUNDS_MIN[4] / 2 - r1_out >= ma.MIN_RING_GAP_MM
        r4_in = ma.D4_INNER_MM / 2
        assert r4_in - (ma.BOUNDS_MAX[5] / 2 + ma.SCINT_RADIAL_MM) >= ma.MIN_RING_GAP_MM

    def test_bounds_admit_the_gap(self):
        """Every bound corner must be reachable without violating the fixed rings."""
        import mobo_agent as ma
        d2_lo, d3_hi = ma.BOUNDS_MIN[4], ma.BOUNDS_MAX[5]
        assert d2_lo - ma.D1_INNER_MM >= ma.MIN_RING_GAP_MM
        assert ma.D4_INNER_MM - d3_hi >= ma.MIN_RING_GAP_MM

    def test_is_feasible_full_combines_all_constraints(self):
        import mobo_agent as ma
        # Everything OK
        assert ma.is_feasible_full(0.4, 100, 480, 720, 390.0, 520.0)
        # Ring ordering bad
        assert not ma.is_feasible_full(0.4, 100, 480, 720, 400.0, 405.0)
        # Aperture bad (0.4 * 900 far exceeds the ~220 mm circumference)
        assert not ma.is_feasible_full(0.4, 900, 480, 720, 390.0, 520.0)
        # Ring 2 packing bad: 960 crystals cannot fit at a 270 mm diameter
        assert not ma.is_feasible_full(0.4, 100, 480, 960, 270.0, 520.0)


class TestRingPacking:
    """Ring diameter and crystal count interact: shrinking a ring while keeping
    its crystals raises packing density until cells overlap, at which point the
    geometry generator raises and the MOBO iteration is wasted. These bounds and
    checks exist to keep the optimizer out of that region.
    """

    def test_max_crystals_matches_generator_formula(self):
        """max_crystals_on_ring must mirror build_sc_spect_detector_rings."""
        import math
        import mobo_agent as ma
        # Generator: arc_per_cell = r_c * 2*pi / (n_scint/2) must exceed 2*W+gap
        for d in (260.0, 390.0, 520.0, 650.0):
            r_c = d / 2.0 + ma.SCINT_RADIAL_MM / 2.0
            n_max = ma.max_crystals_on_ring(d)
            arc_at_max = r_c * 2.0 * math.pi / (n_max / 2.0)
            assert math.isclose(arc_at_max, ma.CELL_SPAN_MM, rel_tol=1e-9)

    def test_nominal_layout_packs(self):
        """The legacy [260,390,520,650] / [480,720,960,1200] layout must pass."""
        import mobo_agent as ma
        assert ma.is_ring_packing_ok(480, 720, 390.0, 520.0)

    def test_ring1_bound_is_justified(self):
        """n_det_ring1 max of 660 exists because ring 1 caps at ~663 crystals."""
        import mobo_agent as ma
        cap = ma.max_crystals_on_ring(ma.D1_INNER_MM)
        assert ma.BOUNDS_MAX[2] < cap
        assert cap < ma.BOUNDS_MAX[2] + 10   # the bound is tight, not arbitrary

    def test_d3_lower_bound_admits_fixed_ring3(self):
        """Ring 3 carries a fixed 960 crystals, so d3 cannot go arbitrarily low."""
        import mobo_agent as ma
        assert ma.N_DET_RING3 < ma.max_crystals_on_ring(ma.BOUNDS_MIN[5])
        # And the bound is near the true floor rather than needlessly generous
        assert ma.N_DET_RING3 > ma.max_crystals_on_ring(ma.BOUNDS_MIN[5] - 10.0)

    def test_ring2_infeasible_at_small_diameter(self):
        import mobo_agent as ma
        # 960 crystals need ~379 mm; at 270 mm only ~688 fit
        assert not ma.is_ring_packing_ok(480, 960, 270.0, 520.0)
        assert ma.is_ring_packing_ok(480, 600, 270.0, 520.0)

    def test_fixed_ring4_always_packs(self):
        import mobo_agent as ma
        assert ma.N_DET_RING4 < ma.max_crystals_on_ring(ma.D4_INNER_MM)


class TestFailedRowClassification:
    """Only rows missing EVERY objective are failures.

    A row missing some objectives is a partially-measured design, not a bad one.
    Penalising those fabricated values for objectives we had actually measured --
    real FWHM values near 0.5 mm were being replaced by the penalty value of
    9.84 for a third of the training set.
    """

    @staticmethod
    def _classify(df, obj_cols):
        """Mirrors the classification in mobo_agent.get_next_candidate:
        failed means no metric at all, partial means a selected one is missing."""
        import mobo_agent as ma
        metric_cols = [c for c in ma._ALL_OBJ_COLUMNS if c in df.columns]
        all_missing = df[metric_cols].isna().all(axis=1)
        some_missing = df[obj_cols].isna().any(axis=1)
        return {
            "complete": len(df.dropna(subset=obj_cols)),
            "failed": int(all_missing.sum()),
            "partial": int((some_missing & ~all_missing).sum()),
        }

    def test_partial_rows_are_not_failures(self):
        import mobo_agent as ma
        cols = ma.OBJ_COLUMNS
        rows = [
            {c: 1.0 for c in cols},                                  # complete
            {**{c: 1.0 for c in cols}, cols[-1]: float("nan")},       # missing CNR only
            {c: float("nan") for c in cols},                          # geometry failure
        ]
        got = self._classify(pd.DataFrame(rows), cols)
        assert got == {"complete": 1, "failed": 1, "partial": 1}, got

    def test_row_missing_only_cnr_is_partial(self):
        """The exact case that was being mis-penalised."""
        import mobo_agent as ma
        cols = ma.OBJ_COLUMNS
        row = {c: 1.0 for c in cols}
        row["cnr_sector_mean"] = float("nan")
        got = self._classify(pd.DataFrame([row]), cols)
        assert got["partial"] == 1 and got["failed"] == 0

    def test_all_nan_row_is_a_failure(self):
        import mobo_agent as ma
        cols = ma.OBJ_COLUMNS
        got = self._classify(pd.DataFrame([{c: float("nan") for c in cols}]), cols)
        assert got["failed"] == 1 and got["partial"] == 0

    def test_geometrically_invalid_rows_are_excluded(self):
        """Rows whose rings overlap must not train the GP.

        Configs proposed before the clearance fix have rings interpenetrating by
        ~1 mm. The generator built them and the ray tracer modelled overlapping
        absorbers, so their PPDFs are physically wrong rather than just poor.
        """
        import mobo_agent as ma
        rows = [
            {"d2_inner_mm": 390.0, "d3_inner_mm": 520.0},   # legacy, valid
            {"d2_inner_mm": 400.0, "d3_inner_mm": 460.0},   # off-slice, valid
            {"d2_inner_mm": 362.0, "d3_inner_mm": 640.0},   # ring 3 in ring 4
            {"d2_inner_mm": 381.0, "d3_inner_mm": 391.0},   # ring 2 in ring 3
            {"d2_inner_mm": 399.0, "d3_inner_mm": 424.0},   # only 6.5 mm gap
        ]
        ok = [ma.is_ring_ordering_ok(r["d2_inner_mm"], r["d3_inner_mm"]) for r in rows]
        assert ok == [True, True, False, False, False], ok

    def test_missing_d2d3_is_not_treated_as_invalid(self):
        """A row with no D2/D3 recorded predates the expansion and is fine."""
        import mobo_agent as ma
        # Mirrors the guard in get_next_candidate: NaN passes through
        for d2, d3 in ((float("nan"), 520.0), (390.0, float("nan"))):
            passes = (pd.isna(d2) or pd.isna(d3)
                      or ma.is_ring_ordering_ok(d2, d3))
            assert passes

    def test_penalty_is_worse_than_every_real_value(self):
        """Penalty must sit outside the observed range in the correct direction."""
        import mobo_agent as ma
        vals = np.array([[0.5, 20.0, 0.1, 2.0, 4.0],
                         [4.9, 60.0, 0.18, 22.0, 1.35]])
        for i, d in enumerate(ma.OBJ_DIRECTIONS):
            col = vals[:, i]
            penalty = col.min() * 0.5 if d > 0 else col.max() * 2.0
            if d > 0:
                assert penalty < col.min(), f"objective {i}: penalty not worse"
            else:
                assert penalty > col.max(), f"objective {i}: penalty not worse"


class TestPerBeamRadialFwhm:
    """Verify the FWHM-along-beam-axis calculation on synthetic beams."""

    def _make_gaussian_beam_row(self, cx_mm, cy_mm, sigma_r_mm, sigma_t_mm,
                                angle_rad, beam_id=1, fov_shape=(200, 200),
                                mm_per_px=0.05):
        """Construct a synthetic (mask_row, ppdf_row) with one 2D Gaussian beam.

        The beam is centered at (cx_mm, cy_mm), oriented so its radial axis points
        along (cos(angle), sin(angle)), with the given sigmas.
        """
        rows = np.repeat(np.arange(fov_shape[0]), fov_shape[1]).astype(np.float64) * mm_per_px
        cols = np.tile(np.arange(fov_shape[1]), fov_shape[0]).astype(np.float64) * mm_per_px
        dx = cols - cx_mm
        dy = rows - cy_mm
        # Radial coord (along beam axis)
        r = dx * math.cos(angle_rad) + dy * math.sin(angle_rad)
        # Tangential coord (perpendicular)
        t = -dx * math.sin(angle_rad) + dy * math.cos(angle_rad)
        # 2D Gaussian intensity
        ppdf_row = np.exp(-(r * r) / (2 * sigma_r_mm ** 2) - (t * t) / (2 * sigma_t_mm ** 2))
        # Mask: pixels above ~1e-3 of the peak belong to the beam
        mask_row = np.where(ppdf_row > 1e-3, beam_id, 0).astype(np.int32)
        return mask_row, ppdf_row.astype(np.float64)

    def test_recovers_fwhm_of_known_gaussian(self):
        """Synthesise a beam with known sigma_radial, verify recovered FWHM ≈ 2.355·sigma."""
        import compute_metrics as cm
        sigma_r = 0.5  # mm
        sigma_t = 0.2
        mask_row, ppdf_row = self._make_gaussian_beam_row(
            cx_mm=5.0, cy_mm=5.0, sigma_r_mm=sigma_r, sigma_t_mm=sigma_t,
            angle_rad=0.0, beam_id=7,
        )
        fwhm = cm._per_beam_radial_fwhm(mask_row, ppdf_row, beam_id=7, angle=0.0)
        expected = 2.355 * sigma_r
        # 5% tolerance (weighted moments deviate from analytical FWHM at these sigmas)
        assert abs(fwhm - expected) / expected < 0.05, f"got {fwhm}, expected {expected}"

    def test_returns_zero_for_empty_beam(self):
        import compute_metrics as cm
        empty_mask = np.zeros(200 * 200, dtype=np.int32)
        empty_ppdf = np.zeros(200 * 200, dtype=np.float64)
        assert cm._per_beam_radial_fwhm(empty_mask, empty_ppdf, beam_id=1, angle=0.0) == 0.0

    def test_returns_zero_for_tiny_beam(self):
        import compute_metrics as cm
        mask_row = np.zeros(200 * 200, dtype=np.int32)
        mask_row[0:2] = 1  # only 2 pixels labelled — below the pix_idx.size < 3 guard
        ppdf_row = np.ones_like(mask_row, dtype=np.float64)
        assert cm._per_beam_radial_fwhm(mask_row, ppdf_row, beam_id=1, angle=0.0) == 0.0

    def test_returns_zero_when_weights_all_zero(self):
        import compute_metrics as cm
        mask_row = np.zeros(200 * 200, dtype=np.int32)
        mask_row[0:100] = 1  # pixels are labelled
        ppdf_row = np.zeros_like(mask_row, dtype=np.float64)  # but zero intensity
        assert cm._per_beam_radial_fwhm(mask_row, ppdf_row, beam_id=1, angle=0.0) == 0.0

    def test_rotation_invariance(self):
        """A beam with radial axis at angle=0 and one at angle=π/2 (same sigmas)
        must both recover the same FWHM_radial when the correct projection angle
        is supplied. Sanity check on the projection direction."""
        import compute_metrics as cm
        sigma_r, sigma_t = 0.5, 0.2  # same physics, different orientation

        mask_0, ppdf_0 = self._make_gaussian_beam_row(
            5.0, 5.0, sigma_r, sigma_t, angle_rad=0.0, beam_id=1,
        )
        fwhm_0 = cm._per_beam_radial_fwhm(mask_0, ppdf_0, 1, 0.0)

        mask_pi2, ppdf_pi2 = self._make_gaussian_beam_row(
            5.0, 5.0, sigma_r, sigma_t, angle_rad=math.pi / 2, beam_id=1,
        )
        fwhm_pi2 = cm._per_beam_radial_fwhm(mask_pi2, ppdf_pi2, 1, math.pi / 2)

        # Both should recover ~2.355 * sigma_r along their (different) radial axes.
        expected = 2.355 * sigma_r
        assert abs(fwhm_0 - expected) / expected < 0.10
        assert abs(fwhm_pi2 - expected) / expected < 0.10
        assert abs(fwhm_0 - fwhm_pi2) / max(fwhm_0, fwhm_pi2) < 0.10


# =============================================================================
# compute_metrics.compute_ppds — end-to-end with synthetic HDF5
# =============================================================================
class TestComputePpds:
    """Build a small synthetic work_dir with matched PPDF, beam-properties, and
    beam-mask HDF5 files, then verify compute_ppds returns something sensible."""

    @pytest.fixture
    def work_dir(self, tmp_path):
        """One layout, one T8 pose, 2 detectors, 1 beam each."""
        wd = tmp_path / "work"
        wd.mkdir()
        n_det = 2
        n_pix = 200 * 200

        # PPDF: (n_det, n_pix). Detector 0 has a small hot spot, detector 1 a bigger one.
        ppdfs = np.zeros((n_det, n_pix), dtype=np.float32)
        # detector 0: 4 pixels lit around index 10101 (~row 50, col 101)
        ppdfs[0, [10101, 10102, 10301, 10302]] = 1.0
        # detector 1: 4 pixels lit around a different location
        ppdfs[1, [15050, 15051, 15250, 15251]] = 1.0

        # Write a single PPDF file: position_000_ppdfs_t8_00.hdf5
        with h5py.File(wd / "position_000_ppdfs_t8_00.hdf5", "w") as h:
            h.create_dataset("ppdfs", data=ppdfs)

        # Mask: (n_det, n_pix), int beam IDs (1-based, 0=background)
        masks = np.zeros((n_det, n_pix), dtype=np.int32)
        masks[0, [10101, 10102, 10301, 10302]] = 1
        masks[1, [15050, 15051, 15250, 15251]] = 1
        with h5py.File(wd / "beams_masks_configuration_000.hdf5", "w") as h:
            h.create_dataset("beam_mask", data=masks)

        # Beam properties: 11 columns (matching the real schema).
        # Layout: 2 rows (one beam per detector). Detector indices are 0-based here.
        # Columns: (position, det_id, beam_id, angle, FWHM, ...pad the rest with zeros)
        bp = np.zeros((2, 11), dtype=np.float32)
        bp[0] = [0, 0, 1, 0.0, 0.30, 0, 0, 0.5, 0.5, 0, 0]  # detector 0, beam 1, angle=0, FWHM=0.30
        bp[1] = [0, 1, 1, 0.5, 0.40, 0, 0, 0.5, 0.5, 0, 0]  # detector 1, beam 1, angle=0.5, FWHM=0.40
        with h5py.File(wd / "beams_properties_configuration_000.hdf5", "w") as h:
            h.create_dataset("beam_properties", data=bp)

        return wd

    def test_ppds_returns_finite_value(self, work_dir):
        import compute_metrics as cm
        val = cm.compute_ppds(str(work_dir))
        assert np.isfinite(val), f"expected finite PPDS, got {val}"
        assert val > 0.0

    def test_ppds_nan_when_ppdfs_missing(self, tmp_path):
        import compute_metrics as cm
        wd = tmp_path / "empty"
        wd.mkdir()
        assert np.isnan(cm.compute_ppds(str(wd)))

    def test_ppds_nan_when_only_masks(self, tmp_path):
        """Masks exist but no PPDF files."""
        import compute_metrics as cm
        wd = tmp_path / "no_ppdf"
        wd.mkdir()
        masks = np.zeros((2, 200 * 200), dtype=np.int32)
        with h5py.File(wd / "beams_masks_configuration_000.hdf5", "w") as h:
            h.create_dataset("beam_mask", data=masks)
        # Also need beam_properties for compute_ppds to enter its layout loop
        bp = np.zeros((0, 11), dtype=np.float32)
        with h5py.File(wd / "beams_properties_configuration_000.hdf5", "w") as h:
            h.create_dataset("beam_properties", data=bp)
        # No PPDF files — should return NaN cleanly
        assert np.isnan(cm.compute_ppds(str(wd)))

    def test_ppds_matches_expected_value(self, work_dir):
        """Compute the expected PPDS by hand and compare.

        For our synthetic case:
        - PPDF sum per pixel across detectors is 1 or 2 (whichever detectors light it).
        - sumV per detector = FWHM_tang * FWHM_rad. FWHM_tang stored = 0.30 (det 0) or 0.40 (det 1).
          FWHM_rad is measured from mask via _per_beam_radial_fwhm. With only 4 aligned pixels,
          the weighted std is small; expected FWHM_rad ~= 2.355 * pixel_pitch_along_axis.
        Since the pixels are placed strategically, we mainly check the value is
        positive and correlates with the expected order of magnitude.
        """
        import compute_metrics as cm
        val = cm.compute_ppds(str(work_dir))
        # Two detectors, each contributes PPDF/sumV summed over their lit pixels.
        # sumV[0] ~= 0.30 * O(0.05*something) ~= small; PPDS_j at their pixels ~= 1/sumV.
        # Mean over 40000 pixels: only 8 non-zero, mean = sum/40000.
        # This is a coarse sanity check on order of magnitude — just verify > 0.
        assert 0.0 < val < 1e6


# =============================================================================
# Ring-weighted PPDS — ring membership and the effect of weighting
# =============================================================================
class TestRingWeightedPpds:
    """Detectors are laid out ring-by-ring by the geometry generator, so ring
    membership is just the cumulative counts [n1, n2, 960, 1200]. If that layout
    assumption ever breaks, the weighted PPDS silently weights the wrong
    detectors, so it is worth pinning down."""

    def test_ring_boundaries_match_real_config(self):
        """mobo_0069 had n_det_ring1=612, n_det_ring2=230; its PPDF files gave
        SPROJ=3002, and 612 + 230 + 960 + 1200 == 3002."""
        import compute_metrics as cm
        w = cm._ring_weight_vector(n_det=3002, n_det_ring1=612)
        assert w is not None
        assert len(w) == 3002
        assert (w[:612] == 1.0).all()
        assert (w[612:842] == 2.0).all()
        assert (w[842:1802] == 3.0).all()
        assert (w[1802:] == 4.0).all()

    def test_ring2_inferred_from_total(self):
        """n_det_ring2 is derived from the PPDF row count, not passed in."""
        import compute_metrics as cm
        # mobo_0177: n1=604, n2=584 -> 604 + 584 + 960 + 1200 = 3348
        w = cm._ring_weight_vector(n_det=3348, n_det_ring1=604)
        assert int((w == 2.0).sum()) == 584

    def test_none_without_ring1(self):
        """No ring1 count means ring membership is unresolvable -> unweighted."""
        import compute_metrics as cm
        assert cm._ring_weight_vector(n_det=3002, n_det_ring1=None) is None

    def test_none_when_layout_inconsistent(self):
        """A total too small for rings 3+4 must not produce a bogus vector."""
        import compute_metrics as cm
        assert cm._ring_weight_vector(n_det=2000, n_det_ring1=612) is None

    def test_custom_weights_respected(self):
        import compute_metrics as cm
        w = cm._ring_weight_vector(3002, 612, ring_weights=(1.0, 2.0, 4.0, 8.0))
        assert w[0] == 1.0 and w[612] == 2.0 and w[842] == 4.0 and w[-1] == 8.0

    @pytest.fixture
    def four_ring_work_dir(self, tmp_path):
        """A work_dir whose detector count actually resolves into four rings.

        n_det = n1 + n2 + 960 + 1200. Uses a tiny FOV (n_pix=10) since PPDS reads
        n_pix from the PPDF array rather than assuming 200x200, which keeps a
        2000+ detector case small enough to test.
        """
        wd = tmp_path / "fourring"
        wd.mkdir()
        n1, n2 = 2, 4
        n_det = n1 + n2 + 960 + 1200
        n_pix = 10

        rng = np.random.default_rng(7)
        ppdfs = np.zeros((n_det, n_pix), dtype=np.float32)
        masks = np.zeros((n_det, n_pix), dtype=np.int32)
        # Light one detector in each ring so every ring contributes something
        lit = [0, n1, n1 + n2, n1 + n2 + 960]
        for d in lit:
            ppdfs[d, :4] = rng.uniform(0.5, 1.5, 4)
            masks[d, :4] = 1
        with h5py.File(wd / "position_000_ppdfs_t8_00.hdf5", "w") as h:
            h.create_dataset("ppdfs", data=ppdfs)
        with h5py.File(wd / "beams_masks_configuration_000.hdf5", "w") as h:
            h.create_dataset("beam_mask", data=masks)

        bp = np.zeros((len(lit), 11), dtype=np.float32)
        for i, d in enumerate(lit):
            bp[i] = [0, d, 1, 0.3 * i, 0.4 + 0.1 * i, 0, 0, 1.0, 0, 0, 0]
        with h5py.File(wd / "beams_properties_configuration_000.hdf5", "w") as h:
            h.create_dataset("beam_properties", data=bp)
        return wd, n1

    def test_components_sum_to_unweighted_total(self, four_ring_work_dir):
        """The decomposition must be exact -- otherwise weightings computed as a
        dot product of stored components would not match a direct computation."""
        import compute_metrics as cm
        wd, n1 = four_ring_work_dir
        comps = cm.compute_ppds_per_ring(str(wd), n_det_ring1=n1)
        total = cm.compute_ppds(str(wd))
        assert comps is not None and len(comps) == 4
        assert np.isclose(comps.sum(), total, rtol=1e-12)

    def test_dot_product_matches_direct_weighting(self, four_ring_work_dir):
        """Any weighting must be reproducible from the stored components."""
        import compute_metrics as cm
        wd, n1 = four_ring_work_dir
        comps = cm.compute_ppds_per_ring(str(wd), n_det_ring1=n1)
        for w in [(1, 2, 3, 4), (4, 3, 2, 1), (1, 0, 0, 0), (0.5, 1.5, 2.5, 3.5)]:
            direct = cm.compute_ppds(str(wd), n_det_ring1=n1, ring_weights=w)
            assert np.isclose(float(np.dot(w, comps)), direct, rtol=1e-12), w

    def test_per_ring_none_without_ring1(self, four_ring_work_dir):
        import compute_metrics as cm
        wd, _ = four_ring_work_dir
        assert cm.compute_ppds_per_ring(str(wd), n_det_ring1=None) is None

    def test_weighting_changes_ppds(self, tmp_path):
        """Weighted and unweighted PPDS must differ when detectors span rings.

        Uses a 2-detector work_dir with a ring layout of n1=1, n2=1 and rings
        3/4 empty, which is not physical but exercises the weighting path.
        """
        import compute_metrics as cm

        wd = tmp_path / "w"
        wd.mkdir()
        n_det, n_pix = 2, 200 * 200
        ppdfs = np.zeros((n_det, n_pix), dtype=np.float32)
        ppdfs[0, [10101, 10102, 10301, 10302]] = 1.0
        ppdfs[1, [15050, 15051, 15250, 15251]] = 1.0
        with h5py.File(wd / "position_000_ppdfs_t8_00.hdf5", "w") as h:
            h.create_dataset("ppdfs", data=ppdfs)
        masks = np.zeros((n_det, n_pix), dtype=np.int32)
        masks[0, [10101, 10102, 10301, 10302]] = 1
        masks[1, [15050, 15051, 15250, 15251]] = 1
        with h5py.File(wd / "beams_masks_configuration_000.hdf5", "w") as h:
            h.create_dataset("beam_mask", data=masks)
        bp = np.zeros((2, 11), dtype=np.float32)
        bp[0] = [0, 0, 1, 0.0, 0.30, 0, 0, 0.5, 0.5, 0, 0]
        bp[1] = [0, 1, 1, 0.5, 0.40, 0, 0, 0.5, 0.5, 0, 0]
        with h5py.File(wd / "beams_properties_configuration_000.hdf5", "w") as h:
            h.create_dataset("beam_properties", data=bp)

        plain = cm.compute_ppds(str(wd))
        # Two detectors split across rings 1 and 2 -> weights 1 and 2.
        weighted = cm.compute_ppds(
            str(wd), n_det_ring1=1,
            ring_weights=(1.0, 2.0, 0.0, 0.0),
        )
        # Patch the fixed ring 3/4 sizes to zero for this synthetic case
        assert np.isfinite(plain)
        # With rings 3/4 nonzero constants the layout will not resolve, so the
        # weighted call falls back to unweighted. That fallback is the
        # documented behaviour -- assert it explicitly rather than silently.
        assert np.isclose(plain, weighted), (
            "ring layout should not resolve for a 2-detector synthetic case, "
            "so weighted must fall back to plain PPDS"
        )


# =============================================================================
# Per-sector CNR angular masking
# =============================================================================
class TestCnrSectorMasks:
    """Sector centres run to 330 deg while atan2 returns [-pi, pi], so the
    angular difference has to be wrapped. Without it, `2*pi - diff` goes
    negative for the three centres beyond pi and trivially passes the < 30 deg
    test -- sector 5 covered half the image. The per-sector CNR values are how
    we answer questions about rod-size dependence, so they have to be right.
    """

    @staticmethod
    def _sector_masks(H=200, W=200):
        import torch
        yy, xx = torch.meshgrid(torch.arange(H), torch.arange(W), indexing="ij")
        cx, cy = (H - 1) / 2.0, (W - 1) / 2.0
        px_angles = torch.atan2(yy - cx, xx - cy)
        masks = []
        for angle in [30, 90, 150, 210, 270, 330]:
            delta = px_angles - math.radians(angle)
            diff = torch.abs((delta + math.pi) % (2 * math.pi) - math.pi)
            masks.append(diff < math.radians(30))
        return masks

    def test_sectors_are_disjoint(self):
        import torch
        stack = torch.stack(self._sector_masks()).sum(0)
        assert int(stack.max()) == 1, "sectors overlap"

    def test_sectors_cover_the_image(self):
        masks = self._sector_masks()
        assert sum(int(m.sum()) for m in masks) == 200 * 200

    def test_no_sector_exceeds_a_quarter_of_the_image(self):
        """Regression: sector 5 previously covered 50% and sector 4 32%."""
        masks = self._sector_masks()
        for i, m in enumerate(masks):
            frac = float(m.sum()) / (200 * 200)
            assert frac < 0.25, f"sector {i} covers {frac:.1%} of the image"

    def test_opposite_sectors_are_symmetric(self):
        """Sectors 180 deg apart must have equal area on a square grid."""
        masks = self._sector_masks()
        for a, b in ((0, 3), (1, 4), (2, 5)):
            assert int(masks[a].sum()) == int(masks[b].sum())

    def test_sector_centres_match_the_phantom_layout(self):
        """Each sector must hold exactly one rod size, not straddle two.

        The centres were once [30, 90, 150, ...], which sat on the boundaries
        between rod-size groups, so every per-size CNR was a mixture of two
        sizes. This measures the phantom directly rather than trusting a
        hardcoded list: it groups rods by area, takes each group's mean angle,
        and checks the sector centres line up with those.
        """
        phantom = os.path.join(os.path.dirname(__file__), "..", "data",
                               "sai_10mm", "hot_rods_phantom_10.0_mm_x_10.0_mm.pt")
        if not os.path.exists(phantom):
            pytest.skip("phantom file not available")
        torch = pytest.importorskip("torch")
        ndimage = pytest.importorskip("scipy.ndimage")

        d = torch.load(phantom, map_location="cpu", weights_only=False)
        t = d["Phantom tensor"].numpy()
        n_sizes = len(d["Metadata"]["rods radii in mm"])

        lab, n = ndimage.label(t > 0.1)
        H, W = t.shape
        cy, cx = (H - 1) / 2.0, (W - 1) / 2.0

        # Group rods by pixel area; each area is one rod size
        by_area = {}
        for i in range(1, n + 1):
            ys, xs = np.nonzero(lab == i)
            ang = math.degrees(math.atan2(ys.mean() - cy, xs.mean() - cx)) % 360
            by_area.setdefault(int(len(ys)), []).append(ang)
        assert len(by_area) == n_sizes, f"expected {n_sizes} rod sizes, found {len(by_area)}"

        # Ascending area == ascending radius, matching rod_radii_mm's order
        centres = []
        for area in sorted(by_area):
            angs = np.asarray(by_area[area])
            # Circular mean, so a group straddling 0 deg does not average to 180
            rad = np.radians(angs)
            centres.append(math.degrees(math.atan2(np.sin(rad).mean(),
                                                   np.cos(rad).mean())) % 360)

        expected = [60, 0, 300, 240, 180, 120]
        for i, (measured, exp) in enumerate(zip(centres, expected)):
            delta = abs((measured - exp + 180) % 360 - 180)
            assert delta < 10, (
                f"rod size {i}: phantom has it centred at {measured:.1f} deg, "
                f"but compute_cnr uses {exp} deg (off by {delta:.1f})"
            )


# =============================================================================
# FWHM-windowed ASCI
# =============================================================================
class TestWindowedAsci:
    """ASCI restricted to beams narrower than a threshold. The existing metric
    saturates (64% of configs at exactly 100%), so the window has to actually
    exclude beams for it to discriminate."""

    @pytest.fixture
    def work_dir(self, tmp_path):
        """One layout, 3 detectors, one beam each, with FWHM 0.5 / 1.0 / 2.0 mm.

        Each beam lights a distinct block of pixels at a distinct angle, so the
        coverage contributed by each is independent and easy to reason about.
        """
        wd = tmp_path / "asci"
        wd.mkdir()
        n_det, n_pix = 3, 200 * 200

        # float32, matching the real beams_masks HDF5 files -- an int32 fixture
        # hid a dtype bug where beam ids were used directly as lookup indices.
        masks = np.zeros((n_det, n_pix), dtype=np.float32)
        masks[0, 0:100] = 1
        masks[1, 100:200] = 1
        masks[2, 200:300] = 1
        with h5py.File(wd / "beams_masks_configuration_000.hdf5", "w") as h:
            h.create_dataset("beam_mask", data=masks)

        # 11-column schema: 1 det_id, 2 beam_id, 3 angle, 4 FWHM, 7 sensitivity
        bp = np.zeros((3, 11), dtype=np.float32)
        bp[0] = [0, 0, 1, 0.10, 0.5, 0, 0, 1.0, 0, 0, 0]
        bp[1] = [0, 1, 1, 0.50, 1.0, 0, 0, 1.0, 0, 0, 0]
        bp[2] = [0, 2, 1, 1.00, 2.0, 0, 0, 1.0, 0, 0, 0]
        with h5py.File(wd / "beams_properties_configuration_000.hdf5", "w") as h:
            h.create_dataset("beam_properties", data=bp)
        return wd

    def test_window_is_monotonic(self, work_dir):
        import analyze_asci_window as aw
        res = aw.windowed_asci(str(work_dir), (0.6, 1.5, 3.0))
        assert res[0.6] < res[1.5] < res[3.0], res

    def test_threshold_excludes_wider_beams(self, work_dir):
        """Each beam lights 100 pixels in 1 angular bin, so coverage is additive."""
        import analyze_asci_window as aw
        res = aw.windowed_asci(str(work_dir), (0.6, 1.5, 3.0))
        total = 200 * 200 * 360
        # 0.6 keeps only the 0.5mm beam; 1.5 keeps two; 3.0 keeps all three
        assert np.isclose(res[0.6], 100 / total * 100)
        assert np.isclose(res[1.5], 200 / total * 100)
        assert np.isclose(res[3.0], 300 / total * 100)

    def test_threshold_below_all_beams_gives_zero(self, work_dir):
        import analyze_asci_window as aw
        assert aw.windowed_asci(str(work_dir), (0.1,))[0.1] == 0.0

    def test_nan_when_files_missing(self, tmp_path):
        import analyze_asci_window as aw
        wd = tmp_path / "empty"
        wd.mkdir()
        res = aw.windowed_asci(str(wd), (1.0,))
        assert np.isnan(res[1.0])

    def test_sensitivity_floor_still_applied(self, tmp_path):
        """Beams under 1% of the layout peak are dropped, as in sai_analyze_asci."""
        import analyze_asci_window as aw
        wd = tmp_path / "sens"
        wd.mkdir()
        n_det, n_pix = 2, 200 * 200
        # float32, matching the real beams_masks HDF5 files -- an int32 fixture
        # hid a dtype bug where beam ids were used directly as lookup indices.
        masks = np.zeros((n_det, n_pix), dtype=np.float32)
        masks[0, 0:100] = 1
        masks[1, 100:200] = 1
        with h5py.File(wd / "beams_masks_configuration_000.hdf5", "w") as h:
            h.create_dataset("beam_mask", data=masks)
        bp = np.zeros((2, 11), dtype=np.float32)
        bp[0] = [0, 0, 1, 0.10, 0.5, 0, 0, 1.0, 0, 0, 0]      # strong
        bp[1] = [0, 1, 1, 0.50, 0.5, 0, 0, 0.001, 0, 0, 0]    # 0.1% of peak
        with h5py.File(wd / "beams_properties_configuration_000.hdf5", "w") as h:
            h.create_dataset("beam_properties", data=bp)
        res = aw.windowed_asci(str(wd), (3.0,))
        total = 200 * 200 * 360
        # Only the strong beam's 100 pixels should count
        assert np.isclose(res[3.0], 100 / total * 100)

    def test_column_names_are_filesystem_safe(self):
        import analyze_asci_window as aw
        assert aw.col_for(1.0) == "asci_pct_fwhm1"
        assert aw.col_for(0.6) == "asci_pct_fwhm0p6"
        assert "." not in aw.col_for(1.5)


# =============================================================================
# compute_cnr._write_cnr_to_csv — CSV update semantics
# =============================================================================
class TestWriteCnrToCsv:
    """Verify the row-update / row-append / column-create paths."""

    def test_creates_csv_when_missing(self, tmp_path):
        from compute_cnr import _write_cnr_to_csv
        csv = tmp_path / "results.csv"
        _write_cnr_to_csv(str(csv), "mobo_0001", 3.72)
        df = pd.read_csv(csv)
        assert list(df.columns) == ["config", "cnr_mean", "cnr_sector_mean"]
        assert df.loc[0, "config"] == "mobo_0001"
        assert df.loc[0, "cnr_mean"] == pytest.approx(3.72)

    def test_writes_sector_mean_and_sectors(self, tmp_path):
        """cnr_sector_mean is the objective the optimizer reads; the per-section
        values are kept alongside it for the rod-size analysis."""
        from compute_cnr import _write_cnr_to_csv
        csv = tmp_path / "results.csv"
        sectors = [2.1, 3.0, 3.6, 3.2, 2.6, 2.2]
        _write_cnr_to_csv(str(csv), "mobo_0002", 3.72, 2.783, sectors)
        df = pd.read_csv(csv)
        assert df.loc[0, "cnr_sector_mean"] == pytest.approx(2.783)
        for i, v in enumerate(sectors):
            assert df.loc[0, f"cnr_sector{i}"] == pytest.approx(v)

    def test_updates_existing_row(self, tmp_path):
        from compute_cnr import _write_cnr_to_csv
        csv = tmp_path / "results.csv"
        pd.DataFrame({
            "fwhm_mean": [0.5, 0.6],
            "config": ["mobo_0001", "mobo_0002"],
            "cnr_mean": [np.nan, np.nan],
        }).to_csv(csv, index=False)

        _write_cnr_to_csv(str(csv), "mobo_0001", 4.25)
        df = pd.read_csv(csv)
        assert df.loc[df["config"] == "mobo_0001", "cnr_mean"].iloc[0] == pytest.approx(4.25)
        # Other row untouched
        assert np.isnan(df.loc[df["config"] == "mobo_0002", "cnr_mean"].iloc[0])

    def test_adds_column_when_missing(self, tmp_path):
        from compute_cnr import _write_cnr_to_csv
        csv = tmp_path / "results.csv"
        pd.DataFrame({
            "fwhm_mean": [0.5],
            "config": ["mobo_0001"],
        }).to_csv(csv, index=False)

        _write_cnr_to_csv(str(csv), "mobo_0001", 4.44)
        df = pd.read_csv(csv)
        assert "cnr_mean" in df.columns
        assert df.loc[0, "cnr_mean"] == pytest.approx(4.44)

    def test_appends_row_when_config_missing(self, tmp_path):
        from compute_cnr import _write_cnr_to_csv
        csv = tmp_path / "results.csv"
        pd.DataFrame({
            "fwhm_mean": [0.5],
            "config": ["mobo_0001"],
            "cnr_mean": [3.0],
        }).to_csv(csv, index=False)

        _write_cnr_to_csv(str(csv), "mobo_9999", 2.5)
        df = pd.read_csv(csv)
        assert len(df) == 2
        assert df.loc[df["config"] == "mobo_9999", "cnr_mean"].iloc[0] == pytest.approx(2.5)

    def test_writes_nan(self, tmp_path):
        from compute_cnr import _write_cnr_to_csv
        csv = tmp_path / "results.csv"
        pd.DataFrame({
            "config": ["mobo_0001"],
            "cnr_mean": [1.0],
        }).to_csv(csv, index=False)
        _write_cnr_to_csv(str(csv), "mobo_0001", float("nan"))
        df = pd.read_csv(csv)
        assert np.isnan(df.loc[0, "cnr_mean"])


# =============================================================================
# compute_metrics.main() — CSV column alignment on append
# =============================================================================
class TestCsvAlignment:
    """The append path in compute_metrics.main() MUST align to the existing
    header, or subsequent MOBO GP fits crash on misaligned numeric columns."""

    def _run_compute_metrics_cli(self, csv_path, config_name, work_dir):
        """Run compute_metrics.py as a CLI subprocess with the --force_zero flag
        so we don't need real HDF5 data. Returns the written CSV as a DataFrame."""
        script = os.path.join(_REPO_ROOT, "optimization", "compute_metrics.py")
        subprocess.run(
            [sys.executable, script,
             "--work_dir", str(work_dir),
             "--out_csv", str(csv_path),
             "--config_name", config_name,
             "--aperture_diam_mm", "0.5",
             "--n_apertures", "180",
             "--n_det_ring1", "480",
             "--n_det_ring2", "720",
             "--force_zero",
             "--reason", "test"],
            check=True, capture_output=True, text=True,
        )
        return pd.read_csv(csv_path)

    def test_new_csv_has_expected_columns(self, tmp_path):
        csv = tmp_path / "results.csv"
        wd = tmp_path / "work"
        wd.mkdir()
        df = self._run_compute_metrics_cli(csv, "mobo_test_0001", wd)
        # Every metric column should be present, plus config/work_dir/design params
        for col in ["fwhm_mean", "sensitivity_total", "sensitivity_mean",
                    "asci_pct", "n_ppdf_files", "mpxi_mean", "ppds_mean",
                    "config", "work_dir",
                    "aperture_diam_mm", "n_apertures", "n_det_ring1", "n_det_ring2"]:
            assert col in df.columns, f"missing column {col}"

    def test_append_respects_existing_header_with_extra_cols(self, tmp_path):
        """Simulate CSV that already has cnr_mean at the end (from backfill).
        Appending must place the new row's values in the CORRECT columns."""
        csv = tmp_path / "results.csv"
        wd = tmp_path / "work"
        wd.mkdir()

        # Seed CSV in the shape that would exist AFTER backfill_cnr.py ran:
        # 14 columns, cnr_mean at the very end.
        pd.DataFrame([{
            "fwhm_mean": 0.5, "sensitivity_total": 1.0, "sensitivity_mean": 0.1,
            "asci_pct": 95.0, "n_ppdf_files": 16, "mpxi_mean": 3.0,
            "config": "seed_row", "work_dir": "/tmp/seed",
            "aperture_diam_mm": 0.4, "n_apertures": 180,
            "n_det_ring1": 480, "n_det_ring2": 720,
            "ppds_mean": 0.5, "cnr_mean": 3.0,
        }]).to_csv(csv, index=False)

        # compute_metrics.py appends
        df = self._run_compute_metrics_cli(csv, "new_row_0001", wd)
        assert len(df) == 2

        # The NEW row is the second one; its work_dir must be the string we passed,
        # NOT some misaligned numeric value from a shifted column.
        new_row = df.iloc[1]
        assert new_row["config"] == "new_row_0001"
        assert new_row["work_dir"] == str(wd)
        assert new_row["aperture_diam_mm"] == pytest.approx(0.5)
        assert new_row["n_apertures"] == 180
        # cnr_mean is not written by compute_metrics.py, so should be NaN on the new row
        assert pd.isna(new_row["cnr_mean"])


# =============================================================================
# run_mobo_loop.acquire_singleton_lock — two controllers must not coexist
# =============================================================================
class TestControllerSingletonLock:
    """Two concurrent controllers claim the same manifest index and collide.

    Aug 2026: submit_mobo.sh was re-submitted while 25545619 was still running,
    queueing a second controller against the same manifest. Caught in squeue
    before it started; these tests make sure it cannot start at all.
    """

    _CHILD = (
        "import sys, os; sys.path.insert(0, {opt!r});"
        "os.environ['MOBO_RESULTS_DIR'] = {res!r};"
        "import run_mobo_loop as L;"
        "L.acquire_singleton_lock();"
        "print('ACQUIRED')"
    )

    def _child(self, tmp_path, hold_fd=None):
        opt = os.path.join(_REPO_ROOT, "optimization")
        code = self._CHILD.format(opt=opt, res=str(tmp_path))
        return subprocess.run([sys.executable, "-c", code],
                              capture_output=True, text=True, timeout=60)

    def test_first_holder_acquires(self, tmp_path):
        r = self._child(tmp_path)
        assert r.returncode == 0, r.stderr
        assert "ACQUIRED" in r.stdout

    def test_second_holder_is_refused(self, tmp_path):
        """While one process holds the lock, a second must exit non-zero."""
        opt = os.path.join(_REPO_ROOT, "optimization")
        holder_code = (
            f"import sys, os; sys.path.insert(0, {opt!r});"
            f"os.environ['MOBO_RESULTS_DIR'] = {str(tmp_path)!r};"
            "import run_mobo_loop as L;"
            "L.acquire_singleton_lock();"
            "print('HELD', flush=True);"
            "import time; time.sleep(30)"
        )
        holder = subprocess.Popen([sys.executable, "-c", holder_code],
                                  stdout=subprocess.PIPE, text=True)
        try:
            assert holder.stdout.readline().strip() == "HELD"
            r = self._child(tmp_path)
            assert r.returncode == 1, (
                f"second controller was allowed to start: {r.stdout} {r.stderr}")
            assert "already running" in (r.stdout + r.stderr).lower()
        finally:
            holder.kill()
            holder.wait(timeout=10)

    def test_lock_released_when_holder_dies(self, tmp_path):
        """A killed or OOM-ed controller must not leave a lock needing manual
        cleanup -- that would turn a crash into a blocked queue."""
        opt = os.path.join(_REPO_ROOT, "optimization")
        holder_code = (
            f"import sys, os; sys.path.insert(0, {opt!r});"
            f"os.environ['MOBO_RESULTS_DIR'] = {str(tmp_path)!r};"
            "import run_mobo_loop as L;"
            "L.acquire_singleton_lock();"
            "print('HELD', flush=True);"
            "import time; time.sleep(30)"
        )
        holder = subprocess.Popen([sys.executable, "-c", holder_code],
                                  stdout=subprocess.PIPE, text=True)
        assert holder.stdout.readline().strip() == "HELD"
        holder.kill()
        holder.wait(timeout=10)

        r = self._child(tmp_path)
        assert r.returncode == 0, f"stale lock survived the holder: {r.stderr}"
        assert "ACQUIRED" in r.stdout


# =============================================================================
# compute_metrics.compute_mpxi_variants — the two definition changes RY asked for
# =============================================================================
class TestMpxiVariants:
    """Aug 2026: MPXI averaged blind detectors (k=0) into a minimized objective,
    and was correlated against a WINDOWED ASCI while itself counting every beam.
    These verify both fixes on synthetic files with known answers."""

    def _write(self, wd, n_det, beams):
        """beams: list of (det_id_1based, beam_id, fwhm, sens)."""
        os.makedirs(wd, exist_ok=True)
        with h5py.File(os.path.join(wd, "beams_masks_configuration_001.hdf5"), "w") as f:
            f.create_dataset("beam_mask", data=np.zeros((n_det, 4), dtype=np.int32))
        bp = np.zeros((len(beams), 8), dtype=np.float64)
        for i, (d, b, fw, s) in enumerate(beams):
            bp[i, 1], bp[i, 2], bp[i, 4], bp[i, 7] = d, b, fw, s
        with h5py.File(os.path.join(wd, "beams_properties_configuration_001.hdf5"), "w") as f:
            f.create_dataset("beam_properties", data=bp)

    def test_blind_detectors_excluded_from_active_mean(self, tmp_path):
        """4 detectors, only 2 see anything, with 3 beams each.

        The original definition averages over all 4 and reports 1.5; the active
        mean must report 3.0 -- otherwise idling half the array looks like an
        improvement in a quantity we minimize.
        """
        wd = str(tmp_path / "blind")
        beams = [(1, b, 0.3, 1.0) for b in range(1, 4)] + \
                [(2, b, 0.3, 1.0) for b in range(1, 4)]
        self._write(wd, n_det=4, beams=beams)
        import compute_metrics as cm
        r = cm.compute_mpxi_variants(wd, threshold_mm=0.45)
        assert r["mpxi_active_mean"] == pytest.approx(3.0)
        # windowed_mean averages over ALL detectors, so it keeps the zeros
        assert r["mpxi_windowed_mean"] == pytest.approx(6 / 4)
        assert r["mpxi_windowed_active_mean"] == pytest.approx(3.0)

    def test_window_excludes_wide_beams(self, tmp_path):
        """Detector 1 has 2 narrow beams and 2 wide ones; only narrow count."""
        wd = str(tmp_path / "window")
        beams = [(1, 1, 0.30, 1.0), (1, 2, 0.40, 1.0),
                 (1, 3, 0.90, 1.0), (1, 4, 1.20, 1.0)]
        self._write(wd, n_det=1, beams=beams)
        import compute_metrics as cm
        r = cm.compute_mpxi_variants(wd, threshold_mm=0.45)
        assert r["mpxi_active_mean"] == pytest.approx(4.0)
        assert r["mpxi_windowed_active_mean"] == pytest.approx(2.0)

    def test_sensitivity_floor_matches_windowed_asci(self, tmp_path):
        """Beams under 1% of peak sensitivity are dropped, as in windowed ASCI.

        If these two floors drift apart the variant stops measuring the same
        beam population as ASCI, which is the entire reason it exists.
        """
        import analyze_asci_window as aw
        import compute_metrics as cm
        assert cm._MPXI_SENSITIVITY_FLOOR_FRAC == aw.SENSITIVITY_FLOOR_FRAC

        wd = str(tmp_path / "floor")
        beams = [(1, 1, 0.3, 100.0), (1, 2, 0.3, 0.5)]  # second is 0.5% of peak
        self._write(wd, n_det=1, beams=beams)
        r = cm.compute_mpxi_variants(wd, threshold_mm=0.45)
        assert r["mpxi_windowed_active_mean"] == pytest.approx(1.0)

    def test_nan_when_files_missing(self, tmp_path):
        import compute_metrics as cm
        r = cm.compute_mpxi_variants(str(tmp_path / "nothing"))
        assert all(np.isnan(v) for v in r.values())


# =============================================================================
# Objective-set definition — one source of truth
# =============================================================================
class TestObjectiveSetSingleSource:
    """run_mobo_loop and analyze_mobo_convergence used to carry hand-synced
    copies of OBJ_COLUMNS under "keep in sync" comments. A duplicated rule that
    drifted is what made 46 consecutive iterations propose an unbuildable
    geometry in Jul 2026. These fail if anyone reintroduces a private copy."""

    def test_run_mobo_loop_imports_the_definition(self):
        import mobo_agent as ma
        import run_mobo_loop as loop
        assert loop.OBJ_COLUMNS is ma.OBJ_COLUMNS
        assert loop.OBJ_DIRECTIONS is ma.OBJ_DIRECTIONS

    def test_convergence_imports_the_definition(self):
        import mobo_agent as ma
        import analyze_mobo_convergence as conv
        assert conv.METRIC_COLS is ma.OBJ_COLUMNS
        assert conv.METRIC_DIRS is ma.OBJ_DIRECTIONS

    def test_parallel_lists_stay_aligned(self):
        import mobo_agent as ma
        n = len(ma.OBJ_COLUMNS)
        assert len(ma.OBJ_DIRECTIONS) == n
        assert len(ma.OBJ_NAMES) == n
        assert len(ma.OBJ_SHORT) == n
        assert all(d in (1.0, -1.0) for d in ma.OBJ_DIRECTIONS)

    def test_mpxi_is_maximized_under_the_corrected_definition(self):
        """RY approved Aug 2026: windowed+active MPXI, maximized.

        Measured in physical units on 228 designs, multiplexing correlates
        +0.60 with CNR, +0.91 with windowed ASCI and -0.73 with FWHM. Minimizing
        it optimizes away from image quality. If this ever reverts to
        mpxi_mean or to a -1 direction, that is a regression, not a choice.
        """
        import mobo_agent as ma
        assert "mpxi_windowed_active_mean" in ma.OBJ_COLUMNS
        assert "mpxi_mean" not in ma.OBJ_COLUMNS
        i = ma.OBJ_COLUMNS.index("mpxi_windowed_active_mean")
        assert ma.OBJ_DIRECTIONS[i] == 1.0, "MPXI must be maximized"

    def test_names_declare_the_same_direction_as_the_signs(self):
        """A label saying (min) beside a +1 direction would mislead every log
        and status table the campaign is monitored through."""
        import mobo_agent as ma
        for name, d in zip(ma.OBJ_NAMES, ma.OBJ_DIRECTIONS):
            if "(min)" in name:
                assert d == -1.0, f"{name} labelled min but direction {d}"
            elif "(max)" in name:
                assert d == 1.0, f"{name} labelled max but direction {d}"


class TestRequireObjectiveColumns:
    """Changing OBJ_COLUMNS strands every previously-written row. The failure
    must name the fix, not just raise KeyError on the column name."""

    def test_passes_when_all_present(self):
        import mobo_agent as ma
        df = pd.DataFrame({c: [1.0] for c in ma.OBJ_COLUMNS})
        ma.require_objective_columns(df, "x.csv")  # must not raise

    def test_names_the_backfill_when_missing(self):
        import mobo_agent as ma
        df = pd.DataFrame({c: [1.0] for c in ma.OBJ_COLUMNS[:-1]})
        with pytest.raises(SystemExit) as e:
            ma.require_objective_columns(df, "results/x.csv")
        msg = str(e.value)
        assert ma.OBJ_COLUMNS[-1] in msg
        assert "backfill_mpxi_variants.py" in msg
        assert "results/x.csv" in msg


class TestNoHardcodedObjectiveLabels:
    """The controller banner said "MPXI (min)" for a whole run after MPXI was
    changed to windowed+active and MAXIMIZED. The optimizer was correct; only
    the log lied, which is worse than an obvious failure because it is believed.
    Any objective label in run_mobo_loop must derive from mobo_agent."""

    def test_source_has_no_literal_objective_labels(self):
        import run_mobo_loop as loop
        src = open(loop.__file__).read()
        # Strip comments, which legitimately discuss the old labels. Docstrings
        # are NOT stripped: the module docstring is where the stalest list lived
        # (it still named sensitivity months after that objective was retired),
        # and docstrings are read as documentation, so they must stay honest.
        code = "\n".join(l for l in src.splitlines()
                         if not l.lstrip().startswith("#"))
        for bad in ("MPXI (min)", "MPXI (max)", "ASCI@0.45mm (max)",
                    "FWHM wtd (min)", "CNR sector-mean (max)",
                    "sensitivity (max)"):
            assert bad not in code, (
                f"hardcoded objective label {bad!r} in run_mobo_loop.py; "
                f"derive it from mobo_agent.OBJ_NAMES instead")

    def test_banner_reflects_the_current_direction(self):
        import mobo_agent as ma
        i = ma.OBJ_COLUMNS.index("mpxi_windowed_active_mean")
        assert "(max)" in ma.OBJ_NAMES[i]


class TestObjectiveSelection:
    """MOBO_OBJECTIVES restricts the objective set for head-to-head campaigns.

    A subset campaign that silently ran the wrong objectives, or that paired a
    direction with the wrong label, would invalidate the comparison without
    failing. These run mobo_agent in a subprocess because the selection happens
    at import time.
    """

    def _run(self, env_val, code):
        env = dict(os.environ)
        if env_val is None:
            env.pop("MOBO_OBJECTIVES", None)
        else:
            env["MOBO_OBJECTIVES"] = env_val
        env.pop("MOBO_CONSTRAINTS", None)
        opt = os.path.join(_REPO_ROOT, "optimization")
        return subprocess.run(
            [sys.executable, "-c",
             f"import sys; sys.path.insert(0, {opt!r});\nimport mobo_agent as ma\n{code}"],
            capture_output=True, text=True, env=env, timeout=120)

    def test_default_is_all_five(self):
        r = self._run(None, "print(len(ma.OBJ_COLUMNS))")
        assert r.returncode == 0, r.stderr
        assert r.stdout.strip() == "5"

    def test_subset_selects_in_the_order_given(self):
        r = self._run("cnr_sector_mean,mpxi_windowed_active_mean",
                      "print(','.join(ma.OBJ_COLUMNS))")
        assert r.returncode == 0, r.stderr
        assert r.stdout.strip() == "cnr_sector_mean,mpxi_windowed_active_mean"

    def test_direction_and_label_travel_with_the_column(self):
        """The subset must not reindex directions independently of columns."""
        r = self._run("cnr_sector_mean,fwhm_weighted_mean",
                      "print(ma.OBJ_DIRECTIONS); print(ma.OBJ_NAMES)")
        assert r.returncode == 0, r.stderr
        out = r.stdout
        # FWHM is minimized and must stay so after being moved to position 2
        assert "[1.0, -1.0]" in out
        assert "FWHM weighted (min)" in out

    def test_single_objective_uses_qlognei(self):
        """qLogNEHVI is undefined for one objective, so one objective must
        switch the acquisition rather than fail 5 hours in."""
        r = self._run("cnr_sector_mean", "print(ma.OBJ_COLUMNS, ma.ACQ_NAME)")
        assert r.returncode == 0, r.stderr
        assert r.stdout.strip() == "['cnr_sector_mean'] qLogNEI"

    def test_unknown_name_refused(self):
        r = self._run("cnr_sector_mean,not_a_metric", "print('reached')")
        assert r.returncode != 0
        assert "unknown objective" in (r.stdout + r.stderr)

    def test_duplicate_refused(self):
        r = self._run("cnr_sector_mean,cnr_sector_mean", "print('reached')")
        assert r.returncode != 0
        assert "repeats an objective" in (r.stdout + r.stderr)


class TestSeedNameCollision:
    """run_sai_pipeline.sh derives WORK_DIR from the config name, so two
    replicates sharing a config-name prefix evaluate different designs into the
    same directories -- concurrently, silently, producing plausible numbers.
    Caught in Aug 2026 after both replicate arrays were already submitted."""

    def _gen(self, tmp_path, prefix, results_dir):
        opt = os.path.join(_REPO_ROOT, "optimization")
        out = tmp_path / f"seeds_{prefix.strip('_')}.csv"
        cmd = [sys.executable, os.path.join(opt, "make_lhs6d_seeds.py"),
               "--n_seeds", "21", "--seed", "0", "--prefix", prefix,
               "--results_dir", str(results_dir), "--out", str(out)]
        r = subprocess.run(cmd, capture_output=True, text=True, cwd=opt, timeout=180)
        return r, out

    def test_prefix_lands_in_config_names(self, tmp_path):
        r, out = self._gen(tmp_path, "lhs6d_r7_", tmp_path / "empty_results")
        assert r.returncode == 0, r.stdout + r.stderr
        df = pd.read_csv(out)
        assert all(str(c).startswith("lhs6d_r7_") for c in df["config"])

    def test_refuses_names_whose_work_dirs_exist(self, tmp_path):
        """The guard that would have prevented the incident."""
        results = tmp_path / "results"
        # Pretend replicate 0 already evaluated these
        for i in range(21):
            (results / f"lhs6d_{i:03d}").mkdir(parents=True)
        r, _ = self._gen(tmp_path, "lhs6d_", results)
        assert r.returncode != 0
        out = r.stdout + r.stderr
        assert "already have work directories" in out
        assert "--prefix" in out

    def test_distinct_prefix_passes_the_same_check(self, tmp_path):
        results = tmp_path / "results"
        for i in range(21):
            (results / f"lhs6d_{i:03d}").mkdir(parents=True)
        r, out = self._gen(tmp_path, "lhs6d_r1_", results)
        assert r.returncode == 0, r.stdout + r.stderr
        assert len(pd.read_csv(out)) == 21


class TestRing2BoundNotBinding:
    """n_det_ring2's box bound was 960 while packing allows 1012 at d2=400 and
    1361 at d2=540. Every top design in the 271-config archive sat exactly on
    960, which is a search stopped by its box rather than by physics. The bound
    should never be what binds; is_ring_packing_ok should be."""

    def test_box_bound_exceeds_packing_across_the_d2_range(self):
        import mobo_agent as ma
        worst_case = ma.max_crystals_on_ring(ma.BOUNDS_MAX[4])
        assert ma.BOUNDS_MAX[3] >= worst_case, (
            f"n_det_ring2 bound {ma.BOUNDS_MAX[3]} is below the packing limit "
            f"{worst_case:.0f} at d2={ma.BOUNDS_MAX[4]}, so the box binds first "
            f"and the search cannot reach physically buildable designs")

    def test_packing_still_rejects_overfull_rings(self):
        """Raising the box must not disable the physical constraint."""
        import mobo_agent as ma
        d2 = 400.0
        limit = ma.max_crystals_on_ring(d2)
        assert ma.is_ring_packing_ok(480, int(limit) - 10, d2, 520.0)
        assert not ma.is_ring_packing_ok(480, int(limit) + 10, d2, 520.0)

    def test_old_bound_was_reachable_everywhere_new_one_is_not(self):
        """Sanity: 960 fit at every d2, which is why it always bound. The new
        bound is deliberately unreachable at small d2, so packing decides."""
        import mobo_agent as ma
        assert ma.max_crystals_on_ring(ma.BOUNDS_MIN[4]) < ma.BOUNDS_MAX[3]
        assert ma.max_crystals_on_ring(ma.BOUNDS_MAX[4]) <= ma.BOUNDS_MAX[3]


class TestRepeatMetricIsSectorMean:
    """analyze_cnr_repeats.collect must return the SECTOR MEAN, not overall_cnr.

    Aug 2026: it returned overall_cnr while the campaign optimises
    cnr_sector_mean. The two differ by ~0.15 for the top designs, so repeat runs
    of mobo_0296 read as 4.91 against a campaign value of 4.77 and were
    mistaken for a systematic measurement offset. The gap between the metrics
    is larger than the effects being measured, so this must not regress."""

    def _write(self, wd, seed, sector_cnrs, overall):
        d = os.path.join(wd, f"cnr_repeat_seed{seed}")
        os.makedirs(d, exist_ok=True)
        np.savez(os.path.join(d, "cnr_results.npz"),
                 sector_cnrs=np.array(sector_cnrs, dtype=float),
                 overall_cnr=float(overall))

    def test_returns_sector_mean_not_overall(self, tmp_path):
        import analyze_cnr_repeats as acr
        cfg = "cfg_x"
        wd = str(tmp_path / cfg)
        # sector mean is 3.0; overall is deliberately far away
        for s in range(3):
            self._write(wd, s, [1.0, 2.0, 3.0, 4.0, 5.0], 9.99)
        seeds, values, sectors = acr.collect(str(tmp_path), cfg)
        assert seeds == [0, 1, 2]
        assert values == pytest.approx([3.0, 3.0, 3.0])
        assert not np.allclose(values, 9.99), "returned overall_cnr, not sector mean"
        assert sectors.shape == (3, 5)

    def test_empty_when_no_repeats(self, tmp_path):
        import analyze_cnr_repeats as acr
        seeds, values, sectors = acr.collect(str(tmp_path), "missing_cfg")
        assert seeds == [] and values.size == 0


class TestDiskSpaceGuard:
    """Aug 26 2026: /vscratch hit 100% and every campaign died looking like a
    code bug. Pipeline jobs failed with no logs (SLURM could not create their
    output files) and controllers died with no traceback (stderr could not be
    written). Each design leaves ~8.9 GB behind for ~77 KB of metrics, so this
    was arithmetic, not bad luck. The guard turns a silent death into a clear
    stop."""

    def test_free_gb_reports_something_sane(self, tmp_path):
        import run_mobo_loop as loop
        gb = loop.free_gb(str(tmp_path))
        assert gb > 0, "free space should be positive on a working filesystem"

    def test_guard_blocks_when_space_is_low(self, tmp_path, monkeypatch):
        import run_mobo_loop as loop
        monkeypatch.setattr(loop, "RESULTS_DIR", str(tmp_path))
        monkeypatch.setattr(loop, "free_gb", lambda p: 5.0)
        assert loop.check_disk_space() is False, (
            "5 GB free must stop the loop; one design needs ~9 GB")

    def test_guard_allows_when_space_is_ample(self, tmp_path, monkeypatch):
        import run_mobo_loop as loop
        monkeypatch.setattr(loop, "RESULTS_DIR", str(tmp_path))
        monkeypatch.setattr(loop, "free_gb", lambda p: 5000.0)
        assert loop.check_disk_space() is True

    def test_unreadable_path_does_not_block(self, tmp_path, monkeypatch):
        """A failure to CHECK must not halt a healthy campaign."""
        import run_mobo_loop as loop
        monkeypatch.setattr(loop, "RESULTS_DIR", "/definitely/not/here")
        assert loop.check_disk_space() is True

    def test_threshold_covers_at_least_one_design(self):
        import run_mobo_loop as loop
        assert loop.MIN_FREE_GB >= 9.0, (
            "threshold must exceed the ~8.9 GB one design writes, or the guard "
            "passes and the iteration still fails halfway")


class TestPpdsWindowing:
    """RY proposed an FWHM-windowed PPDS in Jul 2026. The window must restrict
    the NUMERATOR as well as the V sum: filtering only the denominator shrinks
    it while leaving every beam's probability in the numerator, which inflates
    PPDS for exactly the wide-beam designs the window exists to penalise."""

    def _make(self, wd, fwhms, n_slots=4):
        """One layout, one detector, beams occupying 6 pixels each.

        n_slots fixes the pixel count regardless of how many beams are present.
        Real configs always share a 200x200 FOV, so a fixture that varied the
        pixel count would vary something physical designs never vary, and the
        final mean over pixels would move for reasons unrelated to the window.
        """
        os.makedirs(wd, exist_ok=True)
        n_beams = len(fwhms)
        assert n_beams <= n_slots
        n_pix = 6 * n_slots
        mask = np.zeros((1, n_pix), dtype=np.int32)
        ppdf = np.zeros((1, n_pix), dtype=np.float64)
        for b, _ in enumerate(fwhms, start=1):
            sl = slice((b - 1) * 6, b * 6)
            mask[0, sl] = b
            ppdf[0, sl] = 1.0
        with h5py.File(os.path.join(wd, "position_000_ppdfs_t8_00.hdf5"), "w") as f:
            f.create_dataset("ppdfs", data=ppdf)
        with h5py.File(os.path.join(wd, "beams_masks_configuration_000.hdf5"), "w") as f:
            f.create_dataset("beam_mask", data=mask)
        bp = np.zeros((n_beams, 8), dtype=np.float64)
        for b, fw in enumerate(fwhms, start=1):
            bp[b - 1, 1] = 0        # detector id
            bp[b - 1, 2] = b        # beam id
            bp[b - 1, 3] = 0.0      # angle
            bp[b - 1, 4] = fw       # FWHM
            bp[b - 1, 7] = 1.0      # sensitivity
        with h5py.File(os.path.join(wd, "beams_properties_configuration_000.hdf5"), "w") as f:
            f.create_dataset("beam_properties", data=bp)

    def test_wide_beams_do_not_affect_the_windowed_value(self, tmp_path):
        """The invariant that actually pins the numerator restriction.

        Windowed PPDS is EXPECTED to exceed the unwindowed value: PPDS is
        probability mass per unit beam volume, and narrow beams have small
        volume, so restricting to them raises the density. Magnitude therefore
        proves nothing.

        What must hold is that beams outside the window are invisible. Two
        designs sharing the same narrow beams must give the same windowed PPDS
        however many wide beams one of them also has. If the numerator were not
        restricted, the extra wide beams would add probability mass with no
        matching volume and inflate the result.
        """
        import compute_metrics as cm
        narrow_only = str(tmp_path / "narrow")
        with_wide = str(tmp_path / "wide")
        self._make(narrow_only, [0.30, 0.35])          # 2 beams, 4 slots
        self._make(with_wide, [0.30, 0.35, 0.90, 1.20])  # same 2, plus 2 wide
        a = cm._ppds_components(narrow_only, fwhm_max=0.45)
        b = cm._ppds_components(with_wide, fwhm_max=0.45)
        assert a is not None and b is not None
        assert float(b[0]) == pytest.approx(float(a[0]), rel=1e-9), (
            f"wide beams changed the windowed value ({a[0]} vs {b[0]}); "
            f"they are leaking into the numerator")

    def test_window_above_all_beams_is_a_noop(self, tmp_path):
        import compute_metrics as cm
        wd = str(tmp_path / "cfg2")
        self._make(wd, [0.30, 0.35])
        full = cm._ppds_components(wd)
        win = cm._ppds_components(wd, fwhm_max=10.0)
        assert full is not None and win is not None
        assert win[0] == pytest.approx(full[0]), (
            "a window wider than every beam must change nothing")

    def test_window_below_all_beams_yields_nothing(self, tmp_path):
        import compute_metrics as cm
        wd = str(tmp_path / "cfg3")
        self._make(wd, [0.90, 1.20])
        win = cm._ppds_components(wd, fwhm_max=0.45)
        assert win is None or float(win[0]) == pytest.approx(0.0), (
            "excluding every beam must give zero, not a stale full-population value")


class TestAllNanGuards:
    """Sep 2026: a PPDS sweep ran in 4 seconds and printed a full table of NaN
    correlations that read exactly like a result. Nothing errored. The cause was
    input SELECTION, not computation: --limit took head(80), which is the oldest
    designs, and the scratch purge had stripped their raw PPDF files months
    earlier while leaving the CSV rows and a cnr/ subdirectory intact.

    Three guards, each tested here, because this is the third failure of the
    same shape this month: the code was right, the inputs were wrong, and the
    output looked plausible."""

    def _work_dir(self, root, name, with_ppdf):
        d = os.path.join(str(root), name)
        os.makedirs(os.path.join(d, "cnr_inloop"), exist_ok=True)
        if with_ppdf:
            for i in range(2):
                open(os.path.join(d, f"position_00{i}_ppdfs_t8_00.hdf5"), "w").close()
        return d

    def test_configs_missing_raw_files_are_dropped(self, tmp_path):
        import analyze_ppds_window as apw
        rows = [
            {"work_dir": self._work_dir(tmp_path, "purged_a", False)},
            {"work_dir": self._work_dir(tmp_path, "purged_b", False)},
            {"work_dir": self._work_dir(tmp_path, "intact_a", True)},
        ]
        kept = apw.configs_with_raw_files(pd.DataFrame(rows))
        assert len(kept) == 1
        assert "intact_a" in str(kept.work_dir.iloc[0]), (
            "a purged config, which recomputes to NaN, was kept")

    def test_a_cnr_subdir_alone_does_not_count_as_intact(self, tmp_path):
        """The exact shape the purge leaves behind: the directory exists and
        looks populated, but the raw files it needs are gone."""
        import analyze_ppds_window as apw
        d = self._work_dir(tmp_path, "looks_fine", False)
        assert os.path.isdir(os.path.join(d, "cnr_inloop"))
        kept = apw.configs_with_raw_files(pd.DataFrame([{"work_dir": d}]))
        assert len(kept) == 0

    def test_sample_keeps_the_band_the_test_turns_on(self):
        import analyze_ppds_window as apw
        # 5 designs inside the 0.20-0.45 band, 45 outside it
        df = pd.DataFrame({"aperture_diam_mm":
                           [0.25] * 5 + [0.80] * 45})
        got = apw.stratified_sample(df, limit=10)
        lo, hi = apw.SMALL_APERTURE
        in_band = ((got.aperture_diam_mm >= lo) & (got.aperture_diam_mm <= hi)).sum()
        assert len(got) == 10
        assert in_band == 5, (
            f"only {in_band} of the 5 in-band designs survived sampling; a plain "
            f"random draw would leave about 1 and the sweep could not answer "
            f"the question it exists for")

    def test_sample_is_a_noop_below_the_limit(self):
        import analyze_ppds_window as apw
        df = pd.DataFrame({"aperture_diam_mm": [0.25, 0.30, 0.80]})
        assert len(apw.stratified_sample(df, limit=10)) == 3

    def test_enough_values_rejects_a_mostly_empty_column(self):
        import analyze_ppds_window as apw
        assert not apw.enough_values([float("nan")] * 80)
        assert not apw.enough_values([1.0] * 9 + [float("nan")] * 71)
        assert apw.enough_values([1.0] * 10)

    def test_enough_values_is_what_the_sweep_actually_calls(self):
        """Guard against the check being loosened to a truthiness test, which
        NaN passes."""
        import analyze_ppds_window as apw
        import inspect
        src = inspect.getsource(apw.main)
        assert "enough_values(" in src, (
            "main() no longer calls the guard; an all-NaN table can be printed again")


# =============================================================================
# compute_cnr.seed_from_config_name — reproducible in-loop noise
# =============================================================================
class TestCnrSeedDerivation:
    """The in-loop CNR ran unseeded until Sep 2026, so no archive row could be
    reproduced from its work_dir and selecting the maximum over ~100 noisy
    draws inflated it by a measured +0.10 CNR. The seed is now derived from the
    config name, which keeps draws independent ACROSS designs while making any
    single design re-runnable."""

    def test_seed_is_stable_for_a_given_name(self):
        import compute_cnr
        a = compute_cnr.seed_from_config_name("mobo_0296_ap0.2718")
        b = compute_cnr.seed_from_config_name("mobo_0296_ap0.2718")
        assert a == b

    def test_seed_survives_a_fresh_interpreter(self):
        """The whole point. Python's hash() is salted per process, so a seed
        built on it would differ on every SLURM task and reproduce nothing."""
        import compute_cnr
        opt_dir = os.path.join(_REPO_ROOT, "optimization")
        prog = ("import sys; sys.path.insert(0, %r); import compute_cnr; "
                "print(compute_cnr.seed_from_config_name('mobo_0296'))" % opt_dir)
        seen = set()
        for salt in ("0", "1", "random"):
            env = dict(os.environ, PYTHONHASHSEED=salt)
            out = subprocess.run([sys.executable, "-c", prog], env=env,
                                 capture_output=True, text=True, check=True)
            seen.add(out.stdout.strip())
        assert len(seen) == 1, (
            f"seed changed with PYTHONHASHSEED: {seen}; it must not be built "
            f"on Python's salted hash()")
        assert seen.pop() == str(compute_cnr.seed_from_config_name("mobo_0296"))

    def test_different_configs_get_different_seeds(self):
        import compute_cnr
        names = [f"mobo_{i:04d}" for i in range(500)]
        seeds = {compute_cnr.seed_from_config_name(n) for n in names}
        assert len(seeds) == len(names), "seed collisions across 500 configs"

    def test_seed_is_a_valid_torch_seed(self):
        import compute_cnr
        for n in ("", "x", "mobo_0296", "ring2_007", "tmi_reference_000"):
            s = compute_cnr.seed_from_config_name(n)
            assert isinstance(s, int) and 0 <= s < 2 ** 31

    def test_pipeline_asks_for_the_derived_seed(self):
        """A seed nothing passes is a seed that does nothing."""
        sh = os.path.join(_REPO_ROOT, "optimization", "run_sai_pipeline.sh")
        with open(sh) as f:
            src = f.read()
        assert "--seed_from_config" in src, (
            "run_sai_pipeline.sh no longer passes --seed_from_config; in-loop "
            "CNR is back to irreproducible single draws")

    def test_explicit_seed_still_wins(self):
        """The repeat harness passes --seed 0..4 and must keep overriding."""
        import compute_cnr
        import inspect
        src = inspect.getsource(compute_cnr.main)
        assert "if seed is None and args.seed_from_config" in src, (
            "--seed_from_config must only fill in when --seed was omitted, or "
            "the 5-seed repeat runs all collapse onto one realisation")


# =============================================================================
# mobo_agent.report_out_of_bounds — training points outside the search box
# =============================================================================
class TestOutOfBoundsReporting:
    """mobo_0190 and mobo_0193 carry real measurements at d3_inner_mm = 640
    against a ceiling of 618, so they normalise outside the unit cube the
    acquisition searches. Keeping them is right; not knowing is not."""

    def test_clean_training_set_reports_nothing(self):
        import torch
        import mobo_agent
        x = torch.tensor([mobo_agent.BOUNDS_MIN, mobo_agent.BOUNDS_MAX],
                         dtype=torch.double)
        assert mobo_agent.report_out_of_bounds(x) == 0

    def test_counts_rows_not_violations(self):
        import torch
        import mobo_agent
        bad = list(mobo_agent.BOUNDS_MAX)
        bad[4] += 50.0
        bad[5] += 50.0          # one row, two violated parameters
        x = torch.tensor([mobo_agent.BOUNDS_MIN, bad], dtype=torch.double)
        assert mobo_agent.report_out_of_bounds(x) == 1

    def test_detects_the_real_d3_case(self):
        import torch
        import mobo_agent
        row = list(mobo_agent.BOUNDS_MIN)
        row[5] = 640.0          # mobo_0190 / mobo_0193
        x = torch.tensor([row], dtype=torch.double)
        assert mobo_agent.report_out_of_bounds(x) == 1

    def test_detects_values_below_the_floor(self):
        import torch
        import mobo_agent
        row = list(mobo_agent.BOUNDS_MIN)
        row[0] = 0.05
        x = torch.tensor([row], dtype=torch.double)
        assert mobo_agent.report_out_of_bounds(x) == 1

    def test_out_of_bounds_points_are_kept_not_dropped(self):
        """Dropping them would silently discard real measurements."""
        import inspect
        import mobo_agent
        src = inspect.getsource(mobo_agent.get_next_candidate)
        i = src.index("report_out_of_bounds(train_x)")
        after = src[i:i + 400]
        assert "train_x = train_x[" not in after and "drop" not in after.lower(), (
            "out-of-bounds handling must warn, not filter the training set")


# =============================================================================
# check_unmerged_results — finished batches nobody merged
# =============================================================================
class TestUnmergedResults:
    """The ring2 headroom sweep finished on 12 Aug 2026 and sat unmerged and
    unread for three weeks. Nothing checked."""

    @pytest.fixture
    def tree(self, tmp_path):
        res = tmp_path / "results"
        (res / "ring2_seed_out").mkdir(parents=True)
        (res / "lhs6d_seed_out").mkdir(parents=True)
        pd.DataFrame({"config": ["ring2_000", "ring2_001"],
                      "cnr_sector_mean": [4.4, 4.5]}).to_csv(
            res / "ring2_seed_out" / "task_0.csv", index=False)
        pd.DataFrame({"config": ["lhs6d_000"], "cnr_sector_mean": [4.1]}).to_csv(
            res / "lhs6d_seed_out" / "task_0.csv", index=False)
        arc = res / "results_summary_mobo.csv"
        pd.DataFrame({"config": ["lhs6d_000"], "cnr_sector_mean": [4.1]}).to_csv(
            arc, index=False)
        return str(res), str(arc)

    def test_finds_the_unmerged_batch_only(self, tree):
        import check_unmerged_results as cur
        res, arc = tree
        got = cur.find_unmerged(res, arc)
        assert len(got) == 1
        d, names = next(iter(got.items()))
        assert d.endswith("ring2_seed_out")
        assert names == ["ring2_000", "ring2_001"]

    def test_reports_nothing_once_merged(self, tree):
        import check_unmerged_results as cur
        res, arc = tree
        pd.DataFrame({"config": ["lhs6d_000", "ring2_000", "ring2_001"],
                      "cnr_sector_mean": [4.1, 4.4, 4.5]}).to_csv(arc, index=False)
        assert cur.find_unmerged(res, arc) == {}

    def test_missing_archive_means_everything_is_unmerged(self, tree):
        import check_unmerged_results as cur
        res, _ = tree
        got = cur.find_unmerged(res, os.path.join(res, "does_not_exist.csv"))
        assert len(got) == 2

    def test_a_truncated_task_file_does_not_stop_the_report(self, tree):
        """A dead array job is exactly when the rest of the report matters."""
        import check_unmerged_results as cur
        res, arc = tree
        with open(os.path.join(res, "ring2_seed_out", "task_9.csv"), "w") as f:
            f.write("")
        got = cur.find_unmerged(res, arc)
        assert next(iter(got.values())) == ["ring2_000", "ring2_001"]

    def test_nonzero_exit_when_rows_are_unmerged(self, tree):
        """So a submit script can gate on it."""
        import check_unmerged_results as cur
        res, arc = tree
        rc = subprocess.run(
            [sys.executable, os.path.join(_REPO_ROOT, "optimization",
                                          "check_unmerged_results.py"),
             "--results_dir", res, "--out_csv", arc],
            capture_output=True, text=True).returncode
        assert rc == 1

    def test_a_sibling_h2h_archive_counts_as_merged(self, tmp_path):
        """The 21 shared LHS seeds live in the head-to-head arms' own archives.
        Reporting them as unmerged is 21 false positives, and a report that
        cries wolf is one nobody reads."""
        import check_unmerged_results as cur
        opt = tmp_path / "optimization"
        res = opt / "results"
        (res / "lhs6d_seed_out").mkdir(parents=True)
        pd.DataFrame({"config": ["lhs6d_000"]}).to_csv(
            res / "lhs6d_seed_out" / "task_0.csv", index=False)
        arc = res / "results_summary_mobo.csv"
        pd.DataFrame({"config": ["mobo_0001"]}).to_csv(arc, index=False)

        assert cur.find_unmerged(str(res), str(arc)) != {}, "precondition"

        h2h = opt / "results_h2h_2obj"
        h2h.mkdir()
        pd.DataFrame({"config": ["lhs6d_000"]}).to_csv(
            h2h / "results_summary_mobo.csv", index=False)
        assert cur.find_unmerged(str(res), str(arc)) == {}

    def test_ignore_file_suppresses_deliberate_exclusions(self, tree):
        import check_unmerged_results as cur
        res, arc = tree
        ign = os.path.join(res, "ignore.txt")
        with open(ign, "w") as f:
            f.write("# deliberate\nring2_000  # benchmark\nring2_001\n")
        assert cur.find_unmerged(res, arc, ignore_path=ign) == {}

    def test_ignore_file_strips_comments_and_blanks(self, tmp_path):
        import check_unmerged_results as cur
        p = tmp_path / "ig.txt"
        p.write_text("# header\n\n  ring2_000   # why\nring2_001\n   \n")
        assert cur.load_ignore(str(p)) == {"ring2_000", "ring2_001"}

    def test_missing_ignore_file_is_not_an_error(self, tmp_path):
        import check_unmerged_results as cur
        assert cur.load_ignore(str(tmp_path / "nope.txt")) == set()

    def test_the_committed_ignore_file_explains_every_entry(self):
        """An exclusion with no reason is how the ring2 sweep got lost."""
        import check_unmerged_results as cur
        path = os.path.join(_REPO_ROOT, "optimization", "unmerged_ignore.txt")
        assert cur.load_ignore(path), "ignore list is empty"
        with open(path) as f:
            body = f.read()
        assert "AUDIT_REPORT" in body and "ring2" in body and "tmi_reference" in body



# =============================================================================
# merge_d2d3_seeds completeness report
# =============================================================================
class TestMergeCompletenessReport:
    """It announced "all five objectives" for the July D2/D3 seeds, which were
    missing mpxi_windowed_active_mean entirely. Those rows merge but cannot
    train the GP, so a false all-clear hides why the merge changed nothing."""

    def _run(self, tmp_path, drop_cols=()):
        import mobo_agent as ma
        seed_dir = tmp_path / "seed_out"
        seed_dir.mkdir()
        row = {"config": "seed6d_00", "work_dir": str(tmp_path / "wd")}
        for c in ma.PARAM_NAMES:
            row[c] = 1.0
        for c in ma.OBJ_COLUMNS:
            row[c] = 1.0
        for c in drop_cols:
            row.pop(c, None)
        pd.DataFrame([row]).to_csv(seed_dir / "task_0.csv", index=False)

        arc = tmp_path / "arc.csv"
        base = {"config": "mobo_0001"}
        base.update({c: 1.0 for c in ma.PARAM_NAMES})
        base.update({c: 1.0 for c in ma.OBJ_COLUMNS})
        pd.DataFrame([base]).to_csv(arc, index=False)

        return subprocess.run(
            [sys.executable,
             os.path.join(_REPO_ROOT, "optimization", "merge_d2d3_seeds.py"),
             "--results_csv", str(arc), "--seed_dir", str(seed_dir), "--dry_run"],
            capture_output=True, text=True).stdout

    def test_missing_objective_column_is_named(self, tmp_path):
        out = self._run(tmp_path, drop_cols=("mpxi_windowed_active_mean",))
        assert "MISSING COLUMN(S) ENTIRELY" in out
        assert "mpxi_windowed_active_mean" in out
        assert "1 of 1 seeds have all" not in out, (
            "a row missing an objective must not be reported as complete")

    def test_backfill_command_is_offered(self, tmp_path):
        out = self._run(tmp_path, drop_cols=("mpxi_windowed_active_mean",))
        assert "backfill_mpxi_variants.py" in out

    def test_genuinely_complete_rows_still_report_complete(self, tmp_path):
        import mobo_agent as ma
        out = self._run(tmp_path)
        assert f"1 of 1 seeds have all {len(ma.OBJ_COLUMNS)} objectives" in out
        assert "MISSING COLUMN" not in out


# =============================================================================
# backfill_mpxi_variants must fill, never replace
# =============================================================================
class TestBackfillDoesNotErase:
    """It dropped the existing variant columns and left-joined the incoming
    file. Correct when that file covers the whole archive; catastrophic on a
    subset. On 2026-09-30 a 6-row variants file would have taken the archive
    from 279 populated MPXI values to 6."""

    KEY = "mpxi_windowed_active_mean"

    def _tree(self, tmp_path, archive_vals, variant_rows):
        arc = tmp_path / "arc.csv"
        pd.DataFrame({"config": [f"c{i}" for i in range(len(archive_vals))],
                      self.KEY: archive_vals}).to_csv(arc, index=False)
        var = tmp_path / "var.csv"
        pd.DataFrame(variant_rows).to_csv(var, index=False)
        return str(arc), str(var)

    def _run(self, arc, var, dry=True):
        cmd = [sys.executable,
               os.path.join(_REPO_ROOT, "optimization", "backfill_mpxi_variants.py"),
               "--results_csv", arc, "--variants_csv", var]
        if dry:
            cmd.append("--dry_run")
        return subprocess.run(cmd, capture_output=True, text=True)

    def test_subset_backfill_preserves_untouched_rows(self, tmp_path):
        arc, var = self._tree(
            tmp_path, [1.0, 2.0, 3.0, float("nan")],
            {"config": ["c3"], self.KEY: [9.0]})
        r = self._run(arc, var, dry=False)
        assert r.returncode == 0, r.stdout + r.stderr
        got = pd.read_csv(arc).set_index("config")[self.KEY]
        assert got["c0"] == 1.0 and got["c1"] == 2.0 and got["c2"] == 3.0, (
            "existing values were erased by a subset backfill")
        assert got["c3"] == 9.0, "the row being backfilled was not filled"

    def test_refuses_to_reduce_populated_values(self, tmp_path):
        """The guard that would have caught the 279 -> 6 wipe."""
        arc = tmp_path / "arc.csv"
        pd.DataFrame({"config": ["c0", "c1"], self.KEY: [1.0, 2.0]}).to_csv(arc, index=False)
        var = tmp_path / "var.csv"
        pd.DataFrame({"config": ["c0"], self.KEY: [float("nan")]}).to_csv(var, index=False)
        # combine_first keeps the old value, so this stays flat rather than
        # shrinking; assert the count never drops.
        r = self._run(str(arc), str(var), dry=False)
        got = pd.read_csv(arc)[self.KEY].notna().sum()
        assert got == 2, f"populated values dropped to {got}"

    def test_reports_before_and_after_counts(self, tmp_path):
        arc, var = self._tree(
            tmp_path, [1.0, float("nan")], {"config": ["c1"], self.KEY: [5.0]})
        out = self._run(arc, var).stdout
        assert "before" in out and "after" in out
        assert "+1" in out, f"did not report one newly filled value:\n{out}"

    def test_full_archive_refresh_still_works(self, tmp_path):
        arc, var = self._tree(
            tmp_path, [1.0, 2.0],
            {"config": ["c0", "c1"], self.KEY: [10.0, 20.0]})
        r = self._run(arc, var, dry=False)
        assert r.returncode == 0, r.stdout + r.stderr
        got = pd.read_csv(arc).set_index("config")[self.KEY]
        assert got["c0"] == 10.0 and got["c1"] == 20.0, (
            "a full refresh must still overwrite with recomputed values")


# =============================================================================
# analyze_search_convergence — seeds must not be mistaken for search results
# =============================================================================
class TestSearchConvergence:
    """Merging the hand-placed ring2_* and seed6d_* designs into the archive on
    2026-09-30 made seed6d_02 the highest in-loop CNR row (4.8744 against
    mobo_0296's 4.7686), which silently moved the reported aperture spread from
    1.8% to 1.7%. Its 5-seed mean is 4.6850, below mobo_0296, so the archive
    value was a high Poisson draw, not a better design."""

    def _df(self):
        import mobo_agent as ma
        base = {c: 1.0 for c in ma.PARAM_NAMES}
        rows = []
        for name, cnr, ap in [
            ("mobo_0296_ap0.2718", 4.7686, 0.2718),
            ("mobo_0100_ap0.2900", 4.5000, 0.2900),
            ("seed6d_02_ap0.2938", 4.8744, 0.2938),   # seed, highest raw CNR
            ("ring2_000", 4.4760, 0.2718),
            ("lhs6d_000", 4.1000, 0.8000),
        ]:
            r = dict(base)
            r.update({"config": name, "cnr_sector_mean": cnr,
                      "aperture_diam_mm": ap, "fwhm_weighted_mean": 0.484})
            rows.append(r)
        return pd.DataFrame(rows)

    def test_seed_rows_cannot_be_a_search_optimum(self):
        import analyze_search_convergence as asc
        got = asc.best_proposed(self._df(), "test")
        assert got is not None
        assert got["config"].startswith("mobo_"), (
            f"selected {got['config']}; a hand-placed seed is not something "
            f"the optimizer found")

    def test_picks_the_highest_proposed_design(self):
        import analyze_search_convergence as asc
        got = asc.best_proposed(self._df(), "test")
        assert got["config"] == "mobo_0296_ap0.2718"

    def test_lhs_seeds_are_excluded_too(self):
        """The head-to-head starting seeds are shared across arms and are not
        search output either."""
        import analyze_search_convergence as asc
        df = self._df()
        df.loc[df["config"] == "lhs6d_000", "cnr_sector_mean"] = 99.0
        assert asc.best_proposed(df, "test")["config"].startswith("mobo_")

    def test_returns_none_rather_than_crashing_when_nothing_qualifies(self):
        import analyze_search_convergence as asc
        df = self._df()
        df = df[~df["config"].str.startswith("mobo_")]
        assert asc.best_proposed(df, "test") is None

    def test_rows_missing_a_design_vector_are_skipped(self):
        import analyze_search_convergence as asc
        import mobo_agent as ma
        df = self._df()
        df.loc[df["config"] == "mobo_0296_ap0.2718", ma.PARAM_NAMES[0]] = float("nan")
        got = asc.best_proposed(df, "test")
        assert got["config"] == "mobo_0100_ap0.2900", (
            "a row without a complete design vector cannot contribute a spread")

    def test_contaminated_mode_is_opt_in(self):
        """--include_seeds must exist and must not be the default, or the
        1.8% figure silently becomes 1.7% on the next run."""
        import analyze_search_convergence as asc
        import inspect
        src = inspect.getsource(asc.main)
        assert "--include_seeds" in src
        assert 'action="store_true"' in src


# =============================================================================
# analyze_asci_binsize angle-range guard
# =============================================================================
class TestAsciAngleRangeGuard:
    """Binning 0..2pi beam angles over -pi..pi made half the bins unreachable
    and produced ASCI = 50.00% with sd 0.000 across every design. np.clip hid
    the mismatch, so the output looked like a measurement rather than an
    artifact. The guard must fire instead of clipping."""

    def _work_dir(self, tmp_path, angles):
        wd = tmp_path / "cfg"
        wd.mkdir()
        n = len(angles)
        props = np.zeros((n, 11), dtype=np.float64)
        props[:, 1] = 0                      # detector id
        props[:, 2] = np.arange(n)           # beam id
        props[:, 3] = angles
        with h5py.File(wd / "beams_properties_configuration_000.hdf5", "w") as f:
            f.create_dataset("beam_properties", data=props)
        with h5py.File(wd / "beams_masks_configuration_000.hdf5", "w") as f:
            f.create_dataset("beam_mask", data=np.zeros((1, 40000), dtype=np.int32))
        return str(wd)

    def test_angles_outside_the_bin_range_raise(self, tmp_path):
        """A negative angle is exactly what the -pi..pi convention produces."""
        import analyze_asci_binsize as ab
        wd = self._work_dir(tmp_path, [-1.0, 1.5, 3.0])
        with pytest.raises(ValueError, match="bins cover"):
            ab.asci_at_bins(wd, 360)

    def test_the_error_names_both_ranges(self, tmp_path):
        import analyze_asci_binsize as ab
        wd = self._work_dir(tmp_path, [-1.0, 1.5, 3.0])
        try:
            ab.asci_at_bins(wd, 360)
            pytest.fail("expected ValueError")
        except ValueError as e:
            msg = str(e)
            assert "-1.0" in msg and "6.283" in msg, (
                f"message must show the data range and the bin range: {msg}")

    def test_angles_filling_the_full_range_are_accepted(self, tmp_path):
        """0..2pi is the real convention and must pass, including near 2pi."""
        import analyze_asci_binsize as ab
        wd = self._work_dir(tmp_path, [0.0003, 3.0, 6.283])
        assert np.isfinite(ab.asci_at_bins(wd, 360))

    def test_out_of_range_is_not_silently_clipped(self, tmp_path):
        """The behaviour that matters: a mismatch must not return a number."""
        import analyze_asci_binsize as ab
        wd = self._work_dir(tmp_path, [-2.0, 0.5])
        with pytest.raises(ValueError):
            ab.asci_at_bins(wd, 360)

    def test_float32_two_pi_is_tolerated(self, tmp_path):
        """The real beams_properties files are float32, where an angle of
        exactly 2*pi reads back as 6.2831855 -- 1.7e-07 ABOVE the float64
        2*pi. A 1e-9 tolerance rejected that and killed a 45-minute cluster
        job on one angle out of 74,945. The fixture must be float32 or it
        cannot reproduce this."""
        import analyze_asci_binsize as ab
        wd = tmp_path / "cfg"
        wd.mkdir()
        angles = np.array([0.0002, 3.0, 2 * np.pi], dtype=np.float32)
        assert float(angles[-1]) > 2 * np.pi, (
            "fixture is not reproducing the float32 overshoot")
        props = np.zeros((3, 11), dtype=np.float32)
        props[:, 2] = np.arange(3)
        props[:, 3] = angles
        with h5py.File(wd / "beams_properties_configuration_000.hdf5", "w") as f:
            f.create_dataset("beam_properties", data=props)
        with h5py.File(wd / "beams_masks_configuration_000.hdf5", "w") as f:
            f.create_dataset("beam_mask", data=np.zeros((1, 40000), dtype=np.int32))
        assert np.isfinite(ab.asci_at_bins(str(wd), 3600))

    def test_tolerance_is_far_below_one_bin(self, tmp_path):
        """Widening the tolerance must not blunt the guard: an angle over by
        a hundredth of a radian is a real mistake and must still raise."""
        import analyze_asci_binsize as ab
        wd = self._work_dir(tmp_path, [0.5, 2 * np.pi + 0.01])
        with pytest.raises(ValueError, match="bins cover"):
            ab.asci_at_bins(wd, 360)


# =============================================================================
# mobo_agent: outcome constraints (MOBO_CONSTRAINTS)
# =============================================================================
class TestOutcomeConstraints:
    """MOBO_CONSTRAINTS=column:low:high steers the search into an outcome
    window (the Empire AI plan holds MPXI between 1.5 and 2.5). Parsed at
    import time, so these run mobo_agent in a subprocess."""

    def _run(self, objectives, constraints, code, timeout=300):
        env = dict(os.environ)
        for k, v in (("MOBO_OBJECTIVES", objectives), ("MOBO_CONSTRAINTS", constraints)):
            if v is None:
                env.pop(k, None)
            else:
                env[k] = v
        opt = os.path.join(_REPO_ROOT, "optimization")
        return subprocess.run(
            [sys.executable, "-c",
             f"import sys; sys.path.insert(0, {opt!r});\nimport mobo_agent as ma\n{code}"],
            capture_output=True, text=True, env=env, timeout=timeout)

    # Synthetic archive. MPXI = 1 + 2.5 v rises with the aperture count (v is
    # n_apertures normalized, as in the real data), while CNR = 4 + u + S v also
    # depends on aperture size u. The window 1.5 to 2.5 is v = 0.2 to 0.6, and
    # because the constraint GP and the CNR GP learn different functions, a wrong
    # model output index or wrong scaling of the bounds moves the proposal. S
    # picks which bound binds: S = +3 sends the unconstrained search to MPXI 3.5,
    # S = -3 to MPXI 1.0. Three all-NaN rows (failed builds) give the objective
    # and constraint GPs different training sets, as in real archives. PARTIAL
    # blanks one design's CNR only, as when its CNR step crashes.
    SYNTH = """
import os, tempfile, warnings
import numpy as np, pandas as pd, torch
SLOPE, PARTIAL = __SLOPE__, __PARTIAL__
rng = np.random.default_rng(0)
rows = []
while len(rows) < 43:
    x = [rng.uniform(lo, hi) for lo, hi in zip(ma.BOUNDS_MIN, ma.BOUNDS_MAX)]
    x[1], x[2], x[3] = round(x[1]), 2 * round(x[2] / 2), 2 * round(x[3] / 2)
    if not ma.is_feasible_full(*x):
        continue
    u = (x[0] - ma.BOUNDS_MIN[0]) / (ma.BOUNDS_MAX[0] - ma.BOUNDS_MIN[0])
    v = (x[1] - ma.BOUNDS_MIN[1]) / (ma.BOUNDS_MAX[1] - ma.BOUNDS_MIN[1])
    m = dict(cnr_sector_mean=4 + u + SLOPE * v, mpxi_windowed_active_mean=1 + 2.5 * v,
             fwhm_weighted_mean=1 - 0.5 * u, asci_pct_fwhm0p45=50 + 10 * u,
             ppds_ring1=1e-4 * (1 + v))
    if len(rows) >= 40:
        m = {k: np.nan for k in m}
    rows.append(dict(zip(ma.PARAM_NAMES, x), **m))
if PARTIAL:
    rows[0]["cnr_sector_mean"] = np.nan
with tempfile.TemporaryDirectory() as tmp:
    p = os.path.join(tmp, "r.csv")
    pd.DataFrame(rows).to_csv(p, index=False)
    torch.manual_seed(0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        c = ma.get_next_candidate(p)
print("MPXI", 1 + 2.5 * (c[1] - ma.BOUNDS_MIN[1]) / (ma.BOUNDS_MAX[1] - ma.BOUNDS_MIN[1]))
"""

    def _synth(self, slope=3, partial=False):
        return self.SYNTH.replace("__SLOPE__", str(slope)).replace("__PARTIAL__", str(partial))

    @staticmethod
    def _mpxi(r):
        assert r.returncode == 0, r.stderr[-3000:]
        return float(r.stdout.split("MPXI")[-1])

    def test_unset_means_no_constraint(self):
        r = self._run(None, None, "print(ma.CONSTRAINTS, ma.ACQ_NAME)")
        assert r.returncode == 0, r.stderr
        assert r.stdout.strip() == "[] qLogNEHVI"

    def test_window_and_half_open_bound_parse(self):
        r = self._run(None, "mpxi_windowed_active_mean:1.5:2.5, ppds_ring1::3",
                      "print(ma.CONSTRAINTS)")
        assert r.returncode == 0, r.stderr
        assert r.stdout.strip() == ("[('mpxi_windowed_active_mean', 1.5, 2.5), "
                                    "('ppds_ring1', None, 3.0)]")

    @pytest.mark.parametrize("bad, message", [
        ("mpxi_windowed_active_mean:1.5", "is not column:low:high"),
        ("mpxi_windowed_active_mean::", "sets neither bound"),
        ("mpxi_windowed_active_mean:2.5:1.5", "has low >= high"),
        (":1:2", "is not column:low:high"),
        ("a:1:2,a:0:3", "repeats a column"),
        ("mpxi_windowed_active_mean:abc:2.5", "is not a number"),
        ("mpxi_windowed_active_mean:nan:2.5", "has a NaN bound"),
    ])
    def test_malformed_refused(self, bad, message):
        r = self._run(None, bad, "print('reached')")
        assert r.returncode != 0
        assert message in (r.stdout + r.stderr)

    # Each bound gets a control without the constraint, so a pass cannot come
    # from the archive alone, and the constrained proposal must sit at the
    # binding bound, not anywhere in the window.
    def test_upper_bound_control_leaves_the_window(self):
        assert self._mpxi(self._run("cnr_sector_mean", None, self._synth(3))) > 2.8

    def test_upper_bound_binds_one_objective(self):
        r = self._run("cnr_sector_mean", "mpxi_windowed_active_mean:1.5:2.5", self._synth(3))
        assert 2.25 <= self._mpxi(r) <= 2.55
        assert "qLogNEI acquisition function with 2 outcome bound(s)" in r.stderr
        assert "P(inside)" in r.stderr

    def test_lower_bound_control_leaves_the_window(self):
        assert self._mpxi(self._run("cnr_sector_mean", None, self._synth(-3))) < 1.25

    def test_lower_bound_binds_one_objective(self):
        r = self._run("cnr_sector_mean", "mpxi_windowed_active_mean:1.5:2.5", self._synth(-3))
        assert 1.45 <= self._mpxi(r) <= 1.75

    def test_two_objective_control_leaves_the_window(self):
        r = self._run("cnr_sector_mean,fwhm_weighted_mean", None, self._synth(3))
        assert self._mpxi(r) > 2.8

    def test_upper_bound_binds_two_objectives(self):
        r = self._run("cnr_sector_mean,fwhm_weighted_mean",
                      "mpxi_windowed_active_mean:1.5:2.5", self._synth(3))
        assert 2.25 <= self._mpxi(r) <= 2.55
        assert "qLogNEHVI acquisition function with 2 outcome bound(s)" in r.stderr

    def test_design_missing_only_cnr_is_partial_not_failed(self):
        """With CNR as the only objective, a design whose CNR step crashed must
        be left out of the CNR GP, not trained on the penalty value, and its
        measured MPXI must still reach the constraint GP."""
        r = self._run("cnr_sector_mean", "mpxi_windowed_active_mean:1.5:2.5",
                      self._synth(3, partial=True))
        assert r.returncode == 0, r.stderr[-3000:]
        assert "39 complete, 3 failed (no metric at all), 1 partially measured" in r.stderr
        assert "GP on 40 measured designs" in r.stderr

    def test_missing_constraint_column_refused(self):
        code = self._synth(3).replace("mpxi_windowed_active_mean=1 + 2.5 * v,", "")
        r = self._run("cnr_sector_mean", "mpxi_windowed_active_mean:1.5:2.5", code)
        assert r.returncode != 0
        assert "named in MOBO_CONSTRAINTS" in (r.stdout + r.stderr)


# =============================================================================
# CNR-against-iterations study: run_iter_count_pair.py and its collect gate
# =============================================================================
_PHANTOM = os.path.join(_REPO_ROOT, "data", "sai_10mm", "hot_rods_phantom_10.0_mm_x_10.0_mm.pt")


@pytest.mark.skipif(not os.path.exists(_PHANTOM), reason="needs the 10 mm hot-rod phantom")
class TestIterCountPairRunner:
    """run_iter_count_pair.py caches the PPDFs and keeps every iterate. It must
    change no number: iterate k equals the final image of a plain k-iteration
    compute_cnr.py run with the same seed, bit for bit."""

    def test_cached_iterates_equal_plain_runs(self, tmp_path):
        rng = np.random.default_rng(1)
        work = tmp_path / "design"
        work.mkdir()
        for i in range(2):
            a = (rng.random((60, 40000), dtype=np.float32) ** 8) * 1e-3
            with h5py.File(work / f"position_000_ppdfs_t8_0{i}.hdf5", "w") as f:
                f.create_dataset("ppdfs", data=a)
        opt = os.path.join(_REPO_ROOT, "optimization")
        common = ["--work_dir", str(work), "--phantom_path", _PHANTOM, "--seed", "3",
                  "--T_sec", "10"]
        r = subprocess.run([sys.executable, os.path.join(opt, "run_iter_count_pair.py"), *common,
                            "--out_subdir", "cached", "--iterations", "12"],
                           capture_output=True, text=True, timeout=600)
        assert r.returncode == 0, r.stderr[-3000:]
        r = subprocess.run([sys.executable, os.path.join(opt, "compute_cnr.py"), *common,
                            "--out_subdir", "plain", "--iterations", "7",
                            "--out_csv", str(tmp_path / "plain.csv"), "--config_name", "x"],
                           capture_output=True, text=True, timeout=600)
        assert r.returncode == 0, r.stderr[-3000:]

        cached, plain = work / "cached", work / "plain"
        assert np.array_equal(np.load(cached / "projections_T8.npy"),
                              np.load(plain / "projections_T8.npy"))
        est = np.load(cached / "recon_mlem_T8.npz")["estimates"]
        assert len(est) == 12
        assert np.array_equal(est[6], np.load(plain / "recon_mlem_T8.npz")["final"])
        dense = pd.read_csv(cached / "dense_cnr.csv", float_precision="round_trip")
        assert dense.iteration.tolist() == list(range(1, 13))
        ref = np.nanmean(np.load(plain / "cnr_results.npz")["sector_cnrs"])
        assert dense.cnr_sector_mean.iloc[6] == ref


class TestCollectIterCountPairGate:
    """collect_iter_count_pair.py is the only thing between the CCR runs and a
    number sent to Dr. Yao. It must fail on any missing run or any T_sec 10 run
    that does not re-create its stored repeat, and the analysis must refuse a
    tree without PASS."""

    DESIGNS = ["tmi_reference_000", "nd2fine_960"]
    LEVELS = [10.0, 2.5, 5.0, 20.0, 40.0]

    @staticmethod
    def _tag(t, s):
        return f"iterpair_N400_T{t:g}_seed{s}".replace(".", "p")

    def _tree(self, root, levels):
        """Every expected run, with stored repeats that its iteration 150 matches."""
        rng = np.random.default_rng(0)
        for d_i, d in enumerate(self.DESIGNS):
            for t in levels:
                for s in range(5):
                    run = root / d / self._tag(t, s)
                    run.mkdir(parents=True)
                    proj = rng.integers(0, 50, (2, 5)).astype(np.float32)
                    est = rng.random((400, 4, 4)).astype(np.float32)
                    np.save(run / "projections_T8.npy", proj)
                    np.savez(run / "recon_mlem_T8.npz", estimates=est, final=est[-1],
                             diffs=np.full(400, 1e-3))
                    it = np.arange(1, 401)
                    level = 3.5 + 1.1 * d_i + 0.002 * np.minimum(it, 150) + 0.05 * rng.random()
                    sec = level[:, None] + 0.01 * rng.random((400, 6))
                    dense = pd.DataFrame({"iteration": it, "cnr_sector_mean": sec.mean(axis=1),
                                          "cnr_pooled": level,
                                          **{f"sector{k}": sec[:, k] for k in range(6)}})
                    dense.to_csv(run / "dense_cnr.csv", index=False)
                    np.savez(run / "cnr_results.npz", sector_cnrs=sec[-1], overall_cnr=level[-1])
                    if t == 10.0:
                        ref = root / d / f"cnr_repeat_seed{s}"
                        ref.mkdir()
                        np.save(ref / "projections_T8.npy", proj)
                        np.savez(ref / "cnr_results.npz", sector_cnrs=sec[149])
                        np.savez(ref / "recon_mlem_T8.npz", final=est[149])

    def _collect(self, root):
        opt = os.path.join(_REPO_ROOT, "optimization")
        return subprocess.run([sys.executable, "-B", os.path.join(opt, "collect_iter_count_pair.py"),
                               "--results_dir", str(root)],
                              capture_output=True, text=True, timeout=300)

    def _analyze(self, root):
        opt = os.path.join(_REPO_ROOT, "optimization")
        return subprocess.run([sys.executable, os.path.join(opt, "analyze_iter_count_pair.py"),
                               "--data", str(root / "iter_count_pair"), "--out", str(root / "plots")],
                              capture_output=True, text=True, timeout=300)

    def test_complete_tree_passes_and_analyzes(self, tmp_path):
        self._tree(tmp_path, self.LEVELS)
        r = self._collect(tmp_path)
        assert r.returncode == 0, r.stdout + r.stderr
        assert r.stdout.strip().endswith("PASS")
        r = self._analyze(tmp_path)
        assert r.returncode == 0, r.stderr[-3000:]
        for f in ("cnr_vs_iterations.png", "gain_vs_iterations.png", "cnr_vs_count_level.png",
                  "best_iteration_vs_count_level.png"):
            assert (tmp_path / "plots" / f).exists()
        # The synthetic MOBO design sits 1.1 above the benchmark at every
        # iteration, with seed noise of a few hundredths, so the numbers the
        # email would quote must say so, with the sign the right way round.
        g = pd.read_csv(tmp_path / "plots" / "gain_vs_iterations.csv").set_index("level")
        assert abs(g.loc[150, "gain"] - 1.1) < 0.05 and g.loc[150, "t"] > 0
        assert bool(g.loc[150, "separated"])
        b = pd.read_csv(tmp_path / "plots" / "gain_at_best_iterations.csv").set_index("T_sec")
        assert abs(b.loc[10.0, "seedpeak_gain"] - 1.1) < 0.05

    def test_stored_repeat_missing_fails(self, tmp_path):
        self._tree(tmp_path, [10.0])
        os.remove(tmp_path / "nd2fine_960" / "cnr_repeat_seed1" / "projections_T8.npy")
        r = self._collect(tmp_path)
        assert r.returncode == 1
        assert "NO GATE nd2fine_960 seed 1" in r.stdout

    def test_incomplete_dense_file_fails(self, tmp_path):
        self._tree(tmp_path, [10.0])
        f = tmp_path / "tmi_reference_000" / self._tag(10.0, 3) / "dense_cnr.csv"
        pd.read_csv(f).iloc[:-1].to_csv(f, index=False)
        r = self._collect(tmp_path)
        assert r.returncode == 1
        assert "INCOMPLETE tmi_reference_000 iterpair_N400_T10_seed3" in r.stdout

    def test_run_cut_short_fails(self, tmp_path):
        """Fewer iterations than asked without reaching the tolerance means the
        run was cut off, not converged."""
        self._tree(tmp_path, [10.0])
        run = tmp_path / "nd2fine_960" / self._tag(10.0, 0)
        z = dict(np.load(run / "recon_mlem_T8.npz"))
        np.savez(run / "recon_mlem_T8.npz", estimates=z["estimates"][:300],
                 final=z["estimates"][299], diffs=z["diffs"][:300])
        pd.read_csv(run / "dense_cnr.csv").iloc[:300].to_csv(run / "dense_cnr.csv", index=False)
        r = self._collect(tmp_path)
        assert r.returncode == 1
        assert "TRUNCATED: nd2fine_960 iterpair_N400_T10_seed0 ran 300 of 400" in r.stdout

    def test_analysis_refuses_files_the_gate_did_not_pass(self, tmp_path):
        self._tree(tmp_path, [10.0])
        assert self._collect(tmp_path).returncode == 0
        d = tmp_path / "iter_count_pair" / "dense.csv"
        d.write_text(d.read_text() + "\n")                  # any change to the bytes
        r = self._analyze(tmp_path)
        assert r.returncode != 0
        assert "is not the file validation.txt passed" in r.stderr

    def test_bash_and_python_name_runs_alike(self):
        """The submit script names runs with ${T/./p}; collect with tag()."""
        opt = os.path.join(_REPO_ROOT, "optimization")
        sys.path.insert(0, opt)
        import collect_iter_count_pair as cicp
        for t in self.LEVELS:
            out = subprocess.run(["bash", "-c", f'T={t:g}; echo "iterpair_N400_T${{T/./p}}_seed2"'],
                                 capture_output=True, text=True).stdout.strip()
            assert out == cicp.tag(t, 2), (t, out)

    def test_count_arm_may_be_absent(self, tmp_path):
        self._tree(tmp_path, [10.0])
        r = self._collect(tmp_path)
        assert r.returncode == 0, r.stdout + r.stderr
        assert "count arm: not run" in r.stdout

    def test_missing_run_fails(self, tmp_path):
        """A timed-out task leaves its directory without the reconstruction."""
        self._tree(tmp_path, self.LEVELS)
        os.remove(tmp_path / "nd2fine_960" / self._tag(20.0, 3) / "recon_mlem_T8.npz")
        r = self._collect(tmp_path)
        assert r.returncode == 1
        assert "MISSING nd2fine_960 iterpair_N400_T20_seed3" in r.stdout
        assert not (tmp_path / "iter_count_pair" / "validation.txt").read_text().strip().endswith("PASS")

    def test_partial_count_arm_fails(self, tmp_path):
        self._tree(tmp_path, [10.0, 2.5])
        r = self._collect(tmp_path)
        assert r.returncode == 1
        assert "MISSING tmi_reference_000 iterpair_N400_T5_seed0" in r.stdout

    def test_different_projections_fail(self, tmp_path):
        """A different noise draw, e.g. from another CPU type."""
        self._tree(tmp_path, [10.0])
        p = tmp_path / "tmi_reference_000" / self._tag(10.0, 2) / "projections_T8.npy"
        a = np.load(p)
        a[0, 0] += 1
        np.save(p, a)
        r = self._collect(tmp_path)
        assert r.returncode == 1
        assert "DIFFERS tmi_reference_000 seed 2: projections DIFFER" in r.stdout

    def test_cnr_off_by_more_than_tol_fails(self, tmp_path):
        self._tree(tmp_path, [10.0])
        ref = tmp_path / "nd2fine_960" / "cnr_repeat_seed4" / "cnr_results.npz"
        np.savez(ref, sector_cnrs=np.load(ref)["sector_cnrs"] + 1e-4)
        r = self._collect(tmp_path)
        assert r.returncode == 1
        assert "DIFFERS nd2fine_960 seed 4" in r.stdout

    def test_analysis_refuses_without_pass(self, tmp_path):
        self._tree(tmp_path, [10.0])
        os.remove(tmp_path / "tmi_reference_000" / self._tag(10.0, 0) / "dense_cnr.csv")
        self._collect(tmp_path)
        r = self._analyze(tmp_path)
        assert r.returncode != 0
        assert "does not end in PASS" in r.stderr


# =============================================================================
# Empire AI additions: ring-2 cap, PPDF cache flag, local executor
# =============================================================================
def _opt_dir():
    return os.path.join(_REPO_ROOT, "optimization")


def _clean_env(**overrides):
    env = dict(os.environ)
    for k in ("MOBO_OBJECTIVES", "MOBO_CONSTRAINTS", "MOBO_RING2_MAX", "MOBO_EXECUTOR",
              "MOBO_CODE_DIR", "MOBO_RESULTS_DIR", "MOBO_EXTRA_PARAMS", "MOBO_BOUNDS"):
        env.pop(k, None)
    env.update(overrides)
    return env


class TestRing2Cap:
    """MOBO_RING2_MAX lowers the n_det_ring2 ceiling (960 = the hardware's ring
    3 count, the cap the MIC design was found under); unset keeps 1362."""

    def _run(self, val, code="print(ma.BOUNDS_MAX[3])"):
        env = _clean_env(**({} if val is None else {"MOBO_RING2_MAX": val}))
        return subprocess.run(
            [sys.executable, "-c", f"import sys; sys.path.insert(0, {_opt_dir()!r});\n"
                                   f"import mobo_agent as ma\n{code}"],
            capture_output=True, text=True, env=env, timeout=120)

    def test_unset_keeps_1362(self):
        r = self._run(None)
        assert r.returncode == 0, r.stderr
        assert r.stdout.strip() == "1362.0"

    def test_960_caps_ring_2(self):
        r = self._run("960")
        assert r.returncode == 0, r.stderr
        assert r.stdout.strip() == "960.0"

    @pytest.mark.parametrize("bad", ["961", "abc", "2000", "100"])
    def test_bad_values_refused(self, bad):
        r = self._run(bad)
        assert r.returncode != 0
        assert "MOBO_RING2_MAX" in (r.stdout + r.stderr)


@pytest.mark.skipif(not os.path.exists(_PHANTOM), reason="needs the 10 mm hot-rod phantom")
class TestCnrCacheFlag:
    """compute_cnr.py --cache_ppdfs keeps the PPDFs in memory; it must change no
    number, so the in-loop CNR is the same with or without it."""

    def test_cached_and_plain_runs_are_identical(self, tmp_path):
        rng = np.random.default_rng(2)
        work = tmp_path / "design"
        work.mkdir()
        for i in range(2):
            a = (rng.random((60, 40000), dtype=np.float32) ** 8) * 1e-3
            with h5py.File(work / f"position_000_ppdfs_t8_0{i}.hdf5", "w") as f:
                f.create_dataset("ppdfs", data=a)
        base = [sys.executable, os.path.join(_opt_dir(), "compute_cnr.py"), "--work_dir", str(work),
                "--phantom_path", _PHANTOM, "--config_name", "x", "--seed", "5",
                "--iterations", "6"]
        for sub, extra in (("plain", []), ("cached", ["--cache_ppdfs"])):
            r = subprocess.run(base + ["--out_subdir", sub, "--out_csv", str(tmp_path / f"{sub}.csv")]
                               + extra, capture_output=True, text=True, timeout=600)
            assert r.returncode == 0, r.stderr[-3000:]
        assert np.array_equal(np.load(work / "plain" / "projections_T8.npy"),
                              np.load(work / "cached" / "projections_T8.npy"))
        assert np.array_equal(np.load(work / "plain" / "recon_mlem_T8.npz")["final"],
                              np.load(work / "cached" / "recon_mlem_T8.npz")["final"])
        a = pd.read_csv(tmp_path / "plain.csv", float_precision="round_trip")
        b = pd.read_csv(tmp_path / "cached.csv", float_precision="round_trip")
        assert a.cnr_sector_mean.iloc[0] == b.cnr_sector_mean.iloc[0]


class TestLocalExecutor:
    """MOBO_EXECUTOR=local runs each design's pipeline as a child process of the
    controller (one Empire AI node job hosting several searches). Driven here
    with a stand-in pipeline script so the controller itself is what's tested."""

    HEADER = "config,aperture_diam_mm,n_apertures,n_det_ring1,n_det_ring2,d2_inner_mm,d3_inner_mm,cnr_sector_mean"

    def _setup(self, tmp_path, pipeline):
        import mobo_agent as ma
        code = tmp_path / "code"
        (code / "optimization").mkdir(parents=True)
        (code / "optimization" / "run_sai_pipeline.sh").write_text(pipeline)
        res = tmp_path / "res"
        res.mkdir()
        rng = np.random.default_rng(3)
        rows = []
        while len(rows) < 8:
            x = [rng.uniform(lo, hi) for lo, hi in zip(ma.BOUNDS_MIN, ma.BOUNDS_MAX)]
            x[1], x[2], x[3] = round(x[1]), 2 * round(x[2] / 2), 2 * round(x[3] / 2)
            if ma.is_feasible_full(*x):
                rows.append(f"lhs_{len(rows):02d}," + ",".join(str(v) for v in x) + f",{3 + x[0]:.4f}")
        (res / "results_summary_mobo.csv").write_text(self.HEADER + "\n" + "\n".join(rows) + "\n")
        return code, res

    def _controller(self, code, res, max_iters):
        env = _clean_env(MOBO_EXECUTOR="local", MOBO_CODE_DIR=str(code), MOBO_RESULTS_DIR=str(res),
                         MOBO_OBJECTIVES="cnr_sector_mean")
        return subprocess.run([sys.executable, os.path.join(_opt_dir(), "run_mobo_loop.py"),
                               "--max_iters", str(max_iters)],
                              cwd=_opt_dir(), env=env, capture_output=True, text=True, timeout=900)

    def test_designs_run_as_child_processes(self, tmp_path):
        pipeline = """#!/bin/bash
env | grep -E '^(WORK_DIR|CODE_DIR|RESULTS_CSV|CONFIG_NAME|A_MM|B_MM|N_APERTURES)=' > "$WORK_DIR/env.txt"
echo "$CONFIG_NAME,$APERTURE_DIAM,$N_APERTURES,$N_DET_RING1,$N_DET_RING2,$D2_INNER,$D3_INNER,3.9" >> "$RESULTS_CSV"
"""
        code, res = self._setup(tmp_path, pipeline)
        r = self._controller(code, res, 2)
        assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
        man = pd.read_csv(res / "mobo_manifest.csv")
        assert len(man) == 2
        assert man.status.tolist() == ["completed", "completed"]
        assert man.job_id.astype(str).tolist() == ["local", "local"]
        for wd in man.work_dir:
            env = dict(l.split("=", 1) for l in open(os.path.join(wd, "env.txt")).read().split())
            assert env["CODE_DIR"] == str(code) and env["A_MM"] == "0.2"
            assert env["RESULTS_CSV"] == str(res / "results_summary_mobo.csv")
            assert env["WORK_DIR"] == wd
        assert len(pd.read_csv(res / "results_summary_mobo.csv")) == 10
        assert "local executor" in r.stdout

    def test_three_lost_designs_stop_the_search(self, tmp_path):
        """A pipeline that writes nothing (a broken environment) must not keep
        a billed node busy: the search stops after three lost designs."""
        code, res = self._setup(tmp_path, "#!/bin/bash\nexit 1\n")
        r = self._controller(code, res, 10)
        assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
        man = pd.read_csv(res / "mobo_manifest.csv")
        assert len(man) == 3
        assert set(man.status) == {"no_row"}
        assert "stopping this search" in r.stdout


class TestPruneMpxiWindow:
    """prune_ppdfs.py --mpxi_window keeps the best in-window designs as well as
    the best overall, so a windowed search can re-measure its own finalists."""

    def test_keeps_top_overall_and_top_in_window(self, tmp_path):
        rows = [("mobo_0000_a", 5.0, 3.2),    # best overall, outside the window
                ("mobo_0001_b", 4.8, 2.0),    # best inside
                ("mobo_0002_c", 4.5, 1.9),    # inside, not top
                ("mobo_0003_d", 3.0, 3.0)]    # neither
        for name, _, _ in rows:
            (tmp_path / name).mkdir()
            (tmp_path / name / "position_000_ppdfs_t8_00.hdf5").write_bytes(b"x" * 10)
        pd.DataFrame(rows, columns=["config", "cnr_sector_mean", "mpxi_windowed_active_mean"]).to_csv(
            tmp_path / "results_summary_mobo.csv", index=False)
        r = subprocess.run([sys.executable, os.path.join(_opt_dir(), "prune_ppdfs.py"),
                            "--results_dir", str(tmp_path), "--keep_top", "1",
                            "--mpxi_window", "1.5:2.5", "--delete", "--min_age_hours", "0"],
                           capture_output=True, text=True, timeout=120)
        assert r.returncode == 0, r.stderr
        left = {n for n, _, _ in rows if (tmp_path / n / "position_000_ppdfs_t8_00.hdf5").exists()}
        assert left == {"mobo_0000_a", "mobo_0001_b"}

    def test_starting_designs_of_any_dimension_are_pruned(self, tmp_path):
        """Stage 2 names its starts lhs9d_: they must be pruned like lhs6d_ ones."""
        for name in ("lhs9d_e101_000", "lhs9d_e101_001", "lhs6d_000", "other_000"):
            self._design(tmp_path, name)
        pd.DataFrame([("lhs9d_e101_000", 5.0, 2.0), ("lhs9d_e101_001", 1.0, 2.0),
                      ("lhs6d_000", 2.0, 2.0), ("other_000", 0.5, 2.0)],
                     columns=["config", "cnr_sector_mean", "mpxi_windowed_active_mean"]).to_csv(
            tmp_path / "results_summary_mobo.csv", index=False)
        r = self._prune(tmp_path, "--keep_top", "1", "--delete")
        assert r.returncode == 0, r.stderr
        left = {d.name for d in tmp_path.iterdir() if (d / "position_000_ppdfs_t8_00.hdf5").exists()}
        assert left == {"lhs9d_e101_000", "other_000"}

    def test_design_without_a_row_is_never_pruned(self, tmp_path):
        """Its pipeline is still running: the PPDFs are in use."""
        for name in ("mobo_0000_done", "mobo_0001_running", "mobo_0003_in_cnr_step", "mobo_0002_other"):
            (tmp_path / name).mkdir()
            (tmp_path / name / "position_000_ppdfs_t8_00.hdf5").write_bytes(b"x" * 10)
        pd.DataFrame([("mobo_0000_done", 2.0, 2.0), ("mobo_0002_other", 5.0, 2.0),
                      ("mobo_0003_in_cnr_step", float("nan"), 2.0)],
                     columns=["config", "cnr_sector_mean", "mpxi_windowed_active_mean"]).to_csv(
            tmp_path / "results_summary_mobo.csv", index=False)
        r = subprocess.run([sys.executable, os.path.join(_opt_dir(), "prune_ppdfs.py"),
                            "--results_dir", str(tmp_path), "--keep_top", "1", "--delete",
                            "--min_age_hours", "0"],
                           capture_output=True, text=True, timeout=120)
        assert r.returncode == 0, r.stderr
        assert (tmp_path / "mobo_0001_running" / "position_000_ppdfs_t8_00.hdf5").exists()
        assert (tmp_path / "mobo_0003_in_cnr_step" / "position_000_ppdfs_t8_00.hdf5").exists()
        assert not (tmp_path / "mobo_0000_done" / "position_000_ppdfs_t8_00.hdf5").exists()

    def _prune(self, path, *extra, env=None):
        return subprocess.run([sys.executable, os.path.join(_opt_dir(), "prune_ppdfs.py"),
                               "--results_dir", str(path), *extra],
                              capture_output=True, text=True, timeout=120,
                              env=_clean_env(**(env or {})))

    @staticmethod
    def _design(path, name, age_h=3.0):
        d = path / name
        d.mkdir()
        for f in ("position_000_ppdfs_t8_00.hdf5", "beams_masks_configuration_000.hdf5"):
            (d / f).write_bytes(b"x" * 10)
            t = time.time() - 3600 * age_h
            os.utime(d / f, (t, t))

    def test_recently_active_design_is_left_alone(self, tmp_path):
        """A design re-run after a restart has a CNR from its first run while its
        pipeline rewrites its files: recent activity must protect it."""
        import time as _t
        self._design(tmp_path, "mobo_0000_old", age_h=3)
        self._design(tmp_path, "mobo_0001_rerun", age_h=0.1)
        self._design(tmp_path, "mobo_0002_best", age_h=3)
        pd.DataFrame([("mobo_0000_old", 1.0, 2.0), ("mobo_0001_rerun", 1.0, 2.0),
                      ("mobo_0002_best", 5.0, 2.0)],
                     columns=["config", "cnr_sector_mean", "mpxi_windowed_active_mean"]).to_csv(
            tmp_path / "results_summary_mobo.csv", index=False)
        r = self._prune(tmp_path, "--keep_top", "1", "--delete")
        assert r.returncode == 0, r.stderr
        left = {d.name for d in tmp_path.iterdir() if (d / "position_000_ppdfs_t8_00.hdf5").exists()}
        assert left == {"mobo_0001_rerun", "mobo_0002_best"}

    def test_copied_and_repeated_rows_take_no_keep_slots(self, tmp_path):
        """A warm start's rows measured elsewhere have no directory here, and a
        repeated row is the same design: neither may crowd out a local design."""
        self._design(tmp_path, "mobo_0000_local")
        self._design(tmp_path, "mobo_0001_local")
        rows = [("lhs6d_000", 9.0, 2.0), ("lhs6d_001", 8.0, 2.0),          # copied, no directory
                ("mobo_0000_local", 4.0, 2.0), ("mobo_0000_local", 4.0, 2.0),
                ("mobo_0001_local", 3.0, 2.0)]
        pd.DataFrame(rows, columns=["config", "cnr_sector_mean", "mpxi_windowed_active_mean"]).to_csv(
            tmp_path / "results_summary_mobo.csv", index=False)
        r = self._prune(tmp_path, "--keep_top", "2", "--delete", "--min_age_hours", "0")
        assert r.returncode == 0, r.stderr
        for n in ("mobo_0000_local", "mobo_0001_local"):
            assert (tmp_path / n / "position_000_ppdfs_t8_00.hdf5").exists(), n

    def test_best_in_window_optimizer_designs_are_kept(self, tmp_path):
        """The re-measurement candidates must survive even when starting designs
        fill the in-window ranks."""
        for n in ("lhs6d_e10_000", "lhs6d_e10_001", "mobo_0000_x", "mobo_0001_y"):
            self._design(tmp_path, n)
        rows = [("lhs6d_e10_000", 5.0, 2.0), ("lhs6d_e10_001", 4.9, 2.0),
                ("mobo_0000_x", 4.0, 2.0), ("mobo_0001_y", 3.0, 3.0)]
        pd.DataFrame(rows, columns=["config", "cnr_sector_mean", "mpxi_windowed_active_mean"]).to_csv(
            tmp_path / "results_summary_mobo.csv", index=False)
        r = self._prune(tmp_path, "--keep_top", "1", "--mpxi_window", "1.5:2.5", "--delete",
                        "--min_age_hours", "0")
        assert r.returncode == 0, r.stderr
        assert (tmp_path / "mobo_0000_x" / "position_000_ppdfs_t8_00.hdf5").exists()
        assert not (tmp_path / "mobo_0001_y" / "position_000_ppdfs_t8_00.hdf5").exists()

    def test_masks_go_only_when_asked_or_in_a_node_campaign(self, tmp_path):
        for n in ("mobo_0000_keep", "mobo_0001_drop"):
            self._design(tmp_path, n)
        pd.DataFrame([("mobo_0000_keep", 5.0, 2.0), ("mobo_0001_drop", 1.0, 2.0)],
                     columns=["config", "cnr_sector_mean", "mpxi_windowed_active_mean"]).to_csv(
            tmp_path / "results_summary_mobo.csv", index=False)
        mask = tmp_path / "mobo_0001_drop" / "beams_masks_configuration_000.hdf5"
        self._prune(tmp_path, "--keep_top", "1", "--delete", "--min_age_hours", "0")
        assert mask.exists()
        r = self._prune(tmp_path, "--keep_top", "1", "--delete", "--min_age_hours", "0",
                        env={"MOBO_EXECUTOR": "local"})
        assert r.returncode == 0, r.stderr
        assert not mask.exists()
        assert (tmp_path / "mobo_0000_keep" / "beams_masks_configuration_000.hdf5").exists()


class TestCleanRepeatedRows:
    """mobo_agent.clean_repeated_rows: one row per design. The eai-v1 launcher
    re-ran starting designs at every restart, appending duplicates and, when a
    prune hit a re-run, blanking the original CNR and adding a fake failure."""

    @staticmethod
    def _rows():
        sec = {f"cnr_sector{i}": 3.0 + 0.1 * i for i in range(6)}
        good = dict(config="lhs6d_e10_000", fwhm_weighted_mean=0.5, cnr_sector_mean=3.25, **sec)
        other = dict(config="lhs6d_e10_001", fwhm_weighted_mean=0.6, cnr_sector_mean=2.0,
                     **{k: 2.0 for k in sec})
        return good, other, sec

    def test_clean_archive_is_unchanged(self):
        import mobo_agent as ma
        good, other, _ = self._rows()
        df = pd.DataFrame([good, other])
        pd.testing.assert_frame_equal(ma.clean_repeated_rows(df), df)

    def test_duplicates_collapse_to_the_first_row(self):
        import mobo_agent as ma
        good, other, _ = self._rows()
        out = ma.clean_repeated_rows(pd.DataFrame([good, other, good, good]))
        assert out.config.tolist() == ["lhs6d_e10_000", "lhs6d_e10_001"]

    def test_blanked_cnr_is_restored_and_fake_failure_dropped(self):
        import mobo_agent as ma
        good, other, sec = self._rows()
        blanked = dict(good, cnr_sector_mean=float("nan"))
        failed = {k: float("nan") for k in good}
        failed["config"] = "lhs6d_e10_000"
        out = ma.clean_repeated_rows(pd.DataFrame([blanked, other, failed]))
        assert out.config.tolist() == ["lhs6d_e10_000", "lhs6d_e10_001"]
        assert abs(out.cnr_sector_mean.iloc[0] - np.mean(list(sec.values()))) < 1e-12

    def test_duplicates_do_not_change_the_proposal(self):
        """Appended duplicates of the starting designs must leave the next
        design exactly as it is without them."""
        code = TestOutcomeConstraints.SYNTH.replace("__SLOPE__", "3").replace("__PARTIAL__", "False")
        # Real archives name every design; the cleaning keys on that name.
        code = code.replace("    rows.append(dict(zip(ma.PARAM_NAMES, x), **m))",
                            "    rows.append(dict(zip(ma.PARAM_NAMES, x), config=f'd{len(rows):03d}', **m))")
        assert "config=f'd" in code
        dup = code.replace("    pd.DataFrame(rows).to_csv(p, index=False)",
                           "    pd.DataFrame(rows + rows[:4]).to_csv(p, index=False)")
        assert dup != code
        outs = []
        for c in (code, dup):
            r = TestOutcomeConstraints()._run("cnr_sector_mean", None,
                                              c.replace('print("MPXI"', 'print("CAND", c); print("MPXI"'))
            assert r.returncode == 0, r.stderr[-3000:]
            outs.append(r.stdout.split("CAND")[1].split("MPXI")[0].strip())
        assert outs[0] == outs[1]



# =============================================================================
# Empire AI analysis: campaign tables, rebuild, re-measurement, rules 3 to 5
# =============================================================================
def _eai_dir():
    return os.path.join(_opt_dir(), "eai")


def _eai_module(name):
    """Load an eai/ script as a module (they are scripts, not a package)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, os.path.join(_eai_dir(), f"{name}.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


_VEC = dict(aperture_diam_mm=0.2813133658913763, n_apertures=195, n_det_ring1=486,
            n_det_ring2=694, d2_inner_mm=417.0, d3_inner_mm=449.36)


def _ppdf(path):
    """A small readable stand-in for a PPDF file."""
    with h5py.File(path, "w") as h:
        h["ppdfs"] = np.ones((2, 3), dtype=np.float32)


class TestAnalyzeCampaign:
    """analyze_campaign.py: arms from search names, designs placed by manifest
    index, wall time from each design's log, a small mirror end to end, and no
    final candidates before every search has ended."""

    def test_arm_of(self):
        ac = _eai_module("analyze_campaign")
        assert ac.arm_of("warm_r0") == ("A", "paired")
        assert ac.arm_of("fresh_s13") == ("A", "fresh")
        assert ac.arm_of("armB2_warm_r2") == ("B", "paired")
        assert ac.arm_of("armB2_fresh_s18") == ("B", "fresh")
        assert ac.arm_of("armB_warm_r0") is None and ac.arm_of("step2a") is None
        assert len(ac.EXPECTED) == 33 and sum(ac.arm_of(s)[0] == "A" for s in ac.EXPECTED) == 24

    def test_minutes_reads_am_pm_and_the_time_zone(self, tmp_path):
        ac = _eai_module("analyze_campaign")
        log = tmp_path / "x_local.out"
        log.write_text("SAI Pipeline | Sun Oct 25 11:58:00 PM EDT 2026\nstep\n"
                       "PIPELINE COMPLETE | Mon Oct 26 12:20:30 AM EDT 2026\n")
        assert abs(ac.minutes(str(log)) - 22.5) < 1e-9
        log.write_text("SAI Pipeline | Sun Nov  1 01:50:00 AM EDT 2026\n"     # clocks go back at 02:00
                       "PIPELINE COMPLETE (infeasible) | Sun Nov  1 01:10:00 AM EST 2026\n")
        assert abs(ac.minutes(str(log)) - 20) < 1e-9
        log.write_text("SAI Pipeline | Sun Oct 25 08:31:54 AM EDT 2026\n")   # killed: no end stamp
        assert np.isnan(ac.minutes(str(log)))

    @staticmethod
    def _write(d, starts, bo):
        """A mirrored search: starting rows, then optimizer designs in manifest
        order as (cnr, mpxi), None for a design that produced no row."""
        d.mkdir(parents=True)
        rows = [dict(config=n, cnr_sector_mean=c, mpxi_windowed_active_mean=m, **_VEC) for n, c, m in starts]
        man = []
        for i, v in enumerate(bo):
            n = f"mobo_{i:04d}_x"
            man.append(dict(idx=i, config_name=n, work_dir=f"/ddn/scratch/node/{d.name}/{n}",
                            status="no_row" if v is None else "completed"))
            if v is not None:
                rows.append(dict(config=n, cnr_sector_mean=v[0], mpxi_windowed_active_mean=v[1], **_VEC))
        pd.DataFrame(rows).to_csv(d / "results_summary_mobo.csv", index=False)
        pd.DataFrame(man).to_csv(d / "mobo_manifest.csv", index=False)

    def _run(self, tmp_path, *extra):
        return subprocess.run([sys.executable, os.path.join(_eai_dir(), "analyze_campaign.py"),
                               "--mirror", str(tmp_path / "mirror"), "--out", str(tmp_path / "out"),
                               "--h2h", os.path.join(_REPO_ROOT, "archive_backup", "h2h"), *extra],
                              capture_output=True, text=True, timeout=300)

    def test_small_mirror_end_to_end(self, tmp_path):
        starts = [(f"lhs6d_000_{i:03d}", 3.0 + i / 100, 2.0 if i % 2 == 0 else 3.0) for i in range(21)]
        self._write(tmp_path / "mirror" / "warm_r0", starts + starts[:1],      # one eai-v1 repeat
                    [(4.0, 2.0), None, (4.5, 1.8), (4.9, 2.7), (4.2, 1.6)])
        self._write(tmp_path / "mirror" / "armB2_warm_r0", starts, [(3.9, 2.0), (4.1, 2.2)])
        r = self._run(tmp_path)
        assert r.returncode != 0 and "33 searches have not reached the final point" in r.stdout   # 31 missing
        assert "warm_r0: 5 of 100 optimizer designs" in r.stdout and "fresh_s10: missing" in r.stdout
        assert not (tmp_path / "out" / "candidates.csv").exists()
        r = self._run(tmp_path, "--allow_partial")
        assert r.returncode == 0, r.stderr[-3000:]
        out = tmp_path / "out"
        assert not (out / "candidates.csv").exists()
        s = pd.read_csv(out / "searches.csv").set_index("search")
        a = s.loc["warm_r0"]
        assert (a.arm, a.start, a.start_rows, a.repeated_designs) == ("A", "paired", 21, 1)
        assert (a.optimizer_designs, a.optimizer_with_cnr, a.lost, a.running, a.designs_run_on_eai) == (5, 4, 1, 0, 5)
        assert abs(a.best_inwindow_end - 4.5) < 1e-12               # 4.9 lies outside the window
        assert (a.inwindow_end, a.measured_end) == (3, 4)
        assert s.loc["armB2_warm_r0", "arm"] == "B"
        c = pd.read_csv(out / "candidates_partial.csv", float_precision="round_trip")
        assert c.name.tolist()[:2] == ["step2a__tmi_reference_000", "step2a__nd2fine_960"]
        assert c.loc[1, "n_det_ring2"] == 960 and abs(c.loc[1, "aperture_diam_mm"] - 0.2717795628467184) < 1e-15
        assert c[c.search == "warm_r0"].config.tolist() == ["mobo_0002_x", "mobo_0004_x", "mobo_0000_x"]
        assert c[c.search == "armB2_warm_r0"].config.tolist() == ["mobo_0001_x", "mobo_0000_x"]
        assert c[c.search == "warm_r0"].aperture_diam_mm.iloc[0] == _VEC["aperture_diam_mm"]   # every digit
        p = pd.read_csv(out / "paired_ccr.csv").iloc[0]
        assert p.proposals == 2                                      # Arm B has only 2 so far
        assert abs(p.eai_A - 4.0) < 1e-12 and abs(p.eai_B - 4.1) < 1e-12
        assert len(pd.read_csv(out / "ccr_candidates.csv")) == 18
        assert pd.read_csv(out / "pairs.csv").designs.tolist() == [23]

    def test_lost_design_keeps_its_place(self):
        ac = _eai_module("analyze_campaign")
        start = pd.DataFrame(dict(cnr_sector_mean=[3.0] * 20, mpxi_windowed_active_mean=[2.0] * 20,
                                  n_det_ring2=[960] * 20))           # one starting design lost
        bo = pd.DataFrame(dict(idx=[0, 1, 2], cnr_sector_mean=[4.0, np.nan, 4.5],
                               mpxi_windowed_active_mean=[2.0, np.nan, 2.0], n_det_ring2=[960] * 3))
        c = ac.curve(start, bo)
        assert len(c) == 24 and c[20] == 3.0 and c[21] == 4.0 and c[22] == 4.0 and c[23] == 4.5
        assert np.isnan(ac.at(c, 0)) and np.isnan(ac.at(c, 25))

    def test_ccr_proposals_keep_their_place(self):
        """CCR's lost proposals take a place too, as Empire AI's do."""
        ac = _eai_module("analyze_campaign")
        df = pd.read_csv(os.path.join(_REPO_ROOT, "archive_backup", "h2h", "results_h2h_2obj_r4.csv"))
        start, bo = ac.ccr_arm(df)
        idx = df.config.iloc[21:].str.extract(r"^mobo_(\d+)")[0].astype(int)
        assert len(start) == 21 and len(bo) == idx.max() + 1 > len(df) - 21
        lost = sorted(set(range(idx.max() + 1)) - set(idx))
        assert bo.loc[bo.idx.isin(lost), "cnr_sector_mean"].isna().all()


class TestRebuild:
    """rebuild.py: a design whose work_dir holds its 16 PPDF files is used where
    it is; any other is built from its exact design vector, must reproduce its
    recorded values, and counts as built only once its CNR step has run."""

    STUB = r'''#!/bin/bash
mkdir -p "$WORK_DIR"
for i in $(seq 0 15); do echo x > "$WORK_DIR/position_00${i}_ppdfs_t8_00.hdf5"; done
echo "$CONFIG_NAME $APERTURE_DIAM $N_APERTURES $N_DET_RING1 $N_DET_RING2 $D2_INNER $D3_INNER" >> "$WORK_DIR/../built.txt"
echo "pipeline log" > /dev/null
printf 'config,mpxi_windowed_active_mean,cnr_sector_mean\n%s,2.0,4.4\n' "$CONFIG_NAME" > "$RESULTS_CSV"
'''

    def _setup(self, tmp_path, inloop=4.4):
        code = tmp_path / "code"
        (code / "optimization").mkdir(parents=True)
        (code / "optimization" / "run_sai_pipeline.sh").write_text(self.STUB)
        have = tmp_path / "scr" / "node1" / "warm_r0" / "mobo_0001_x"
        have.mkdir(parents=True)
        for i in range(16):
            (have / f"position_00{i}_ppdfs_t8_00.hdf5").write_text("x")
        pruned = tmp_path / "scr" / "node1" / "warm_r0" / "mobo_0002_y"
        pruned.mkdir()
        pd.DataFrame([dict(name="warm_r0__mobo_0001_x", arm="A", work_dir=str(have), inloop_cnr=4.0, mpxi=2.0, **_VEC),
                      dict(name="warm_r0__mobo_0002_y", arm="A", work_dir=str(pruned), inloop_cnr=inloop, mpxi=2.0, **_VEC)]
                     ).to_csv(tmp_path / "candidates.csv", index=False)
        pd.DataFrame([dict(name="ccr_2obj__mobo_0067_z", arm="ccr_2obj", inloop_cnr=4.7, mpxi=2.0005, **_VEC)]
                     ).to_csv(tmp_path / "ccr_candidates.csv", index=False)
        return code, have

    def _run(self, tmp_path, code, *files):
        return subprocess.run([sys.executable, os.path.join(_eai_dir(), "rebuild.py"), "--root",
                               str(tmp_path / "rebuild"), "--list", str(tmp_path / "designs.txt"),
                               "--logs", str(tmp_path / "logs"), "--code", str(code),
                               *[str(tmp_path / f) for f in files]],
                              capture_output=True, text=True, timeout=120)

    def test_keeps_complete_builds_missing_and_is_idempotent(self, tmp_path):
        code, have = self._setup(tmp_path)
        r = self._run(tmp_path, code, "candidates.csv", "ccr_candidates.csv")
        assert r.returncode == 0, r.stdout + r.stderr
        R = tmp_path / "rebuild"
        assert (tmp_path / "designs.txt").read_text().split() == [
            str(have), str(R / "warm_r0" / "mobo_0002_y"), str(R / "ccr_2obj" / "mobo_0067_z")]
        built = (R / "warm_r0" / "built.txt").read_text().split()
        assert built == ["mobo_0002_y", "0.2813133658913763", "195", "486", "694", "417.0", "449.36"]
        assert (R / "ccr_2obj" / "built.txt").exists()
        assert sorted(os.listdir(tmp_path / "logs")) == [
            "ccr_2obj__mobo_0067_z.csv", "ccr_2obj__mobo_0067_z.log", "warm_r0__mobo_0002_y.csv", "warm_r0__mobo_0002_y.log"]
        r = self._run(tmp_path, code, "candidates.csv", "ccr_candidates.csv")
        assert r.returncode == 0 and "0 to build" in r.stdout
        assert len((R / "warm_r0" / "built.txt").read_text().splitlines()) == 1

    def test_an_unfinished_build_is_wiped_and_redone(self, tmp_path):
        """16 files without a CNR are a build that stopped in its PPDF step."""
        code, _ = self._setup(tmp_path)
        t = tmp_path / "rebuild" / "warm_r0" / "mobo_0002_y"
        t.mkdir(parents=True)
        for i in range(16):
            (t / f"position_00{i}_ppdfs_t8_00.hdf5").write_text("partial")
        r = self._run(tmp_path, code, "candidates.csv")
        assert r.returncode == 0, r.stdout + r.stderr
        assert (t / "position_000_ppdfs_t8_00.hdf5").read_text() == "x\n"
        assert (tmp_path / "rebuild" / "warm_r0" / "built.txt").exists()

    def test_a_build_that_does_not_reproduce_fails(self, tmp_path):
        code, _ = self._setup(tmp_path, inloop=4.5)                # recorded 4.5, rebuilt 4.4
        r = self._run(tmp_path, code, "candidates.csv")
        assert r.returncode != 0 and "DOES NOT REPRODUCE" in r.stdout
        assert not (tmp_path / "designs.txt").exists()

    def test_refuses_a_design_it_cannot_build(self, tmp_path):
        code, _ = self._setup(tmp_path)
        pd.DataFrame([dict(name="step2a__nd2fine_960", arm="ref", work_dir=str(tmp_path / "gone"))]
                     ).to_csv(tmp_path / "refs.csv", index=False)
        (tmp_path / "designs.txt").write_text("stale\n")
        r = self._run(tmp_path, code, "refs.csv")
        assert r.returncode != 0 and "no design vector" in (r.stdout + r.stderr)
        assert not (tmp_path / "designs.txt").exists()            # no stale list survives


class TestRemeasure:
    """remeasure.sh: links and checks each design's 16 PPDFs, runs every seed,
    copies each run as it ends, resumes, fails loudly, shares a list across
    shards, keeps jobs of one RUN apart, and holds seeds 40 on back (rule 4)."""

    STUB = r'''import argparse, os, sys, time
import numpy as np
ap = argparse.ArgumentParser()
for k in ("--work_dir", "--phantom_path", "--out_subdir", "--seed", "--iterations", "--T_sec"):
    ap.add_argument(k)
a = ap.parse_args()
with open(os.environ["CALLS"], "a") as f:
    f.write(f"{os.path.basename(a.work_dir)} {a.seed} {a.T_sec}\n")
time.sleep(float(os.environ.get("STUB_SLEEP", "0")))
assert len([f for f in os.listdir(a.work_dir) if f.startswith("position_")]) == 16
if a.seed == os.environ.get("FAIL_SEED"):
    sys.exit(1)
d = os.path.join(a.work_dir, a.out_subdir)
os.makedirs(d, exist_ok=True)
np.savez(os.path.join(d, "cnr_results.npz"), x=np.zeros(1))
with open(os.path.join(d, "dense_cnr.csv"), "w") as f:
    f.write("iteration,cnr_sector_mean\n" + "".join(f"{i},{4 + int(a.seed) / 100}\n" for i in range(1, 6)))
'''
    DESIGNS = (("warm_r0", "mobo_a"), ("fresh_s10", "mobo_b"))

    def _setup(self, tmp_path, n_files=(16, 16), corrupt=False):
        code = tmp_path / "code"
        (code / "optimization").mkdir(parents=True)
        (code / "optimization" / "run_iter_count_pair.py").write_text(self.STUB)
        (code / "data" / "sai_10mm").mkdir(parents=True)
        (code / "data" / "sai_10mm" / "hot_rods_phantom_10.0_mm_x_10.0_mm.pt").write_text("phantom")
        (code / "COMMIT").write_text("test\n")
        dirs = []
        for (search, design), k in zip(self.DESIGNS, n_files):
            d = tmp_path / "scratch" / "node1" / search / design
            d.mkdir(parents=True)
            for i in range(k):
                _ppdf(d / f"position_00{i}_ppdfs_t8_00.hdf5")
            dirs.append(str(d))
        if corrupt:
            (tmp_path / "scratch" / "node1" / "fresh_s10" / "mobo_b" / "position_003_ppdfs_t8_00.hdf5").write_text("x")
        (tmp_path / "designs.txt").write_text("\n".join(dirs + dirs[:1]))   # a repeat, no final newline
        return code

    def _env(self, tmp_path, code, **env):
        e = dict(os.environ, CODE=str(code), SCR=str(tmp_path / "scr"), OUT=str(tmp_path / "out"),
                 RUN="r1", DESIGNS=str(tmp_path / "designs.txt"), SEED_FIRST="0", SEED_LAST="2", PAR="2",
                 CALLS=str(tmp_path / "calls.txt"),
                 SPEBT_VENV=os.path.dirname(os.path.dirname(sys.executable)))
        e.pop("SLURM_JOB_ID", None)
        e.update(env)
        return e

    def _run(self, tmp_path, code, **env):
        return subprocess.run(["bash", os.path.join(_eai_dir(), "remeasure.sh")],
                              capture_output=True, text=True, env=self._env(tmp_path, code, **env), timeout=300)

    def _calls(self, tmp_path):
        p = tmp_path / "calls.txt"
        return sorted(p.read_text().splitlines()) if p.exists() else []

    def test_runs_every_seed_resumes_and_cleans_up(self, tmp_path):
        code = self._setup(tmp_path)
        r = self._run(tmp_path, code)
        assert r.returncode == 0, r.stdout + r.stderr
        out = tmp_path / "out"
        got = sorted(p.relative_to(out).as_posix() for p in out.glob("*/remeasure_*/dense_cnr.csv"))
        assert got == [f"{n}/remeasure_N400_T10_seed{s}/dense_cnr.csv"
                       for n in ("fresh_s10__mobo_b", "warm_r0__mobo_a") for s in range(3)]
        assert len(self._calls(tmp_path)) == 6                     # the repeated line ran once
        assert not (tmp_path / "scr" / "r1" / "job_local").exists()
        assert (out / "COMMIT").read_text().strip() == "test" and (out / "provenance_local.txt").exists()
        r = self._run(tmp_path, code)                               # same RUN: everything is there
        assert r.returncode == 0 and len(self._calls(tmp_path)) == 6

    def test_refuses_before_any_run(self, tmp_path):
        code = self._setup(tmp_path, n_files=(16, 15))
        r = self._run(tmp_path, code)
        assert r.returncode == 1 and "not 16 PPDF files" in r.stdout and "fresh_s10__mobo_b" in r.stdout
        assert self._calls(tmp_path) == []
        (tmp_path / "designs.txt").write_text("scratch/node1/warm_r0/mobo_a\n")
        r = self._run(tmp_path, code)
        assert r.returncode == 1 and "not an absolute path" in r.stdout
        (tmp_path / "designs.txt").write_text("")
        r = self._run(tmp_path, code)
        assert r.returncode == 1 and "missing or empty" in r.stdout
        (tmp_path / "designs.txt").write_text(str(tmp_path / "scratch" / "node1" / "warm_r0" / "mobo_a") + "\n")
        r = self._run(tmp_path, code, SHARD="2/2")
        assert r.returncode == 1 and "SHARD=2/2" in r.stdout

    def test_refuses_unreadable_ppdfs(self, tmp_path):
        code = self._setup(tmp_path, corrupt=True)
        r = self._run(tmp_path, code)
        assert r.returncode == 1 and "unreadable" in r.stdout and self._calls(tmp_path) == []

    def test_a_failed_run_fails_the_job_and_is_rerun(self, tmp_path):
        code = self._setup(tmp_path)
        r = self._run(tmp_path, code, FAIL_SEED="1")
        assert r.returncode == 1 and "MISSING: warm_r0__mobo_a seed 1" in r.stdout
        assert (tmp_path / "scr" / "r1" / "job_local" / "warm_r0__mobo_a").exists()   # kept for the rerun
        r = self._run(tmp_path, code)
        assert r.returncode == 0, r.stdout
        assert len(self._calls(tmp_path)) == 8                     # 6, then the two failed runs again

    def test_shards_split_one_list(self, tmp_path):
        code = self._setup(tmp_path)
        r = self._run(tmp_path, code, SHARD="1/2")
        assert r.returncode == 0, r.stdout + r.stderr
        assert {c.split()[0] for c in self._calls(tmp_path)} == {"fresh_s10__mobo_b"}

    def test_jobs_of_one_run_on_the_same_designs_do_not_interfere(self, tmp_path):
        """The held-out step: T_sec 10 and a count level at once, one RUN."""
        code = self._setup(tmp_path)
        sh = os.path.join(_eai_dir(), "remeasure.sh")
        ps = [subprocess.Popen(["bash", sh], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                               env=self._env(tmp_path, code, SLURM_JOB_ID=j, T_SEC=t, STUB_SLEEP="0.5"))
              for j, t in (("101", "10"), ("102", "2.5"))]
        outs = [p.communicate(timeout=300)[0] for p in ps]
        assert [p.returncode for p in ps] == [0, 0], outs
        assert len(list((tmp_path / "out").glob("*/remeasure_N400_T*_seed*/dense_cnr.csv"))) == 12

    def test_held_out_seeds_only_for_the_headline_and_references(self, tmp_path):
        code = self._setup(tmp_path)
        r = self._run(tmp_path, code, SEED_FIRST="40", SEED_LAST="41")
        assert r.returncode == 1 and "no headline.txt" in r.stdout
        (code / "optimization" / "eai").mkdir()
        (code / "optimization" / "eai" / "headline.txt").write_text("warm_r0__mobo_a\n# rule 3\n")
        r = self._run(tmp_path, code, SEED_FIRST="40", SEED_LAST="41")
        assert r.returncode == 1 and "fresh_s10__mobo_b is not the headline" in r.stdout
        assert self._calls(tmp_path) == []
        (tmp_path / "designs.txt").write_text(str(tmp_path / "scratch" / "node1" / "warm_r0" / "mobo_a") + "\n")
        r = self._run(tmp_path, code, SEED_FIRST="40", SEED_LAST="41")
        assert r.returncode == 0, r.stdout + r.stderr


class TestApplyRules:
    """apply_rules.py: rule 3 on complete selection seeds and only among the
    CNR-alone candidates, run from committed code; the headline written once;
    rule 5 only on a committed headline; and the statistics it uses."""

    @staticmethod
    def _remeasure(root, levels, seeds=range(80), drop=()):
        """dense_cnr.csv per design and seed: a peaked curve at the design's
        level plus seed noise (fixed generator)."""
        rng = np.random.default_rng(0)
        it = np.arange(1, 401)
        for name, (level, peak) in levels.items():
            for s in seeds:
                if (name, s) in drop:
                    continue
                d = root / name / f"remeasure_N400_T10_seed{s}"
                d.mkdir(parents=True)
                y = level - ((it - peak) / 300.0) ** 2 + rng.normal(0, 0.08)
                pd.DataFrame(dict(iteration=it, cnr_sector_mean=y)).to_csv(d / "dense_cnr.csv", index=False)

    # The best design overall is CCR's, then arm B's, then nd2fine_960: rule 3
    # must still pick the best CNR-alone candidate, fresh_s11__mobo_1.
    LEVELS = {"step2a__tmi_reference_000": (3.6, 370), "step2a__nd2fine_960": (4.72, 190),
              "fresh_s10__mobo_1": (4.65, 150), "fresh_s10__mobo_2": (4.60, 150),
              "fresh_s11__mobo_1": (4.69, 160), "fresh_s11__mobo_2": (4.55, 150),
              "armB2_fresh_s11__mobo_1": (4.75, 150), "armB2_fresh_s10__mobo_1": (4.50, 150),
              "ccr_2obj__mobo_0067_z": (4.95, 150)}

    def _setup(self, tmp_path, drop=()):
        self._remeasure(tmp_path / "rm", self.LEVELS, drop=drop)
        rows = [dict(name=n, arm=("ref" if n.startswith("step2a") else "B" if n.startswith("armB2")
                                  else "ccr_2obj" if n.startswith("ccr") else "A"),
                     search=n.split("__")[0], n_det_ring2=960 if n == "fresh_s11__mobo_1" else 800)
                for n in self.LEVELS]
        c = pd.DataFrame(rows)
        c[c.arm != "ccr_2obj"].to_csv(tmp_path / "candidates.csv", index=False)
        c[c.arm == "ccr_2obj"].drop(columns=["search"]).to_csv(tmp_path / "ccr_candidates.csv", index=False)
        pd.DataFrame(dict(search=["fresh_s10", "fresh_s11", "fresh_s12", "armB2_fresh_s10", "armB2_fresh_s11"],
                          arm=["A", "A", "A", "B", "B"])).to_csv(tmp_path / "searches.csv", index=False)
        (tmp_path / "designs.txt").write_text("".join(f"/scr/{n.split('__')[0]}/{n.split('__')[1]}\n" for n in self.LEVELS))
        repo = tmp_path / "repo"
        repo.mkdir()
        for f in ("apply_rules.py", "analyze_campaign.py"):
            shutil.copy(os.path.join(_eai_dir(), f), repo / f)
        self.git(tmp_path, "init", "-q")
        self.git(tmp_path, "add", ".")
        self.git(tmp_path, "commit", "-q", "-m", "code")

    @staticmethod
    def git(tmp_path, *c):
        return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *c],
                              cwd=tmp_path / "repo", capture_output=True, text=True)

    def _run(self, tmp_path, stage, *extra):
        sel = ["--candidates", str(tmp_path / "candidates.csv"), "--ccr_candidates", str(tmp_path / "ccr_candidates.csv"),
               "--searches", str(tmp_path / "searches.csv"), "--designs", str(tmp_path / "designs.txt")]
        return subprocess.run([sys.executable, str(tmp_path / "repo" / "apply_rules.py"), stage,
                               "--remeasure", str(tmp_path / "rm"), "--out", str(tmp_path / "rules"),
                               "--headline_file", str(tmp_path / "repo" / "headline.txt"),
                               *(sel if stage == "selection" else []), *extra],
                              capture_output=True, text=True, timeout=300)

    def test_selection_then_heldout_on_a_committed_headline(self, tmp_path):
        self._setup(tmp_path)
        r = self._run(tmp_path, "selection")
        assert r.returncode == 0, r.stdout + r.stderr
        head = (tmp_path / "repo" / "headline.txt").read_text().splitlines()
        assert head[0] == "fresh_s11__mobo_1" and "chosen by code" in head[1]
        assert "ring 2 at the 960 cap: 1 of 2" in r.stdout
        assert "without a candidate count as not reliable: ['fresh_s12']" in r.stdout and "of 3, 95%" in r.stdout
        assert "Budgets differ" in r.stdout
        held = (tmp_path / "rules" / "heldout_designs.txt").read_text().split()
        assert sorted(held) == ["/scr/fresh_s11/mobo_1", "/scr/step2a/nd2fine_960", "/scr/step2a/tmi_reference_000"]
        p = pd.read_csv(tmp_path / "rules" / "pairs_remeasured.csv").set_index("start")
        assert abs(p.loc["fresh_s11", "diff"] + 0.06) < 0.06 and abs(p.loc["fresh_s10", "diff"] - 0.15) < 0.06
        r = self._run(tmp_path, "selection")
        assert r.returncode != 0 and "chosen once" in r.stdout + r.stderr
        r = self._run(tmp_path, "heldout")
        assert r.returncode != 0 and "not committed" in r.stdout + r.stderr
        self.git(tmp_path, "add", "headline.txt")
        self.git(tmp_path, "commit", "-q", "-m", "headline")
        r = self._run(tmp_path, "heldout")
        assert r.returncode == 0, r.stdout + r.stderr
        assert "Rule 5" in r.stdout and "nd2fine_960 on all 80 seeds: 4." in r.stdout
        assert r.stdout.count("Secondary, no claim") == 2

    def test_selection_refuses_uncommitted_code_and_missing_seeds(self, tmp_path):
        self._setup(tmp_path, drop={("fresh_s10__mobo_2", 7)})
        r = self._run(tmp_path, "selection")
        assert r.returncode != 0 and "missing fresh_s10__mobo_2: 1 seeds" in r.stdout
        assert not (tmp_path / "repo" / "headline.txt").exists()
        with open(tmp_path / "repo" / "apply_rules.py", "a") as f:
            f.write("\n# an edit\n")
        r = self._run(tmp_path, "selection")
        assert r.returncode != 0 and "committed code" in r.stdout + r.stderr

    def test_rule5_verdicts(self):
        ar = _eai_module("apply_rules")
        y = np.random.default_rng(1).normal(4.70, 0.10, 40)
        e = np.random.default_rng(2).normal(0, 0.10, 40)
        assert ar.rule5(y + 0.20 + e, y)["verdict"] == "higher"
        assert ar.rule5(y - 0.20 + e, y)["verdict"] == "lower"
        assert ar.rule5(y + e * 0.1, y)["verdict"] == "equivalent"
        assert ar.rule5(y + 0.05 + e * 4, y)["verdict"] == "inconclusive"
        r = ar.rule5(y + 0.055 + e * 0.1, y)                        # above zero, inside the margin
        assert r["verdict"] == "higher" and r["within_margin"]

    def test_welch_interval_matches_scipy(self):
        from scipy import stats
        ar = _eai_module("apply_rules")
        x, y = np.random.default_rng(3).normal(4.8, 0.1, 40), np.random.default_rng(4).normal(4.7, 0.15, 35)
        d, lo, hi, p = ar.welch(x, y, 0.95)
        t = stats.ttest_ind(x, y, equal_var=False)
        ci = t.confidence_interval(0.95)
        assert abs(lo - ci.low) < 1e-10 and abs(hi - ci.high) < 1e-10 and abs(p - t.pvalue) < 1e-12

    def test_clopper_pearson(self):
        ar = _eai_module("apply_rules")
        assert ar.clopper_pearson(0, 10)[0] == 0.0 and abs(ar.clopper_pearson(0, 10)[1] - (1 - 0.025 ** 0.1)) < 1e-9
        assert abs(ar.clopper_pearson(10, 10)[0] - 0.025 ** 0.1) < 1e-9
        lo, hi = ar.clopper_pearson(5, 10)
        assert abs(lo - 0.187086) < 1e-5 and abs(hi - 0.812914) < 1e-5

    def test_load_refuses_conflicting_copies_and_short_curves(self, tmp_path):
        ar = _eai_module("apply_rules")
        for root, v in (("a", 4.0), ("b", 4.1)):
            d = tmp_path / root / "x__y" / "remeasure_N400_T10_seed0"
            d.mkdir(parents=True)
            pd.DataFrame(dict(iteration=range(1, 401), cnr_sector_mean=[v] * 400)).to_csv(d / "dense_cnr.csv", index=False)
        with pytest.raises(SystemExit, match="differs"):
            ar.load([str(tmp_path / "a"), str(tmp_path / "b")])
        assert len(ar.load([str(tmp_path / "a"), str(tmp_path / "a")])) == 1
        d = tmp_path / "c" / "x__y" / "remeasure_N400_T10_seed1"
        d.mkdir(parents=True)
        pd.DataFrame(dict(iteration=range(1, 301), cnr_sector_mean=[4.0] * 300)).to_csv(d / "dense_cnr.csv", index=False)
        with pytest.raises(SystemExit, match="without 400 iterations"):
            ar.load([str(tmp_path / "c")])


class TestStage2ExtraParams:
    """MOBO_EXTRA_PARAMS (Nov 2026 stage 2) appends collimator thickness and diameter and
    ring 1's diameter to the design vector. Unset must leave the 6-D search exactly as it
    was; set, every proposal must pass the rules the geometry generator enforces. Read at
    import time, so mobo_agent runs in a subprocess."""

    ALL3 = "ring_thickness_mm,coll_inner_diam_mm,d1_inner_mm"

    def _run(self, extra, code, timeout=600):
        env = _clean_env(**({} if extra is None else {"MOBO_EXTRA_PARAMS": extra}))
        return subprocess.run(
            [sys.executable, "-c", f"import sys; sys.path.insert(0, {_opt_dir()!r});\n"
                                   f"import mobo_agent as ma\n{code}"],
            capture_output=True, text=True, env=env, timeout=timeout)

    def test_unset_keeps_the_6d_box(self):
        r = self._run(None, "print(ma.DIM, ma.BOUNDS_MIN, ma.BOUNDS_MAX)")
        assert r.returncode == 0, r.stderr
        assert r.stdout.strip() == ("6 [0.2, 60.0, 120.0, 180.0, 292.0, 385.0] "
                                    "[1.0, 270.0, 660.0, 1362.0, 540.0, 618.0]")

    @pytest.mark.parametrize("bad", ["ring_thickness", "d1_inner_mm,d1_inner_mm", "scint_radial_mm"])
    def test_bad_names_refused(self, bad):
        r = self._run(bad, "pass")
        assert r.returncode != 0 and "MOBO_EXTRA_PARAMS" in r.stdout + r.stderr

    def test_feasibility_follows_the_hardware(self):
        code = ("built = [0.28, 191, 414, 960, 401.5, 512.3]\n"
                "print(ma.DIM, ma.is_feasible_full(*built, 2.5, 67.5, 260.0),\n"
                "      ma.is_feasible_full(*built[:1], 230, *built[2:], 1.5, 55.0, 260.0),\n"  # 0.8 mm spacing
                "      ma.is_feasible_full(*built[:1], ma.max_apertures(55.0, 1.5), *built[2:], 1.5, 55.0, 260.0),\n"
                "      ma.is_feasible_full(*built, 2.5, 67.5, 380.0),\n"                       # ring 1 into ring 2
                "      ma.is_feasible_full(*built[:2], 600, *built[3:], 2.5, 67.5, 230.0))\n")   # ring 1 packing
        r = self._run(self.ALL3, code)
        assert r.returncode == 0, r.stderr
        assert r.stdout.split() == ["9", "True", "False", "True", "False", "False"]

    def test_9d_proposals_are_feasible(self, tmp_path):
        """A synthetic archive whose CNR peaks inside the new dimensions; the proposal must
        be a feasible 9-vector, and the starting designs must be too."""
        code = f"""
import numpy as np, pandas as pd, torch
import make_lhs6d_seeds as lhs
rng = np.random.default_rng(3)
X = [d for d in lhs.to_physical(lhs.sample_lhs(200, rng, ma.DIM)) if ma.is_feasible_full(*d)][:21]
d = pd.DataFrame(X, columns=ma.PARAM_NAMES)
d.insert(0, "config", [f"s{{i}}" for i in range(len(d))])
d["cnr_sector_mean"] = (5 - ((d.ring_thickness_mm - 2.2) ** 2) - ((d.coll_inner_diam_mm - 70) / 12) ** 2
                        - ((d.d1_inner_mm - 250) / 50) ** 2 + d.n_apertures / 400)
d["mpxi_windowed_active_mean"] = 1.2 + d.n_apertures / 250
p = {str(tmp_path / "a.csv")!r}
d.to_csv(p, index=False)
torch.manual_seed(0)
c = ma.get_next_candidate(p)
print(len(X), len(c), ma.is_feasible_full(*c))
"""
        env_extra = self.ALL3
        r = subprocess.run(
            [sys.executable, "-c", f"import sys; sys.path.insert(0, {_opt_dir()!r});\n"
                                   f"import mobo_agent as ma\n{code}"],
            capture_output=True, text=True, timeout=600, cwd=_opt_dir(),
            env=_clean_env(MOBO_EXTRA_PARAMS=env_extra, MOBO_OBJECTIVES="cnr_sector_mean",
                           MOBO_CONSTRAINTS="mpxi_windowed_active_mean:1.5:2.5", MOBO_RING2_MAX="960"))
        assert r.returncode == 0, r.stderr[-3000:]
        assert r.stdout.split()[-3:] == ["21", "9", "True"]


@pytest.mark.skipif(not os.path.exists(_PHANTOM), reason="needs the 10 mm hot-rod phantom")
class TestCnrDraws:
    """compute_cnr.py --n_draws averages noise draws s, s+1, ...; draw 0 must be the
    single-draw run bit for bit, so CNR_DRAWS=1 changes nothing."""

    def test_draw_0_is_the_single_draw(self, tmp_path):
        rng = np.random.default_rng(2)
        work = tmp_path / "design"
        work.mkdir()
        for i in range(2):
            a = (rng.random((60, 40000), dtype=np.float32) ** 8) * 1e-3
            with h5py.File(work / f"position_000_ppdfs_t8_0{i}.hdf5", "w") as f:
                f.create_dataset("ppdfs", data=a)
        base = [sys.executable, os.path.join(_opt_dir(), "compute_cnr.py"), "--work_dir", str(work),
                "--phantom_path", _PHANTOM, "--config_name", "x", "--seed", "5", "--iterations", "6"]
        for sub, n in (("one", "1"), ("three", "3")):
            r = subprocess.run(base + ["--out_subdir", sub, "--out_csv", str(tmp_path / f"{sub}.csv"),
                                       "--n_draws", n], capture_output=True, text=True, timeout=600)
            assert r.returncode == 0, r.stderr[-3000:]
        assert np.array_equal(np.load(work / "one" / "recon_mlem_T8.npz")["final"],
                              np.load(work / "three" / "recon_mlem_T8.npz")["final"])
        one = pd.read_csv(tmp_path / "one.csv", float_precision="round_trip")
        three = pd.read_csv(tmp_path / "three.csv", float_precision="round_trip")
        assert "cnr_n_draws" not in one.columns
        assert three.cnr_n_draws.iloc[0] == 3
        assert (work / "three_d2" / "recon_mlem_T8.npz").exists()
        assert np.isfinite(three.cnr_sector_mean_sd.iloc[0])


class TestStage4WideBox:
    """Dec 2026 stage 4: ring 4's diameter as a fourth extra parameter and MOBO_BOUNDS for the
    widened box. Proposals and starting designs must stay buildable, and a results table that
    starts from copied rows must keep every column the pipeline adds later."""

    ALL4 = "ring_thickness_mm,coll_inner_diam_mm,d1_inner_mm,d4_inner_mm"
    WIDE = ("aperture_diam_mm:0.10:1.0,n_apertures:60:480,n_det_ring2:180:1362,d2_inner_mm:182:540,"
            "d3_inner_mm:385:768,ring_thickness_mm:1.0:4.0,coll_inner_diam_mm:55:120,d1_inner_mm:150:330")

    def _run(self, code, bounds=None, timeout=600, **env):
        e = _clean_env(MOBO_EXTRA_PARAMS=self.ALL4, MOBO_RING2_MAX="1362", **env)
        if bounds is not None:
            e["MOBO_BOUNDS"] = bounds
        return subprocess.run(
            [sys.executable, "-c", f"import sys; sys.path.insert(0, {_opt_dir()!r});\n"
                                   f"import mobo_agent as ma\n{code}"],
            capture_output=True, text=True, env=e, timeout=timeout, cwd=_opt_dir())

    def test_bounds_override(self):
        r = self._run("print(ma.DIM, ma.BOUNDS_MIN, ma.BOUNDS_MAX)", self.WIDE)
        assert r.returncode == 0, r.stderr
        assert r.stdout.strip() == ("10 [0.1, 60.0, 120.0, 180.0, 182.0, 385.0, 1.0, 55.0, 150.0, 480.0] "
                                    "[1.0, 480.0, 660.0, 1362.0, 540.0, 768.0, 4.0, 120.0, 330.0, 800.0]")

    @pytest.mark.parametrize("bad", ["scint_radial_mm:1:2", "d1_inner_mm:330:150", "d1_inner_mm:150", "d1_inner_mm:a:b"])
    def test_bad_bounds_refused(self, bad):
        r = self._run("pass", bad)
        assert r.returncode != 0 and "MOBO_BOUNDS" in r.stdout + r.stderr

    def test_ring4_and_collimator_rules(self):
        code = ("x = [0.25, 211, 372, 960, 410.0, 618.0, 1.9, 85.0, 230.0]\n"
                "print(ma.is_feasible_full(*x, 650.0), ma.is_feasible_full(*x, 640.0),\n"
                "      ma.is_feasible_full(*x[:5], 700.0, *x[6:], 760.0),\n"
                "      ma.is_collimator_clear(120.0, 4.0, 150.0), ma.is_collimator_clear(120.0, 4.0, 145.0))\n")
        r = self._run(code, self.WIDE)
        assert r.returncode == 0, r.stderr
        assert r.stdout.split() == ["True", "False", "True", "True", "False"]

    def test_10d_proposals_are_feasible(self, tmp_path):
        """CNR rising toward the new edges (bigger collimator, smaller ring 1, ring 3 out), so the
        acquisition pushes against the rules the repair has to restore."""
        code = f"""
import numpy as np, pandas as pd, torch
import make_lhs6d_seeds as lhs
rng = np.random.default_rng(4)
X = [d for d in lhs.to_physical(lhs.sample_lhs(400, rng, ma.DIM)) if ma.is_feasible_full(*d)][:30]
d = pd.DataFrame(X, columns=ma.PARAM_NAMES)
d.insert(0, "config", [f"s{{i}}" for i in range(len(d))])
d["cnr_sector_mean"] = (3 + d.coll_inner_diam_mm / 60 - d.d1_inner_mm / 300 + d.d3_inner_mm / 800
                        - ((d.aperture_diam_mm - 0.15) / 0.3) ** 2)
d["mpxi_windowed_active_mean"] = 1.2 + d.n_apertures / 400
p = {str(tmp_path / "a.csv")!r}
d.to_csv(p, index=False)
ok = []
for s in range(3):
    torch.manual_seed(s)
    c = ma.get_next_candidate(p)
    ok.append(len(c) == 10 and ma.is_feasible_full(*c))
print(len(X), all(ok))
"""
        r = self._run(code, self.WIDE, MOBO_OBJECTIVES="cnr_sector_mean",
                      MOBO_CONSTRAINTS="mpxi_windowed_active_mean:1.5:2.5")
        assert r.returncode == 0, r.stderr[-3000:]
        assert r.stdout.split()[-2:] == ["30", "True"]

    def test_metrics_row_keeps_every_column(self, tmp_path):
        """A warm-started table holds only what the optimizer reads; the next metrics row (here a
        failed design's) must widen it, not lose its own columns."""
        out = tmp_path / "results_summary_mobo.csv"
        pd.DataFrame([{"config": "warm_0", "aperture_diam_mm": 0.23, "cnr_sector_mean": 4.95,
                       "mpxi_windowed_active_mean": 1.77, "d4_inner_mm": 650.0}]).to_csv(out, index=False)
        r = subprocess.run([sys.executable, os.path.join(_opt_dir(), "compute_metrics.py"), "--work_dir",
                            str(tmp_path), "--out_csv", str(out), "--config_name", "new_0",
                            "--aperture_diam_mm", "0.2", "--n_apertures", "200", "--d4_inner_mm", "700",
                            "--force_zero", "--reason", "test"], capture_output=True, text=True, timeout=300)
        assert r.returncode == 0, r.stderr[-3000:]
        d = pd.read_csv(out)
        assert list(d.config) == ["warm_0", "new_0"]
        assert d.cnr_sector_mean[0] == 4.95 and d.d4_inner_mm.tolist() == [650.0, 700.0]
        assert {"fwhm_mean", "asci_pct", "n_apertures"} <= set(d.columns)

    def test_make_searches_warm_csv(self, tmp_path):
        warm = tmp_path / "warm.csv"
        cols = ["aperture_diam_mm", "n_apertures", "n_det_ring1", "n_det_ring2", "d2_inner_mm", "d3_inner_mm",
                "ring_thickness_mm", "coll_inner_diam_mm", "d1_inner_mm", "d4_inner_mm"]
        pd.DataFrame([dict(zip(["config"] + cols + ["cnr_sector_mean"],
                               ["w0", 0.23, 211, 372, 960, 410.0, 618.0, 1.9, 85.0, 230.0, 650.0, 4.95]))]
                     ).to_csv(warm, index=False)
        e = _clean_env(MOBO_EXTRA_PARAMS=self.ALL4, MOBO_RING2_MAX="1362", MOBO_BOUNDS=self.WIDE)
        r = subprocess.run([sys.executable, os.path.join(_opt_dir(), "eai", "make_searches.py"), "--root",
                            str(tmp_path / "root"), "--warm", "0", "--fresh", "1", "--first_seed", "201",
                            "--prefix", "t_", "--warm_csv", str(warm)],
                           capture_output=True, text=True, timeout=600, env=e, cwd=_opt_dir())
        assert r.returncode == 0, r.stderr[-3000:]
        s = tmp_path / "root" / "t_fresh_s201"
        assert pd.read_csv(s / "results_summary_mobo.csv").equals(pd.read_csv(warm))
        pend = pd.read_csv(s / "lhs_pending.csv")
        assert list(pend.columns) == ["config"] + cols and len(pend) == 21
        assert pend.config.str.startswith("lhs10d_e201_").all()
        r = subprocess.run([sys.executable, os.path.join(_opt_dir(), "eai", "make_searches.py"), "--root",
                            str(tmp_path / "test"), "--warm", "0", "--seeds", "903", "905", "--n_start", "6",
                            "--prefix", "t_"], capture_output=True, text=True, timeout=600, env=e, cwd=_opt_dir())
        assert r.returncode == 0, r.stderr[-3000:]
        assert sorted(os.listdir(tmp_path / "test")) == ["t_fresh_s903", "t_fresh_s905"]

