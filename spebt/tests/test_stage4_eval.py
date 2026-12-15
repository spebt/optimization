"""Stage 4 evaluation (eai/stage4_eval.py, eai/stage4_remeasure.py) on synthetic searches."""
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

EAI = os.path.join(os.path.dirname(__file__), "..", "optimization", "eai")
EVAL, REM = os.path.join(EAI, "stage4_eval.py"), os.path.join(EAI, "stage4_remeasure.py")
DESIGN = ["aperture_diam_mm", "n_apertures", "n_det_ring1", "n_det_ring2", "d2_inner_mm", "d3_inner_mm",
          "ring_thickness_mm", "coll_inner_diam_mm", "d1_inner_mm", "d4_inner_mm"]


def run(*args, ok=True):
    r = subprocess.run([sys.executable, *args], capture_output=True, text=True)
    assert (r.returncode == 0) == ok, r.stdout + r.stderr
    return r


@pytest.fixture
def searches(tmp_path):
    for k in range(24):
        d = tmp_path / "searches" / f"s{201 + k}" / f"fresh_s{201 + k}"
        rows = [("s2b_copied", 5.9, 2.0), ("mobo_0001_out", 5.5, 2.7), ("lhs10d_000", 4.0 + k / 100, 1.6),
                ("mobo_0002_best", 4.5 + k / 100, 2.0)] + [(f"mobo_{i:04d}_x", 3.0, 2.0) for i in range(3, 101)]
        d.mkdir(parents=True)
        pd.DataFrame([dict(config=c, cnr_sector_mean=v, mpxi_windowed_active_mean=m, **{x: 1.0 for x in DESIGN})
                      for c, v, m in rows]).to_csv(d / "results_summary_mobo.csv", index=False)
        (d / "mobo_0002_best").mkdir()
        for i in range(16):
            (d / "mobo_0002_best" / f"position_{i // 8:03d}_ppdfs_t8_{i % 8:02d}.hdf5").write_text("x")
    return tmp_path


def test_candidates_decide_and_held_out_guard(searches):
    R = str(searches / "eval")
    run(EVAL, "candidates", "--searches", str(searches / "searches"), "--run", R)
    c = pd.read_csv(os.path.join(R, "candidates.csv"))
    assert len(c) == 24 and (c.name.str.endswith("__mobo_0002_best")).all() and (c.n_ppdf == 16).all()
    assert os.path.samefile(os.path.join(c.work_dir[0], "position_000_ppdfs_t8_00.hdf5"),
                            searches / "searches/s201/fresh_s201/mobo_0002_best/position_000_ppdfs_t8_00.hdf5")
    rng = np.random.default_rng(0)
    os.makedirs(os.path.join(R, "sel"))
    for i, n in enumerate(c.name):
        pd.DataFrame(dict(name=n, seed=range(40), cnr_sector_mean=4.6 + i / 20 + rng.normal(0, 0.1, 40))
                     ).to_csv(os.path.join(R, "sel", f"{n}.csv"), index=False)
    run(EVAL, "decide", "--run", R)
    head = open(os.path.join(R, "headline.txt")).readline().strip()
    assert head == c.name.iloc[-1]                      # highest mean
    run(EVAL, "decide", "--run", R, ok=False)           # chosen once
    r = run(REM, "--name", c.name.iloc[0], "--work_dir", c.work_dir.iloc[0], "--seeds", "40", "79", "--out_csv",
            os.path.join(R, "x.csv"), "--phantom_path", "none", "--headline", os.path.join(R, "headline.txt"), ok=False)
    assert "held out" in r.stderr

    os.makedirs(os.path.join(R, "held"))
    pd.DataFrame(dict(name=head, seed=range(40, 80), cnr_sector_mean=5.2 + rng.normal(0, 0.1, 40))
                 ).to_csv(os.path.join(R, "held", "headline.csv"), index=False)
    r = run(EVAL, "report", "--run", R)
    pd.DataFrame(dict(name="S__x", seed=range(40, 80), cnr_sector_mean=4.93 + rng.normal(0, 0.1, 40))
                 ).to_csv(os.path.join(R, "held", "S.csv"), index=False)
    r = run(EVAL, "report", "--run", R)
    assert "BETTER than S" in r.stdout and "both on CCR" in r.stdout and head in open(os.path.join(R, "report.txt")).read()
