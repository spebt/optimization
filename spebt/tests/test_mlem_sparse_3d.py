"""mlem_sparse_3d.py: the sparse, dense, stream and sparse_stream models agree, and one matrix read serves several runs."""
import os
import subprocess
import sys

import h5py
import numpy as np

SCRIPT = os.path.join(os.path.dirname(__file__), "..", "recon", "mlem_sparse_3d.py")


def _matrix(tmp_path):
    rng = np.random.default_rng(0)
    for pose in (0, 1):
        with h5py.File(tmp_path / f"position_000_ppdfs3d_t8_{pose:02d}_v1_c0-4.hdf5", "w") as h:
            h["ppdfs"] = (rng.random((40, 600)) ** 4).astype(np.float32)
            h.attrs.update(dict(n_xy=10, n_z=6, fov_xy_mm=10.0, fov_z_mm=6.0, voxel_mm=1.0))


def _run(tmp_path, model, *extra):
    out = str(tmp_path / f"{model}_c{{counts:.0e}}_s{{seed}}.npz")
    subprocess.run([sys.executable, SCRIPT, "--ppdf_dir", str(tmp_path), "--out", out, "--model", model, "--rel", "0",
                    "--iters", "5", "--save_every", "5", "--device", "cpu", *extra], check=True, capture_output=True)
    return lambda c, s: np.load(out.format(counts=c, seed=s))


def test_models_agree_and_runs_share_the_matrix(tmp_path):
    _matrix(tmp_path)
    runs = ("--counts", "1e5", "1e6", "--seed", "0", "1")
    sparse, dense, stream, sstream = (_run(tmp_path, m, *runs) for m in ("sparse", "dense", "stream", "sparse_stream"))
    for c in (1e5, 1e6):
        for s in (0, 1):
            d = dense(c, s)["iter_5"]
            assert np.array_equal(stream(c, s)["iter_5"], d)
            assert np.array_equal(sstream(c, s)["iter_5"], sparse(c, s)["iter_5"])
            assert np.abs(sparse(c, s)["iter_5"] - d).max() <= 1e-4 * d.max()
    assert not np.array_equal(dense(1e6, 0)["iter_5"], dense(1e6, 1)["iter_5"])
    assert np.isclose(dense(1e6, 0)["x_true"].sum(), 10 * dense(1e5, 0)["x_true"].sum(), rtol=1e-5)


def test_several_runs_need_a_name_per_run(tmp_path):
    _matrix(tmp_path)
    r = subprocess.run([sys.executable, SCRIPT, "--ppdf_dir", str(tmp_path), "--out", str(tmp_path / "x.npz"),
                        "--counts", "1e5", "1e6"], capture_output=True, text=True)
    assert r.returncode != 0 and "{counts}" in r.stderr
