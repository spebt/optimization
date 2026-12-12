#!/bin/bash
# 3D sparse ML-EM (mlem_sparse_3d.py) on one CCR GPU, A100 40 GB or H100.
#   sbatch --output=$D/logs/mlem3d_%j.out --dependency=afterok:<matrix array> mlem_sparse_3d_ccr.sh
# with D, PPDF_DIR, OUT exported (CODE defaults to $D/code); extra arguments for the script in ARGS.
#SBATCH --job-name=mlem3d
#SBATCH --partition=general-compute
#SBATCH --qos=general-compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus-per-node=1
#SBATCH --constraint="A100|H100"
#SBATCH --exclude=cpn-d01-35
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --no-requeue
set -euo pipefail
: "${D:?}" "${PPDF_DIR:?}" "${OUT:?}"
PY=${SPEBT_VENV:-$HOME/spebt-venv}/bin/python
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
# CCR's Python (/cvmfs compat layer) does not search the host's driver libraries, so torch finds no GPU
# without this (gpu_diag2 job 27088958, 9 Dec 2026: libcuda.so.1 from here, torch on the A100)
export LD_LIBRARY_PATH=/cvmfs/soft.ccr.buffalo.edu/host_injections/2024.04/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
# job 27081087 got an A100 but torch 2.13+cu130 could not use it and ran on 4 CPUs: stop instead
"$PY" -c "import sys, torch; sys.exit(0 if torch.cuda.is_available() else f'torch {torch.__version__} cannot use this GPU')"
SECONDS=0
"$PY" "${CODE:-$D/code}/recon/mlem_sparse_3d.py" --ppdf_dir "$PPDF_DIR" --out "$OUT" ${ARGS:-}
echo "done in $SECONDS s"
