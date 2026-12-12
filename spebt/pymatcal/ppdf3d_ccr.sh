#!/bin/bash
# 3D PPDFs of one layout file on CCR: SLURM array over (rotation, T8 pose, crystal chunk).
#   sbatch --array=0-159 --output=$D/logs/ppdf3d_%A_%a.out ppdf3d_ccr.sh
# with D, LAYOUT_FILE, OUT exported (sbatch --export=ALL). Finished chunks are skipped, so a resubmit resumes.
#SBATCH --job-name=ppdf3d
#SBATCH --partition=general-compute
#SBATCH --qos=general-compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
#SBATCH --time=03:00:00
#SBATCH --no-requeue
set -euo pipefail
: "${D:?}" "${LAYOUT_FILE:?}" "${OUT:?}"
PY=${SPEBT_VENV:-$HOME/spebt-venv}/bin/python
N_CR=${N_CR:-3360} CHUNK=${CHUNK:-336} N_POSE=8 VOXEL=${VOXEL:-0.2}
per=$(( (N_CR + CHUNK - 1) / CHUNK ))
t=$SLURM_ARRAY_TASK_ID
combo=$(( t / per )); c=$(( t % per ))
layout=$(( combo / N_POSE )); pose=$(( combo % N_POSE ))
start=$(( c * CHUNK )); stop=$(( start + CHUNK < N_CR ? start + CHUNK : N_CR ))
f=$(printf "%s/position_%03d_ppdfs3d_t8_%02d_v%s_c%d-%d.hdf5" "$OUT" $layout $pose "$VOXEL" $start $stop)
if [ -f "$f" ]; then echo "exists: $f"; exit 0; fi
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
echo "task $t: layout $layout pose $pose crystals $start:$stop on $(hostname)"
cd "${CODE:-$D/code}/pymatcal"
SECONDS=0
"$PY" arg_ppdf_3d.py $layout --layout_file "$LAYOUT_FILE" --output_dir "$OUT" --pose_idx $pose \
    --voxel_mm "$VOXEL" --crystals $start:$stop
echo "done in $SECONDS s"
