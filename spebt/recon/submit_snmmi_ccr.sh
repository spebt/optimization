#!/bin/bash
# SNMMI 2027 abstract 1 (GPU 3D SC-SPECT): reconstruction runs on CCR, 12 Dec 2026. Run on vortex.
#  0.2 mm (existing 151 GB matrix): sparse model at 5 count levels x 3 seeds; the full matrix streamed to the
#    GPU block by block (does not fit on a 40 GB A100), no noise and 1e7 counts seed 0 (same data as sparse).
#  0.4 mm: matrix array (80 tasks, 1 core), then full matrix on the GPU, sparse model and stream at the same
#    runs, and a 4-core CPU reference, as the 0.2 mm CPU reference (job 27081087).
set -euo pipefail
D=/projects/academic/rutaoyao/Omer/ppdf3d
CODE=$D/code_1212
export D CODE SPEBT_VENV=$D/venv-cu126
export LAYOUT_FILE=$CODE/geometry/scanner_layouts_24a4365260a3f68491dfa8ca55e0ecc2_rot2_ang1p0deg_trans1x1_step0p0x0p0.tensor
R=$D/results/snmmi
mkdir -p "$R" "$D/sai_benchmark_v0.4"
G="--output=$D/logs/mlem3d_%j.out --export=ALL --parsable"
J=$CODE/recon/mlem_sparse_3d_ccr.sh
COUNTS="--counts 1e6 3e6 1e7 3e7 1e8 --seed 0 1 2"
gpu() { sbatch $G "$@"; }

V2=$D/sai_benchmark_v0.2
a=$(PPDF_DIR=$V2 OUT="$R/v0.2_sparse_c{counts:.0e}_s{seed}.npz" ARGS="$COUNTS" gpu --time=03:00:00 $J)
b=$(PPDF_DIR=$V2 OUT="$R/v0.2_stream_nonoise.npz" ARGS="--model stream --no_noise" gpu --mem=240G --time=03:00:00 $J)
c=$(PPDF_DIR=$V2 OUT="$R/v0.2_stream_c{counts:.0e}_s{seed}.npz" ARGS="--model stream --counts 1e7 --seed 0" gpu --mem=240G --time=03:00:00 $J)
echo "0.2 mm: sparse counts $a, stream no noise $b, stream 1e7 $c (sparse no noise: 10 Dec, recon_gpu_*)"

V4=$D/sai_benchmark_v0.4
m=$(VOXEL=0.4 CHUNK=672 OUT=$V4 sbatch --parsable --export=ALL --array=0-79 --time=02:00:00 \
    --output=$D/logs/ppdf3d_v0.4_%A_%a.out $CODE/pymatcal/ppdf3d_ccr.sh)
A="--dependency=afterok:$m"
e=$(PPDF_DIR=$V4 OUT="$R/v0.4_dense_c{counts:.0e}_s{seed}.npz" ARGS="--model dense $COUNTS" gpu $A --time=01:00:00 $J)
f=$(PPDF_DIR=$V4 OUT="$R/v0.4_dense_nonoise.npz" ARGS="--model dense --no_noise" gpu $A --time=01:00:00 $J)
g=$(PPDF_DIR=$V4 OUT="$R/v0.4_sparse_c{counts:.0e}_s{seed}.npz" ARGS="$COUNTS" gpu $A --time=01:00:00 $J)
h=$(PPDF_DIR=$V4 OUT="$R/v0.4_sparse_nonoise.npz" ARGS="--no_noise" gpu $A --time=01:00:00 $J)
i=$(PPDF_DIR=$V4 OUT="$R/v0.4_stream_c{counts:.0e}_s{seed}.npz" ARGS="--model stream --counts 1e7 --seed 0" gpu $A --mem=64G --time=01:00:00 $J)
k=$(sbatch $A --parsable --job-name=mlem3d_cpu --partition=general-compute --qos=general-compute --cpus-per-task=4 \
    --mem=48G --time=04:00:00 --no-requeue --output=$D/logs/mlem3d_cpu_%j.out --export=ALL \
    --wrap "OMP_NUM_THREADS=4 $SPEBT_VENV/bin/python $CODE/recon/mlem_sparse_3d.py --ppdf_dir $V4 --device cpu \
            --out '$R/v0.4_sparse_cpu_c{counts:.0e}_s{seed}.npz' --counts 1e7 --seed 0")
echo "0.4 mm: matrix array $m; dense counts $e, dense no noise $f, sparse counts $g, sparse no noise $h, stream $i, CPU $k"
