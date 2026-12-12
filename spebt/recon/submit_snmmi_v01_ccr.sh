#!/bin/bash
# SNMMI 2027 abstract 1: the 0.1 mm benchmark matrix (dense, about 1.29 TB on the group volume) and its
# reconstruction, 12 Dec 2026. Run on vortex. The last job deletes the matrix once both reconstructions have
# succeeded and written their files; if a job fails the matrix stays for a resubmit (finished chunks are skipped).
set -euo pipefail
D=/projects/academic/rutaoyao/Omer/ppdf3d
CODE=$D/code_1212b
export D CODE SPEBT_VENV=$D/venv-cu126
export LAYOUT_FILE=$CODE/geometry/scanner_layouts_24a4365260a3f68491dfa8ca55e0ecc2_rot2_ang1p0deg_trans1x1_step0p0x0p0.tensor
R=$D/results/snmmi
V1=$D/sai_benchmark_v0.1
mkdir -p "$R" "$V1"
df -h /projects/academic/rutaoyao | tail -1
# 16 projection sets x 30 chunks of 112 crystals: 2.7 GB each, about 3-5 h on one core (Mac 21 s per crystal);
# 480 tasks, as the QOS allows 1,000 queued jobs per user
m=$(VOXEL=0.1 CHUNK=112 OUT=$V1 sbatch --parsable --export=ALL --array=0-479%200 --mem=8G --time=08:00:00 \
    --output=$D/logs/ppdf3d_v0.1_%A_%a.out $CODE/pymatcal/ppdf3d_ccr.sh)
# the sparse model (about 175 GB) is larger than any CCR GPU: it stays in pinned host memory and streams
J=$CODE/recon/mlem_sparse_3d_ccr.sh
G="--output=$D/logs/mlem3d_%j.out --export=ALL --parsable --dependency=afterok:$m --mem=320G"
a=$(PPDF_DIR=$V1 OUT="$R/v0.1_sparse_stream_nonoise.npz" ARGS="--model sparse_stream --no_noise" \
    sbatch $G --time=06:00:00 $J)
b=$(PPDF_DIR=$V1 OUT="$R/v0.1_sparse_stream_c{counts:.0e}_s{seed}.npz" ARGS="--model sparse_stream --counts 1e7 1e8 1e9 --seed 0" \
    sbatch $G --time=10:00:00 $J)
outs="$R/v0.1_sparse_stream_nonoise.npz"
for c in 1e+07 1e+08 1e+09; do outs="$outs $R/v0.1_sparse_stream_c${c}_s0.npz"; done
k=$(sbatch --parsable --dependency=afterok:$a:$b --job-name=free_v0.1 --partition=general-compute --qos=general-compute \
    --cpus-per-task=1 --mem=1G --time=01:00:00 --no-requeue --output=$D/logs/free_v0.1_%j.out \
    --wrap "set -e; for f in $outs; do test -s \$f; done; du -sh $V1; rm -f $V1/position_*_v0.1_*.hdf5 $V1/*.part; rmdir $V1; df -h /projects/academic/rutaoyao | tail -1")
echo "0.1 mm: matrix array $m; recon no noise $a, counts 1e7 1e8 1e9 $b; matrix deleted by $k after both succeed"
