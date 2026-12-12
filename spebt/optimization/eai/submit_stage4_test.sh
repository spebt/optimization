#!/bin/bash -l
# Stage 4 test: one Grace node, six 10-D searches in the widened box, 6 LHS starts each (seeds
# that pass the spread check at 6) plus the 24 copied stage 2 bests, then 2 optimizer iterations.
# Checks on Empire AI what the Mac tests cannot: the pipeline building and scoring designs from
# the new box (ring 4 passed through), a warm-started results table gaining full metrics rows,
# 10-D proposals, and the prune deleting lhs10d_ designs. About 2 SU.
#   C=$P/code_stage4 bash submit_stage4_test.sh
set -e
P=/projects/su/ryao1/develop/oshah
C=${C:?set C to the code tree}
export MOBO_EXTRA_PARAMS=ring_thickness_mm,coll_inner_diam_mm,d1_inner_mm,d4_inner_mm
export MOBO_BOUNDS=aperture_diam_mm:0.10:1.0,n_apertures:60:480,n_det_ring2:180:1362,d2_inner_mm:182:540,d3_inner_mm:385:768,ring_thickness_mm:1.0:4.0,coll_inner_diam_mm:55:120,d1_inner_mm:150:330
sbatch --parsable --qos=standard --time=08:00:00 --no-requeue --exclude=alphagh01,betagg02 --job-name=stage4_test \
  --export="ALL,CODE=$C,SEARCH_ROOT=/ddn/scratch/suny/oshah/stage4_test,SETUP=--warm 0 --seeds 903 905 912 918 921 924 --n_start 6 --prefix t_ --warm_csv $C/optimization/eai/stage4_warm.csv,MAX_ITERS=2,CNR_DRAWS=2,CNR_THREADS=4,KEEP_TOP=1,MIRROR=$P/mirror_stage4_test,FULL_AT=0.85,MOBO_RING2_MAX=1362" \
  "$C/optimization/eai/run_node_searches.sh"
