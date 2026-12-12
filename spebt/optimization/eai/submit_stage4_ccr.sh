#!/bin/bash
# Stage 4 on UB CCR (11 Dec 2026: the Empire AI login lost its authenticator). The 24 searches of
# submit_stage4.sh, with the same box, starts, rules and settings (see its header), one search per
# CCR job: run_node_searches.sh with MOBO_EXECUTOR=local, so each design runs inside the job as on
# Empire AI. 32 CPUs, the pipeline's 16 ray-tracing processes x 2 threads; on 36 CPUs a design took
# about 24 min on 10 Dec. Each job has two follow-ups that resume its search (3 x 72 h).
#   C=/projects/academic/rutaoyao/Omer/stage4/code bash submit_stage4_ccr.sh [smoke]
# "smoke": one small search (6 starts, 1 optimizer iteration) to exercise the whole path first.
set -e
P=/projects/academic/rutaoyao/Omer/stage4
C=${C:?set C to the code tree}
L=$C/optimization/eai/run_node_searches.sh
export MOBO_EXTRA_PARAMS=ring_thickness_mm,coll_inner_diam_mm,d1_inner_mm,d4_inner_mm
export MOBO_BOUNDS=aperture_diam_mm:0.10:1.0,n_apertures:60:480,n_det_ring2:180:1362,d2_inner_mm:182:540,d3_inner_mm:385:768,ring_thickness_mm:1.0:4.0,coll_inner_diam_mm:55:120,d1_inner_mm:150:330
export P SPEBT_VENV=$HOME/spebt-venv
O="--partition=general-compute --qos=general-compute --cpus-per-task=32 --mem=64G --time=72:00:00 --no-requeue"
mkdir -p "$P/logs"

sub() {  # LHS seed(s), search root, MAX_ITERS, extra SETUP, job name, follow-ups
  local e a k
  e="ALL,CODE=$C,SEARCH_ROOT=$2,SETUP=--warm 0 --seeds $1 --warm_csv $C/optimization/eai/stage4_warm.csv $4,MAX_ITERS=$3,CNR_DRAWS=2,CNR_THREADS=16,KEEP_TOP=1,MIRROR=$P/mirror,MOBO_RING2_MAX=1362"
  a=$(sbatch --parsable $O --job-name="$5" --output="$P/logs/$5_%j.out" --export="$e" --wrap "bash $L")
  echo -n "$5: $a"
  for k in $(seq 1 "$6"); do
    a=$(sbatch --parsable $O --job-name="$5" --output="$P/logs/$5_%j.out" --dependency=afterany:"$a" \
         --export="$e" --wrap "bash $L")
    echo -n " then $a"
  done
  echo
}

if [ "${1:-}" = smoke ]; then
  sub 903 "$P/smoke" 1 "--n_start 6 --prefix t_" s4_smoke 0
else
  for sd in $(seq 201 224); do
    sub "$sd" "$P/searches/s$sd" 100 "" "s4_s$sd" 2
  done
fi
