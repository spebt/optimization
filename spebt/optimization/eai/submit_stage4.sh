#!/bin/bash -l
# Stage 4 (Dec 2026): 24 fresh 10-D CNR searches in a widened box, on 4 Grace nodes, six per node.
#
# Why: the stage 2 top designs sat on the edges of its box. Of the top 5% inside the MPXI window,
# 68% had ring 1 at its 230 mm floor, 50% the collimator at its 85 mm ceiling, 41% apertures at
# 0.2 mm, 37% ring 2 at 960 crystals, 35% ring 3 at 618 mm (ring 4 fixed at 650) and 34% ring 2
# at its 292 mm floor. Omer, 10 Dec: widen all of them, apertures evenly spaced, and compare the
# result with the nine-parameter design.
#
# Design vector: the nine of stage 2 + ring 4's diameter (mobo_agent.EXTRA_PARAMS), in the box of
# MOBO_BOUNDS below; ring 1 stays 10 mm outside the collimator, rings 10 mm apart, crystals packed.
# Each search: its own 21 LHS designs (seeds 201 to 224, all pass the spread check; all 504 build
# in the geometry generator) plus the 24 stage 2 search bests (stage4_warm.csv: their seed 0-39
# means, ring 4 at 650), then 100 optimizer iterations; 2 noise draws per design; KEEP_TOP=1.
#
# Analysis, fixed before any result (10 Dec 2026):
#   Candidates: each search's best design inside the MPXI window (1.5 to 2.5) among those this
#     stage scored (its lhs10d_ starts and its optimizer's mobo_ designs, not the copied rows).
#   Selection: all 24 candidates re-measured on noise seeds 0 to 39 at 150 ML-EM iterations,
#     T_sec 10, evenly spaced apertures. The headline is the highest mean; its name is committed
#     before the held-out run.
#   Held-out: the headline on seeds 40 to 79, against S, the nine-parameter design (fresh_s114
#     mobo_0094: 4.947 on these seeds), with a Welch 95% interval. The headline is claimed better
#     than S only if that interval excludes 0; otherwise the widened box gives the same CNR.
#
# Each node gets a 2-day job and a follow-up that resumes it if the first runs out.
#   C=$P/code_stage4 bash submit_stage4.sh
set -e
P=/projects/su/ryao1/develop/oshah
C=${C:?set C to the code tree}
L=$C/optimization/eai/run_node_searches.sh
S=/ddn/scratch/suny/oshah/stage4
# Both hold commas, which sbatch --export would split: exported here and passed by ALL.
export MOBO_EXTRA_PARAMS=ring_thickness_mm,coll_inner_diam_mm,d1_inner_mm,d4_inner_mm
export MOBO_BOUNDS=aperture_diam_mm:0.10:1.0,n_apertures:60:480,n_det_ring2:180:1362,d2_inner_mm:182:540,d3_inner_mm:385:768,ring_thickness_mm:1.0:4.0,coll_inner_diam_mm:55:120,d1_inner_mm:150:330
X=--exclude=alphagh01,betagg02

sub() {  # node number, first LHS seed
  local a b e="ALL,CODE=$C,SEARCH_ROOT=$S/node$1,SETUP=--warm 0 --fresh 6 --first_seed $2 --warm_csv $C/optimization/eai/stage4_warm.csv,MAX_ITERS=100,CNR_DRAWS=2,CNR_THREADS=4,KEEP_TOP=1,MIRROR=$P/mirror_stage4,FULL_AT=0.85,MOBO_RING2_MAX=1362"
  a=$(sbatch --parsable --qos=standard --time=2-00:00:00 --no-requeue $X --job-name="s4_node$1" \
       ${DEP:+--dependency=afterok:$DEP} --export="$e" "$L")
  b=$(sbatch --parsable --qos=standard --time=2-00:00:00 --no-requeue $X --job-name="s4_node${1}b" \
       --dependency=afterany:"$a" --export="$e" "$L")
  echo "node$1 (seeds $2 to $(($2 + 5))): $a then $b"
}

mkdir -p "$P/mirror_stage4"
sub 1 201
sub 2 207
sub 3 213
sub 4 219
