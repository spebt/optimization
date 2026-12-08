#!/bin/bash -l
# Stage 2 test (Nov 2026): one Grace node running six fresh 9-D searches, as production will.
# Design vector = the six + collimator thickness and diameter + ring 1 diameter
# (mobo_agent.EXTRA_PARAMS); 10 Latin hypercube starts per search (seeds 106 to 111, which pass
# the spread check at 10), then 2 optimizer iterations; CNR averaged over 4 noise draws.
# Checks the 9-D chain end to end on Grace and measures node-hours per design before the launch.
#
#   C=$P/code_stage2 bash submit_stage2_test.sh
P=/projects/su/ryao1/develop/oshah
C=${C:?set C to the code tree}
# Holds commas, which sbatch --export would split: exported here and passed by ALL.
export MOBO_EXTRA_PARAMS=ring_thickness_mm,coll_inner_diam_mm,d1_inner_mm
sbatch --parsable --qos=standard --time=10:00:00 --job-name=stage2_test \
  --export=ALL,CODE=$C,SEARCH_ROOT=/ddn/scratch/suny/oshah/stage2_test,SETUP="--warm 0 --fresh 6 --first_seed 106 --n_start 10 --prefix t_",MAX_ITERS=2,CNR_DRAWS=4,CNR_THREADS=4,MIRROR=$P/mirror_stage2_test \
  "$C/optimization/eai/run_node_searches.sh"
