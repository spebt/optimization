#!/bin/bash -l
# Stage 2 (Nov 2026): 24 fresh 9-D CNR searches on 4 Grace nodes, six per node.
# Design vector = the six + collimator thickness and diameter + ring 1 diameter
# (mobo_agent.EXTRA_PARAMS); 21 Latin hypercube starts per search (seeds 101 to 124,
# all pass the spread check at 21), then 100 optimizer iterations.
# From the test (job 229655): ~23 min per design at six per node with 2 noise draws,
# so ~47 h per search and ~90 SU in all; ~8.3 GB of PPDFs per design, so only the
# top KEEP_TOP=1 by CNR overall, inside the MPXI window and among the optimizer's keep
# theirs (worst case ~1.2 TB with the in-flight and recent designs).
# Run 1 (stage2/, 29 Nov) filled scratch: its prune skipped the lhs9d_ starts. This is
# run 2 (stage2b/), with that fixed and a guard that stops a job at 93% of the quota
# (85% and no automatic requeue for the follow-ups after Empire AI's 1 Dec request).
# Each node gets a 2-day job and a follow-up that resumes it if the first runs out.
# DEP=<job id> holds the jobs until that job (the scratch cleanup) succeeds.
#
#   C=$P/code_stage2b DEP=<cleanup job> bash submit_stage2.sh
set -e
P=/projects/su/ryao1/develop/oshah
C=${C:?set C to the code tree}
L=$C/optimization/eai/run_node_searches.sh
S=/ddn/scratch/suny/oshah/stage2b
# Holds commas, which sbatch --export would split: exported here and passed by ALL.
export MOBO_EXTRA_PARAMS=ring_thickness_mm,coll_inner_diam_mm,d1_inner_mm
# betagg02 has no /ddn (run 1's follow-up failed there); replaces the script's --exclude.
X=--exclude=alphagh01,betagg02

sub() {  # node number, first LHS seed
  local a b e="ALL,CODE=$C,SEARCH_ROOT=$S/node$1,SETUP=--warm 0 --fresh 6 --first_seed $2,MAX_ITERS=100,CNR_DRAWS=2,CNR_THREADS=4,KEEP_TOP=1,MIRROR=$P/mirror_stage2b,FULL_AT=0.85"
  a=$(sbatch --parsable --qos=standard --time=2-00:00:00 --no-requeue $X --job-name="s2b_node$1" \
       ${DEP:+--dependency=afterok:$DEP} --export="$e" "$L")
  b=$(sbatch --parsable --qos=standard --time=2-00:00:00 --no-requeue $X --job-name="s2b_node${1}b" \
       --dependency=afterany:"$a" --export="$e" "$L")
  echo "node$1 (seeds $2 to $(($2 + 5))): $a then $b"
}

mkdir -p "$P/mirror_stage2b"
sub 1 101
sub 2 107
sub 3 113
sub 4 119
