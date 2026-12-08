#!/bin/bash -l
# Stage 3 (make_stage3.py), one shard on one Grace node: build its random-placement designs
# (rebuild.sh, six at a time), score them on noise seeds 0 to 4 at 150 ML-EM iterations
# (remeasure.sh, run inside this job, into $P/stage3), then delete their PPDFs, so only the
# shards running at once hold any. Stops itself at FULL_AT of the /ddn quota and does not
# start above it (Empire AI, 1 Dec 2026: stay under 4.5 TB).
#
#   sbatch --qos=standard --time=04:00:00 --export=ALL,CODE=$P/code_stage3,STAGE3_SHARD=0 run_stage3_shard.sh
#
#SBATCH --job-name=stage3
#SBATCH --account=su_ryao1_develop
#SBATCH --partition=grace
#SBATCH --exclude=alphagh01,betagg02
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --no-requeue
#SBATCH --output=/projects/su/ryao1/develop/oshah/logs/stage3_%j.out

set -uo pipefail
P=/projects/su/ryao1/develop/oshah
CODE=${CODE:?set CODE to the stage 3 code tree}
K=${STAGE3_SHARD:?set STAGE3_SHARD}
I=$P/remeasure_inputs/stage3
SCR3=/ddn/scratch/suny/oshah/stage3
JOB=${SLURM_JOB_ID:-local}
FULL_AT=${FULL_AT:-0.85}
scratch_full() {
  lfs quota -u "$USER" /ddn/scratch 2>/dev/null |
    awk -v t="$FULL_AT" 'NR==3 {u=$2; gsub(/\*/, "", u); if ($4 > 0 && u / $4 >= t) f=1} END {exit !f}'
}
scratch_full && { echo "scratch is at least $FULL_AT of its quota at $(date): not starting"; exit 1; }
( while sleep 600; do
    echo "[$(date +%H:%M)] scratch: $(lfs quota -h -u "$USER" /ddn/scratch 2>/dev/null | awk 'NR==3 {print $2 " of " $4}')"
    if scratch_full; then
      echo "[$(date +%H:%M)] scratch is at least $FULL_AT of its quota: stopping job $JOB"
      [ "$JOB" != local ] && scancel "$JOB"
    fi
  done ) &
WATCH=$!
trap 'kill $WATCH 2>/dev/null' EXIT

echo "stage 3 shard $K, job $JOB on $(hostname) at $(date), code $(cat "$CODE/COMMIT")"
CANDIDATES=$I/stage3_shard$K.csv LIST=$I/designs_shard$K.txt SCR=$SCR3 \
  bash "$CODE/optimization/eai/rebuild.sh" || { echo "ERROR: build failed, PPDFs kept"; exit 1; }
RUN=stage3 DESIGNS=$I/designs_shard$K.txt SCR=$SCR3 SEED_FIRST=0 SEED_LAST=4 ITER=150 T_SEC=10 \
  bash "$CODE/optimization/eai/remeasure.sh" || { echo "ERROR: scoring failed, PPDFs kept"; exit 1; }
while IFS= read -r d; do
  case "$d" in "$SCR3"/rebuild/stage3*/*) rm -f "$d"/position_*_ppdfs_t8_*.hdf5 ;; esac
done < "$I/designs_shard$K.txt"
echo "shard $K done at $(date): PPDFs of $(wc -l < "$I/designs_shard$K.txt") designs deleted"
