#!/bin/bash -l
# Stage 1 screen (make_screen.py, 66 designs in 4 shards). Per shard: rebuild.sh builds the
# designs, six at a time, copying each one's in-loop image, results and geometry log to
# $I/rebuild_logs as it finishes; then remeasure.sh scores every design on seeds 0 to 19
# at 200 ML-EM iterations into $P/screen1. Own scratch root, so no earlier rebuild is reused,
# and fresh_s28 mobo_0068 must reproduce its campaign values (rebuild.py).
#
#   C=$P/code_screen1 bash submit_screen.sh
P=/projects/su/ryao1/develop/oshah
C=${C:?set C to the code tree}
I=$P/remeasure_inputs/screen1
SCR1=/ddn/scratch/suny/oshah/screen1
for k in 0 1 2 3; do
  a=$(sbatch --parsable --qos=standard --time=05:00:00 --job-name=screen_build$k \
       --export=ALL,CODE=$C,SCR=$SCR1,CANDIDATES=$I/screen_shard$k.csv,LIST=$I/designs_shard$k.txt \
       "$C/optimization/eai/rebuild.sh") || exit 1
  b=$(sbatch --parsable --qos=standard --time=04:00:00 --job-name=screen_meas$k --dependency=afterok:"$a" \
       --export=ALL,CODE=$C,SCR=$SCR1,RUN=screen1,DESIGNS=$I/designs_shard$k.txt,SEED_FIRST=0,SEED_LAST=19,ITER=200 \
       "$C/optimization/eai/remeasure.sh") || exit 1
  echo "shard $k: build $a, measure $b"
done
