#!/bin/bash
# Stage 4 evaluation on CCR, by the rules in submit_stage4.sh (stage4_eval.py has them). Run on vortex:
#   C=/projects/academic/rutaoyao/Omer/stage4/code_eval bash submit_stage4_eval_ccr.sh
# Starts now: S (the nine-parameter design) rebuilt on CCR, its in-loop CNR and MPXI against stage 2's,
#   then S on held-out seeds 40-79 as a reference (agreement with its Empire AI values).
# After every stage 4 job ends (afterany): candidates (one per search) -> each on seeds 0-39 (array of 24)
#   -> headline.txt, read-only -> the headline on seeds 40-79 -> report.txt. All under $P/eval.
set -euo pipefail
P=/projects/academic/rutaoyao/Omer/stage4
C=${C:?set C to the code tree}
R=$P/eval
mkdir -p "$R/logs" "$R/sel" "$R/held" "$R/S"
export R SPEBT_VENV=$HOME/spebt-venv CODE_DIR=$C E=$C/optimization/eai
export PY=$SPEBT_VENV/bin/python PHANTOM_PATH=$C/data/sai_10mm/hot_rods_phantom_10.0_mm_x_10.0_mm.pt
export CUDA_VISIBLE_DEVICES= HDF5_USE_FILE_LOCKING=FALSE MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
O="--partition=general-compute --qos=general-compute --no-requeue --export=ALL --parsable"
CNR16="--cpus-per-task=16 --mem=40G --time=06:00:00"
S4=$(squeue -u "$USER" -h -o "%i %j" | awk '$2 ~ /^s4_s2/ {print $1}' | sort -u | paste -sd: -)
[ -n "$S4" ] || { echo "no stage 4 job in the queue"; exit 1; }

# S: stage4_warm.csv row s2b_fresh_s114_mobo_0094, under its stage 2 name (the in-loop seed comes from it)
SC=mobo_0094_ap0.2326_nap211_nd1_372_nd2_960_d2_410_d3_618_t1.93_c85.0_d1_230
export SC
a=$(sbatch $O --job-name=s4e_Sbuild --cpus-per-task=32 --mem=64G --time=04:00:00 --output="$R/logs/Sbuild_%j.out" \
    --wrap 'source $SPEBT_VENV/bin/activate && CNR_CACHE_PPDFS=1 CNR_DRAWS=2 CNR_THREADS=16 CONFIG_NAME=$SC WORK_DIR=$R/S/$SC \
      APERTURE_DIAM=0.232573940772234 N_APERTURES=211 N_DET_RING1=372 N_DET_RING2=960 D2_INNER=410.1586783018397 \
      D3_INNER=618.0 A_MM=0.2 B_MM=0.2 RING_THICKNESS_MM=1.9343588103799367 COLL_INNER_DIAM=85.0 D1_INNER=230.0 \
      D4_INNER=650.0 RESULTS_CSV=$R/S/results.csv bash $CODE_DIR/optimization/run_sai_pipeline.sh')
b=$(sbatch $O --job-name=s4e_Sheld $CNR16 --dependency=afterok:$a --output="$R/logs/Sheld_%j.out" \
    --wrap 'OMP_NUM_THREADS=16 $PY $E/stage4_remeasure.py --name S__$SC --work_dir $R/S/$SC --seeds 40 79 --reference \
      --out_csv $R/held/S.csv --phantom_path $PHANTOM_PATH')

c=$(sbatch $O --job-name=s4e_cand --cpus-per-task=1 --mem=4G --time=01:00:00 --dependency=afterany:$S4 \
    --output="$R/logs/cand_%j.out" --wrap '$PY $E/stage4_eval.py candidates --searches '"$P"'/searches --run $R')
d=$(sbatch $O --job-name=s4e_sel $CNR16 --array=0-23 --dependency=afterok:$c --output="$R/logs/sel_%A_%a.out" \
    --wrap 'l=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" $R/designs.txt); [ -n "$l" ] || exit 0
      n=$(printf "%s\n" "$l" | cut -f1); w=$(printf "%s\n" "$l" | cut -f2)
      OMP_NUM_THREADS=16 $PY $E/stage4_remeasure.py --name "$n" --work_dir "$w" --seeds 0 39 \
        --out_csv "$R/sel/$n.csv" --phantom_path $PHANTOM_PATH')
e=$(sbatch $O --job-name=s4e_decide --cpus-per-task=1 --mem=4G --time=00:30:00 --dependency=afterok:$d \
    --output="$R/logs/decide_%j.out" --wrap '$PY $E/stage4_eval.py decide --run $R')
f=$(sbatch $O --job-name=s4e_held $CNR16 --dependency=afterok:$e --output="$R/logs/held_%j.out" \
    --wrap 'n=$(head -1 $R/headline.txt); w=$(awk -F"\t" -v n="$n" "\$1 == n {print \$2}" $R/designs.txt)
      OMP_NUM_THREADS=16 $PY $E/stage4_remeasure.py --name "$n" --work_dir "$w" --seeds 40 79 \
        --headline $R/headline.txt --out_csv $R/held/headline.csv --phantom_path $PHANTOM_PATH')
g=$(sbatch $O --job-name=s4e_report --cpus-per-task=1 --mem=4G --time=00:30:00 --dependency=afterok:$f:$b \
    --output="$R/logs/report_%j.out" --wrap '$PY $E/stage4_eval.py report --run $R --results $E/results')
echo "S: rebuild $a, held-out $b | after stage 4 ($(echo "$S4" | tr : '\n' | wc -l) jobs): candidates $c," \
     "selection $d (24), headline $e, held-out $f, report $g -> $R/report.txt"
