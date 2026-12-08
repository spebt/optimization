#!/bin/bash -l
# Images and maps of the headline design beside the two references, for the poster and the
# preprint, on one Grace node. Small outputs only, to $P/best_design:
#   recon_<name>.npz + dense_cnr_<name>.csv  ML-EM at seed SEED, T_SEC, every iterate to ITER
#                                            (iterate 150 must equal remeasure_held's dense_cnr)
#   maps_<name>.npz                          compute_design_maps.py (wFWHM, ASCI, sensitivity, PPDS)
# The PPDFs are hard-linked into this job's scratch folder, as remeasure.sh does, so the search
# folders are only read.
#
#   sbatch --qos=test --export=ALL,CODE=$P/code_da25588 best_design_figs.sh
# Other designs: ROWS="name|work dir|ring-I count;..." and HELD=<their re-measure folder>.
#
#SBATCH --job-name=best_design_figs
#SBATCH --account=su_ryao1_develop
#SBATCH --partition=grace
#SBATCH --exclude=alphagh01
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=01:00:00
#SBATCH --no-requeue
#SBATCH --output=/projects/su/ryao1/develop/oshah/best_design/job_%j.out

set -uo pipefail
P=/projects/su/ryao1/develop/oshah
CODE=${CODE:?set CODE to an archived code tree}
SCR=/ddn/scratch/suny/oshah
OUT=$P/best_design
SEED=${SEED:-40} T_SEC=${T_SEC:-10} ITER=${ITER:-150}
W=$SCR/best_design/job_${SLURM_JOB_ID:-local}
# name|work dir|ring-I detectors (validation_refs.csv; the headline's name)
DESIGNS=(
  "step2a__tmi_reference_000|$SCR/step2a/tmi_reference_000|480"
  "step2a__nd2fine_960|$SCR/step2a/nd2fine_960|582"
  "fresh_s28__mobo_0068_ap0.2785_nap191_nd1_414_nd2_960_d2_402_d3_512|$SCR/node7/fresh_s28/mobo_0068_ap0.2785_nap191_nd1_414_nd2_960_d2_402_d3_512|414"
)
[ -n "${ROWS:-}" ] && IFS=';' read -r -a DESIGNS <<< "$ROWS"
HELD=${HELD:-$P/remeasure_held}
export SPEBT_VENV=${SPEBT_VENV:-$HOME/venvs/spebt-arm64}
export CNR_CACHE_PPDFS=1 CUDA_VISIBLE_DEVICES="" HDF5_USE_FILE_LOCKING=FALSE MPLBACKEND=Agg
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=24
source "$SPEBT_VENV/bin/activate"
echo "job ${SLURM_JOB_ID:-local} on $(hostname) at $(date), code $(cat "$CODE/COMMIT")"
OPT=$CODE/optimization
PHANTOM=$CODE/data/sai_10mm/hot_rods_phantom_10.0_mm_x_10.0_mm.pt
mkdir -p "$W"

for row in "${DESIGNS[@]}"; do
  IFS='|' read -r name dir n1 <<< "$row"
  echo "== $name: $(ls "$dir"/position_*_ppdfs_t8_*.hdf5 2>/dev/null | wc -l) PPDF files," \
       "$(ls "$dir"/beams_properties_configuration_*.hdf5 2>/dev/null | wc -l) property files," \
       "$(ls "$dir"/beams_masks_configuration_*.hdf5 2>/dev/null | wc -l) mask files"
done

pids=()
for row in "${DESIGNS[@]}"; do
  IFS='|' read -r name dir n1 <<< "$row"
  (
    l=$W/$name; mkdir -p "$l"
    ln "$dir"/position_*_ppdfs_t8_*.hdf5 "$l"/ || { echo "$name: cannot link PPDFs"; exit 1; }
    sub=fig_N${ITER}_T${T_SEC}_seed$SEED
    python "$OPT/run_iter_count_pair.py" --work_dir "$l" --phantom_path "$PHANTOM" \
      --out_subdir $sub --seed "$SEED" --iterations "$ITER" --T_sec "$T_SEC" > "$W/recon_$name.log" 2>&1 \
      && cp "$l/$sub/recon_mlem_T8.npz" "$OUT/recon_$name.npz" \
      && cp "$l/$sub/dense_cnr.csv" "$OUT/dense_cnr_$name.csv"
    echo "$name recon exit $? at $(date)"
  ) &
  pids+=($!)
  ( python "$OPT/compute_design_maps.py" "$dir" "$n1" "$OUT/maps_$name.npz" > "$W/maps_$name.log" 2>&1
    echo "$name maps exit $? at $(date)" ) &
  pids+=($!)
done
wait "${pids[@]}"
cp "$W"/*.log "$OUT"/

# iterate ITER of this run must score what the held-out re-measurement recorded
python - "$OUT" "$HELD" "$SEED" "$ITER" "$T_SEC" "${DESIGNS[@]%%|*}" <<'EOF'
import glob, sys, pandas as pd
out, held, seed, it, t = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), float(sys.argv[5])
for name in sys.argv[6:]:
    try:
        a = pd.read_csv(f"{out}/dense_cnr_{name}.csv").set_index("iteration").cnr_sector_mean[it]
        b = pd.read_csv(glob.glob(f"{held}/{name}/remeasure_N*_T{t:g}_seed{seed}/dense_cnr.csv")[0]
                        ).set_index("iteration").cnr_sector_mean[it]
        print(f"{name[:40]:40s} CNR at {it}: {a:.6f}, held-out run {b:.6f}, {'SAME' if a == b else 'DIFFERENT'}")
    except Exception as e:
        print(f"{name[:40]:40s} check failed: {e}")
EOF
rm -rf "${W:?}"
[ -z "${SLURM_JOB_ID:-}" ] || sacct -j "$SLURM_JOB_ID" -X -n --format=JobID,Partition,QOS,Elapsed
