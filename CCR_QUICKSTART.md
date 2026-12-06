# Running the SC-SPECT design optimization on CCR

This guide sets up the optimization code on UB CCR's CPU nodes, runs the CNR search we used for the
small animal imaging (SAI) SC-SPECT system, and reproduces the Empire AI results (section 8). The
last section lists what is specific to SAI, for adapting the search to another system such as
brain SPECT.

Use this repository, `spebt/optimization` (branch `master`). `spebt/geometries` is an older copy
from September that predates several metric fixes.

**What one design costs:** the pipeline builds the geometry, computes the system matrix (PPDFs) for
16 positions, measures resolution, ASCI and MPXI, then reconstructs a hot-rod phantom and measures
CNR. That is about 40 minutes on one CCR node, plus queue time.

## 1. Get the code

`/vscratch` was retired on 24 Nov 2026, so work in project space. On the UB VPN:

```bash
mkdir -p /projects/academic/rutaoyao/$USER
cd /projects/academic/rutaoyao/$USER
git clone https://github.com/spebt/optimization.git
export CODE=/projects/academic/rutaoyao/$USER/optimization/spebt
```

Every step below assumes `CODE` is set like this.

## 2. Python environment (once)

CCR provides Python 3.10, and `requirements.txt` pins botorch 0.16.1, the last release that supports
it. Keep the environment in your home directory: scratch is purged.

```bash
python3 -m venv ~/spebt-venv
~/spebt-venv/bin/pip install -r /projects/academic/rutaoyao/$USER/optimization/requirements.txt
```

The scripts activate `~/spebt-venv` themselves. To use another location, set `SPEBT_VENV`.

## 3. Point the scripts at your copy

Four scripts still name my old `/vscratch` folder, and two send failure emails to me. This
repoints them:

```bash
cd $CODE/optimization
sed -i "s#/vscratch/grp-rutaoyao/Omer/spebt/spebt/spebt#$CODE#g" run_sai_pipeline.sh run_mobo_loop.py submit_mobo.sh submit_lhs6d_seeds.sh
sed -i "s#syedomer@buffalo.edu#$USER@buffalo.edu#" run_sai_pipeline.sh submit_mobo.sh
grep -n "grp-rutaoyao/Omer" run_sai_pipeline.sh run_mobo_loop.py submit_mobo.sh submit_lhs6d_seeds.sh
```

The last command should print nothing.

## 4. Test one design

This runs the system with its built detector rings (480, 720, 960 and 1200 crystals; rings 2 and 3
at 390 and 520 mm), using 180 apertures of 0.4 mm:

```bash
cd $CODE/optimization
mkdir -p slurm_logs/out slurm_logs/err test_run
sbatch --export=ALL,CODE_DIR=$CODE,CONFIG_NAME=test_000,WORK_DIR=$CODE/optimization/test_run/test_000,RESULTS_CSV=$CODE/optimization/test_run/results.csv,APERTURE_DIAM=0.4,N_APERTURES=180 run_sai_pipeline.sh
```

When it finishes, `test_run/results.csv` has one row with the metrics and `cnr_sector_mean`, the
CNR the optimizer maximizes; for this design it is about 3.6. The job log is in `slurm_logs/out/`.

## 5. Starting designs

The search starts from 21 Latin hypercube designs. The settings below are the ones we used for SAI,
on CCR and on Empire AI: CNR as the only objective, MPXI kept between 1.5 and 2.5, and ring 2
limited to 960 crystals. Keep them exported in the same shell for step 6.

```bash
cd $CODE/optimization
source ~/spebt-venv/bin/activate
export MOBO_OBJECTIVES=cnr_sector_mean MOBO_CONSTRAINTS=mpxi_windowed_active_mean:1.5:2.5 MOBO_RING2_MAX=960
python make_lhs6d_seeds.py --n_seeds 21 --seed 0 --out lhs6d_seeds.csv
mkdir -p results/slurm_logs/out results/slurm_logs/err
sbatch --array=0-20%8 submit_lhs6d_seeds.sh
```

Each array task writes its own CSV under `results/lhs6d_seed_out/`. When all 21 have finished, put
them into the search's results file:

```bash
python merge_lhs6d_seeds.py --arms results
```

## 6. Run the optimizer

The controller proposes one design at a time, submits it as its own job, waits for the result, and
repeats. Set 100 iterations and submit it from the same shell as step 5:

```bash
cd $CODE/optimization
sed -i 's/--max_iters 420/--max_iters 100/' submit_mobo.sh
sbatch --export=ALL submit_mobo.sh
```

With queue time, 100 designs take several days. The controller job has a 72 hour limit; if it ends
first, submit it again the same way and it continues from where it stopped.

**Where the results are**, all in `$CODE/optimization/results/`:

- `results_summary_mobo.csv`: one row per design, with its parameters and metrics
- `mobo_manifest.csv`: what the optimizer proposed at each iteration
- `slurm_logs/out/mobo_<job>.out`: the controller log

## 7. Moving to another system

These settings are specific to SAI and need changing for brain SPECT:

| What | Where |
|---|---|
| Fixed hardware: collimator inner diameter 67.5 mm, rings 1 and 4 at 260 and 650 mm, 0.8 mm minimum aperture spacing, 10 mm ring clearance, 10 mm FOV | `geometry/generate_mph_scanner_circularfov.py` |
| Image grid for the system matrix: 200 x 200 pixels over 10 x 10 mm | `pymatcal/arg_ppdf_t8.py` (`FOV_NPIX`, `FOV_SIZE_MM`) |
| Reconstruction grid (must match) and the CNR regions: six angular sectors of the hot-rod phantom | `recon/run_recon_comparison.py` (`IMG_DIM`, `compute_cnr`) |
| Phantom: 10 mm hot rods | `data/sai_10mm/`, set by `PHANTOM_PATH` in `optimization/run_sai_pipeline.sh` |
| Search space: parameters, bounds and feasibility rules | `optimization/mobo_agent.py` (`PARAM_NAMES`, `BOUNDS_MIN`, `BOUNDS_MAX`, `is_feasible_full`) |
| MPXI window 1.5 to 2.5: chosen from the SAI results, so check it for a new system | `MOBO_CONSTRAINTS` in step 5 |

## 8. Reproduce the Empire AI results

The Empire AI campaign (Oct to Nov 2026) ran this same code on CPU nodes with the settings of steps
5 and 6: 24 CNR-only searches, each with 21 starting designs and 100 optimizer iterations. Its best
design came from search 28:

| Parameter | Value |
|---|---|
| Aperture diameter | 0.2785 mm |
| Apertures | 191 |
| Ring 1 / ring 2 crystals | 414 / 960 |
| Ring 2 / ring 3 inner diameter | 401.5 / 512.3 mm |

Its CNR, re-measured on 40 held-out noise seeds (40 to 79) at 150 iterations, was 4.96 (SD 0.11 per
seed), against 3.57 for the built system on the same seeds. The per-search results are in
`optimization/eai/results/` (`searches_best.csv`, `heldout_designs.csv`).

**8a. Rebuild the best design and check its metrics** (about 1 hour plus queue):

```bash
cd $CODE/optimization
mkdir -p eai_check
sbatch --export=ALL,CODE_DIR=$CODE,CONFIG_NAME=mobo_0068_ap0.2785_nap191_nd1_414_nd2_960_d2_402_d3_512,WORK_DIR=$CODE/optimization/eai_check/headline,RESULTS_CSV=$CODE/optimization/eai_check/results.csv,APERTURE_DIAM=0.2785178672810654,N_APERTURES=191,N_DET_RING1=414,N_DET_RING2=960,D2_INNER=401.5339637511977,D3_INNER=512.3222874275268 run_sai_pipeline.sh
```

Compare `eai_check/results.csv` with the Empire AI values:

| Column | Empire AI | What to expect |
|---|---|---|
| `mpxi_windowed_active_mean` | 1.959 | the same: no noise involved |
| `asci_pct` | 99.99 | the same |
| `sensitivity_total` | 1.873 | the same |
| `cnr_sector_mean` | 5.20 | close: one noise draw, seeded from the design name |

The FWHM columns will differ: their radial projection was corrected after the campaign
(commit 6e0c79f). FWHM is not used by the CNR search.

**8b. Re-measure its CNR on held-out seeds** (about 10 minutes for 10 seeds):

```bash
cd $CODE/optimization
sbatch --partition=general-compute --qos=general-compute --cpus-per-task=8 --mem=32G --time=02:00:00 --wrap "cd $CODE/optimization && for s in 40 41 42 43 44 45 46 47 48 49; do ~/spebt-venv/bin/python run_iter_count_pair.py --work_dir eai_check/headline --phantom_path $CODE/data/sai_10mm/hot_rods_phantom_10.0_mm_x_10.0_mm.pt --out_subdir heldout_seed\$s --seed \$s --iterations 150 --T_sec 10; done"
```

Then average iteration 150 over the 10 seeds:

```bash
~/spebt-venv/bin/python -c "import glob, pandas as pd; v = [pd.read_csv(f).set_index('iteration').cnr_sector_mean[150] for f in glob.glob('eai_check/headline/heldout_seed*/dense_cnr.csv')]; print(len(v), 'seeds, mean CNR', round(sum(v) / len(v), 3))"
```

The mean should be within about 0.07 of 4.96. On Empire AI, seed 40 alone gave 5.049.

**8c. Re-run one search** (about 80 node-hours, several days with queue time): search 28, which
found this design, started from the 21 designs this command regenerates exactly. Run it in place of
the `make_lhs6d_seeds.py` line in step 5, then continue with steps 5 and 6 as written:

```bash
python make_lhs6d_seeds.py --n_seeds 21 --seed 28 --prefix lhs6d_e28_ --out lhs6d_seeds.csv
```

The optimizer's path can differ in detail between machines, so compare where the search ends rather
than design by design. Other searches used seeds 10 to 30 with the matching prefix
(`--seed 29 --prefix lhs6d_e29_`, and so on).
