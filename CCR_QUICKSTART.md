# Running the SC-SPECT design optimization on CCR

This guide sets up the optimization code on UB CCR and reproduces the CNR search we ran for the
small animal imaging (SAI) SC-SPECT system. The last section lists what is specific to SAI, for
adapting the search to another system such as brain SPECT.

Please use this repository (branch `master`). `spebt/geometries` is an older copy from September
that predates several metric fixes.

**What one design costs:** the pipeline builds the geometry, computes the system matrix (PPDFs) for
16 positions, measures resolution, ASCI and MPXI, then reconstructs a hot-rod phantom and measures
CNR. That is about 40 minutes on one CCR node, plus queue time.

## 1. Get the code

`/vscratch` was retired on 24 Nov 2026, so work in project space. On the UB VPN:

```bash
mkdir -p /projects/academic/rutaoyao/$USER
cd /projects/academic/rutaoyao/$USER
git clone https://github.com/Syedomershah99/spebt.git
export CODE=/projects/academic/rutaoyao/$USER/spebt/spebt
```

Every step below assumes `CODE` is set like this.

## 2. Python environment (once)

CCR provides Python 3.10, and `requirements.txt` pins botorch 0.16.1, the last release that supports
it. Keep the environment in your home directory: scratch is purged.

```bash
python3 -m venv ~/spebt-venv
~/spebt-venv/bin/pip install -r /projects/academic/rutaoyao/$USER/spebt/requirements.txt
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
CNR the optimizer maximizes. The job log is in `slurm_logs/out/`.

## 5. Starting designs

The search starts from 21 Latin hypercube designs. The settings below are the ones we used for SAI:
CNR as the only objective, MPXI kept between 1.5 and 2.5, and ring 2 limited to 960 crystals. Keep
them exported in the same shell for step 6.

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
