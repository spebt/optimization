#!/usr/bin/env python3
"""Stage 4 analysis on CCR, by the rules fixed in submit_stage4.sh before any result (10 Dec 2026).

  candidates  each search's best design inside the MPXI window (1.5 to 2.5) among the designs this stage
              scored (lhs10d_ starts and mobo_ proposals, not the copied s2b_ rows), by in-loop CNR; its 16
              PPDF files are hard-linked into RUN/links/<search>__<design>, out of reach of any prune.
              Writes RUN/candidates.csv and RUN/designs.txt (name, link directory).
  decide      the headline is the candidate with the highest mean CNR at 150 ML-EM iterations over seeds
              0 to 39 (RUN/sel/*.csv, stage4_remeasure.py). Writes RUN/headline.txt, read-only, before any
              held-out run; refuses to overwrite one.
  report      the headline on seeds 40 to 79 against S, the nine-parameter design (its Empire AI held-out
              values, stage2b_heldout.csv cnr_9d, 4.947), Welch 95% interval: better than S only if the
              interval excludes 0. Also S rebuilt on CCR (in-loop and per-seed agreement with Empire AI),
              the headline against the MIC 2026 design and the benchmark, and the selection table.

  python stage4_eval.py candidates --searches /projects/.../stage4/searches --run RUN
  python stage4_eval.py decide --run RUN
  python stage4_eval.py report --run RUN --results eai/results
"""
import argparse
import datetime
import glob
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

MPXI, CNR = "mpxi_windowed_active_mean", "cnr_sector_mean"
DESIGN = ["aperture_diam_mm", "n_apertures", "n_det_ring1", "n_det_ring2", "d2_inner_mm", "d3_inner_mm",
          "ring_thickness_mm", "coll_inner_diam_mm", "d1_inner_mm", "d4_inner_mm"]
SEL, HELD = range(0, 40), range(40, 80)
S_NAME = "fresh_s114__mobo_0094_ap0.2326_nap211_nd1_372_nd2_960_d2_410_d3_618_t1.93_c85.0_d1_230"


def candidates(a):
    files = sorted(glob.glob(os.path.join(a.searches, "s*", "fresh_s*", "results_summary_mobo.csv")))
    assert len(files) == 24, f"{len(files)} searches, expected 24"
    rows, links = [], os.path.join(a.run, "links")
    for f in files:
        search = os.path.basename(os.path.dirname(f))
        d = pd.read_csv(f)
        d = d[d.config.astype(str).str.match(r"(lhs10d_|mobo_)")].dropna(subset=[CNR])
        w = d[(d[MPXI] >= 1.5) & (d[MPXI] <= 2.5)]
        if w.empty:
            print(f"WARNING {search}: no scored design inside the MPXI window")
            continue
        b = w.loc[w[CNR].idxmax()]
        src = os.path.join(os.path.dirname(f), b.config)
        ppdfs = sorted(glob.glob(os.path.join(src, "position_*_ppdfs_t8_*.hdf5")))
        name = f"{search}__{b.config}"
        dst = os.path.join(links, name)
        os.makedirs(dst, exist_ok=True)
        for p in ppdfs:
            t = os.path.join(dst, os.path.basename(p))
            if not os.path.exists(t):
                os.link(p, t)
        rows.append(dict(search=search, name=name, work_dir=dst, n_ppdf=len(ppdfs), inloop=b[CNR], mpxi=b[MPXI],
                         n_mobo=int(d.config.str.startswith("mobo_").sum()), **{k: b[k] for k in DESIGN}))
    c = pd.DataFrame(rows)
    c.to_csv(os.path.join(a.run, "candidates.csv"), index=False)
    c[["name", "work_dir"]].to_csv(os.path.join(a.run, "designs.txt"), sep="\t", header=False, index=False)
    print(c[["search", "inloop", "mpxi", "n_mobo", "n_ppdf"]].to_string(index=False))
    short = c[c.n_mobo < 100]
    if len(short):
        print(f"WARNING: {len(short)} searches ended before 100 proposals: {', '.join(short.search)}")
    if (c.n_ppdf != 16).any():
        sys.exit(f"ERROR: candidates without 16 PPDF files: {', '.join(c.loc[c.n_ppdf != 16, 'name'])}")


def scores(run, sub):
    fs = glob.glob(os.path.join(run, sub, "*.csv"))
    return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True) if fs else pd.DataFrame(columns=["name", "seed", CNR])


def decide(a):
    out = os.path.join(a.run, "headline.txt")
    if os.path.exists(out):
        sys.exit(f"ERROR: {out} exists; the headline is chosen once")
    c = pd.read_csv(os.path.join(a.run, "candidates.csv"))
    s = scores(a.run, "sel")
    s = s[s.seed.isin(SEL)].drop_duplicates(["name", "seed"])
    n = s.groupby("name").seed.nunique().reindex(c.name).fillna(0)
    if (n < len(SEL)).any():
        sys.exit("ERROR: incomplete selection runs: " + ", ".join(f"{k} ({int(v)})" for k, v in n[n < len(SEL)].items()))
    t = s.groupby("name")[CNR].agg(["mean", "std", "count"]).join(c.set_index("name")[["search", "inloop"]])
    t = t.sort_values("mean", ascending=False)
    t.to_csv(os.path.join(a.run, "selection_summary.csv"))
    top, second = t.index[0], t.iloc[1]
    when = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    with open(out, "w") as h:
        h.write(f"{top}\n# stage 4 rule: highest mean CNR at 150 ML-EM iterations over seeds 0-39 among "
                f"{len(t)} search-best designs: {t['mean'].iloc[0]:.6f} (SD {t['std'].iloc[0]:.6f}); runner-up "
                f"{t.index[1]} {second['mean']:.6f}; written {when}, before any held-out run\n")
    os.chmod(out, 0o444)
    print(open(out).read())
    print(t.to_string())


def welch(x, y):
    r = stats.ttest_ind(x, y, equal_var=False)
    lo, hi = r.confidence_interval(0.95)
    return np.mean(x) - np.mean(y), lo, hi


def report(a):
    head = open(os.path.join(a.run, "headline.txt")).readline().strip()
    c = pd.read_csv(os.path.join(a.run, "candidates.csv")).set_index("name")
    sel = pd.read_csv(os.path.join(a.run, "selection_summary.csv"), index_col=0)
    held = scores(a.run, "held")
    h = held[(held.name == head) & held.seed.isin(HELD)].drop_duplicates("seed").set_index("seed")[CNR]
    assert len(h) == len(HELD), f"headline held-out runs: {len(h)} of {len(HELD)}"
    eai = pd.read_csv(os.path.join(a.results, "stage2b_heldout.csv")).set_index("seed").cnr_9d
    ref = pd.read_csv(os.path.join(a.results, "heldout_designs.csv")).set_index("design")
    L = []
    p = L.append
    p(f"Stage 4 (10-parameter search, widened box, CCR), report written "
      f"{datetime.datetime.now().strftime('%Y-%m-%d %H:%M')}")
    p(f"\nSelection, seeds 0-39, 150 ML-EM iterations ({len(sel)} candidates, one per search):")
    for n, r in sel.iterrows():
        p(f"  {r['mean']:.4f} (SD {r['std']:.4f})  in-loop {r['inloop']:.4f}  {n}")
    p(f"  in-loop minus selection mean: median {np.median(sel['inloop'] - sel['mean']):+.3f}")
    p(f"\nHeadline (named before held-out): {head}")
    p("  design: " + ", ".join(f"{k} {c.loc[head, k]:g}" for k in DESIGN))
    p(f"  held-out seeds 40-79: {h.mean():.4f} (SD {h.std():.4f}); its selection mean {sel.loc[head, 'mean']:.4f}")
    d, lo, hi = welch(h.values, eai.loc[list(HELD)].values)
    verdict = "BETTER than S" if lo > 0 else ("WORSE than S" if hi < 0 else "the same CNR as S (interval includes 0)")
    p(f"\nRule: headline vs S (nine-parameter design, Empire AI held-out {eai.mean():.4f}): "
      f"{d:+.4f} (Welch 95% {lo:+.4f} to {hi:+.4f}) -> {verdict}")
    for k, lab in (("nd2fine_960", "MIC 2026 design"), ("benchmark", "benchmark")):
        m, sd = ref.loc[k, "mean_150"], ref.loc[k, "sd_150"]
        r = stats.ttest_ind_from_stats(h.mean(), h.std(), 40, m, sd, 40, equal_var=False)
        dd = h.mean() - m
        se = np.sqrt(h.var() / 40 + sd ** 2 / 40)
        dof = (h.var() / 40 + sd ** 2 / 40) ** 2 / ((h.var() / 40) ** 2 / 39 + (sd ** 2 / 40) ** 2 / 39)
        q = stats.t.ppf(0.975, dof) * se
        p(f"  vs {lab} ({m:.4f}): {dd:+.4f} ({dd / m:+.1%}; {(dd - q) / m:+.1%} to {(dd + q) / m:+.1%}), p = {r.pvalue:.2g}")
    sfile = os.path.join(a.run, "S", "results.csv")
    s_ccr = held[held.name.str.startswith("S__") & held.seed.isin(HELD)].drop_duplicates("seed").set_index("seed")[CNR]
    if len(s_ccr) == len(HELD):
        # CCR (x86) and Empire AI (ARM) draw different noise for the same seed (per-seed CNR differs by up to
        # 0.17, 14 Dec 2026), so S is compared across clusters as two samples, never seed by seed
        d0, lo0, hi0 = welch(s_ccr.values, eai.loc[list(HELD)].values)
        p(f"\nCheck, S rebuilt on CCR: held-out {s_ccr.mean():.4f} vs Empire AI {eai.mean():.4f}: {d0:+.4f} "
          f"(Welch 95% {lo0:+.4f} to {hi0:+.4f}); the clusters draw different noise per seed, so all "
          f"comparisons are Welch")
        d1, lo1, hi1 = welch(h.values, s_ccr.values)
        p(f"  headline vs S, both on CCR (secondary): {d1:+.4f} (Welch 95% {lo1:+.4f} to {hi1:+.4f})")
    if os.path.exists(sfile):
        r = pd.read_csv(sfile).iloc[-1]
        p(f"  S in-loop on CCR: CNR {r[CNR]:.6f} (stage 2: 5.100880), MPXI {r[MPXI]:.7f} (stage 2: 1.7733598)")
    text = "\n".join(L)
    open(os.path.join(a.run, "report.txt"), "w").write(text + "\n")
    print(text)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("step", choices=["candidates", "decide", "report"])
    ap.add_argument("--run", required=True)
    ap.add_argument("--searches")
    ap.add_argument("--results", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "results"))
    a = ap.parse_args()
    os.makedirs(a.run, exist_ok=True)
    dict(candidates=candidates, decide=decide, report=report)[a.step](a)
