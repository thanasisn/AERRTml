#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
A016_Explore_TOA_emulator.py

Project goal: an ML emulator of the shortwave radiation at the top of the
atmosphere (TOA), trained on the AERONET inversion radiative transfer.
Two ways to set the target:
    A. the actual variable:  the upward (reflected) SW flux at TOA, FUP_TOA
    B. the difference due to the aerosol: the TOA forcing RF_TOA
This script compares the two, and measures how much each extra input variable
(surface albedo, SSA, asymmetry, ...) helps, before A020 / A030 are built.
It only reads the A013 db, nothing is written to the databases.

Physics used (AERONET defines the forcing as the change of the net flux)
    RF_TOA = (FDN - FUP)_aerosol - (FDN - FUP)_no aerosol,  at TOA
    FDN_TOA is the same with and without aerosol (S0 cos(SZA) / d^2, checked
    in A015), so
        RF_TOA = FUP_TOA_noaer - FUP_TOA
        FUP_TOA = FUP_TOA_noaer - RF_TOA                         (1)
    FUP_TOA_noaer (the "implied clean sky" flux) depends on the sun, the
    surface albedo, the elevation and the gases, not on the aerosol.
    So the actual flux is a known split:  clean sky part + aerosol part.

Scientific logic, step by step
  1. Read inversions_lev<L> (every level) with ibis: the TOA and BOA fluxes and
     forcing, and the inputs: coincident AOD 440 / Angstrom / fine AOD (direct
     sun and SDA like), SZA, surface albedo at 4 bands, SSA and asymmetry at
     440 and 870 nm, station elevation.
     Fail-safes: db, MainLevel table, target columns, scikit-learn.
  2. Derived targets:
       FUP_TOA_noaer = FUP_TOA + RF_TOA        (1), checked >= 0
       ALB_TOA       = FUP_TOA / FDN_TOA       TOA albedo (no sun geometry scale)
       RFN_TOA       = RF_TOA  / FDN_TOA       forcing per incoming flux
     and the variance budget of FUP_TOA: how much of its variance is the
     aerosol part (RF_TOA) and how much the clean sky part.
  3. Input sets (each adds to the previous, so the gain of a group is clear):
       S0_geom      cos(SZA)                                   sun only
       S1_DS        + AOD440, AE440-870, fine fraction 440     direct sun / SDA
       S2_DS_surf   + surface albedo 440/675/870/1020, elevation
       S3_full      + SSA 440/870, asymmetry 440/870           inversion only
     and S4_DS_optics = S1 + SSA / asymmetry (no surface), to separate the
     surface and the aerosol optics gains.
     NOTE the inputs are the inversion values. In the final emulator the
     AOD / AE / fine fraction come from the direct sun (A030); the surface
     albedo must come from another source (e.g. a satellite albedo product,
     CHECK) and SSA / asymmetry exist only at inversion times.
  4. For each target and input set: gradient boosting (scikit-learn
     HistGradientBoostingRegressor, fixed settings, no tuning), station-wise
     K fold (whole stations are held out, as Models.Splits.Method "station").
     Out-of-fold R2, RMSE and MAE.
  5. FUP_TOA three ways, same inputs: direct model (A), the sum of two
     models  FUP_TOA_noaer_hat - RF_TOA_hat  (B, eq. 1), and the TOA albedo
     model times the known incoming flux  ALB_TOA_hat x FDN_TOA  (C).
  6. Plots: R2 and RMSE per target and input set, predicted against true
     FUP_TOA (A and B), RF_TOA against surface albedo coloured by SSA (the
     sign change of the TOA forcing over bright surfaces with absorbing
     aerosol), the variance budget of FUP_TOA.

Output (LOGs.Plots folder)
    A016_Explore_TOA_emulator_<DataScheme>_report.txt
    A016_Explore_TOA_emulator_<DataScheme>_lev<L>_scores.csv
    A016_Explore_TOA_emulator_<DataScheme>_lev<L>_*.png

Usage
    python A016_Explore_TOA_emulator.py -p hpc_AER_RF_DS_2025
"""

##  Imports  -------------------------------------------------------------------
import argparse
import re
import sys
from datetime import datetime
from pathlib import Path

import ibis
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

SCRIPT_NAME = Path(__file__).stem
TIC         = datetime.now()


##  Small helpers  -------------------------------------------------------------
def log(msg):
    """Print with time stamp and script name, the runner tees stdout to the logs"""
    print(f"{datetime.now():%F %T} ::{SCRIPT_NAME}:: {msg}", flush = True)


def stop(msg):
    """Fail-safe: print the reason and stop with a non zero exit code"""
    print(f"\n{datetime.now():%F %T} ::{SCRIPT_NAME}:: STOP :: {msg}\n", file = sys.stderr, flush = True)
    sys.exit(1)


##  scikit-learn is needed for the models of step 4
try:
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.model_selection import GroupKFold
except ImportError:
    stop("scikit-learn is not installed in this environment (needed for the models of step 4)")


def oof_predict(df, target, inputs, nfold, seed):
    """
    Out-of-fold predictions of a gradient boosting model, station-wise folds.
    Rows with a missing target are dropped; missing inputs are kept, the model
    handles NaN (L2.0 SSA / asymmetry exist only for AOD440 >= 0.4).
    Fixed settings, no tuning: this measures the information in the inputs,
    not the best possible model.
    Returns a Series of predictions on the index of the rows used.
    """
    d = df[["Site", target] + inputs].dropna(subset = [target])
    pred = pd.Series(np.nan, index = d.index)
    nf   = min(nfold, d.Site.nunique())
    if nf < 2:
        return pred
    for tr, te in GroupKFold(n_splits = nf).split(d, groups = d.Site):
        m = HistGradientBoostingRegressor(max_iter = 300, learning_rate = 0.08,
                                          max_leaf_nodes = 31, min_samples_leaf = 40,
                                          random_state = seed)
        m.fit(d.iloc[tr][inputs], d.iloc[tr][target])
        pred.iloc[te] = m.predict(d.iloc[te][inputs])
    return pred


def scores(y, p):
    """R2, RMSE, MAE of predictions p of y (common non missing rows)"""
    ok = y.notna() & p.notna()
    y, p = y[ok], p[ok]
    if len(y) < 10:
        return dict(n = len(y), R2 = np.nan, RMSE = np.nan, MAE = np.nan)
    sst = ((y - y.mean()) ** 2).sum()
    return dict(n = len(y), R2 = 1 - ((y - p) ** 2).sum() / sst if sst > 0 else np.nan,
                RMSE = float(np.sqrt(((y - p) ** 2).mean())), MAE = float((y - p).abs().mean()))


##  Options of this exploration (not in the profile)  -------------------------
NFOLD = 5                ##  station-wise folds
MAX_ROWS = 200000        ##  fail-safe on memory / time, a random sample above this


##  Read profile  --------------------------------------------------------------
parser = argparse.ArgumentParser(description = "Targets and inputs of a TOA shortwave emulator")
parser.add_argument("-p", "--profile", required = True,
                    help = "profile name, file in process/run_profiles/<profile>.yaml")
args = parser.parse_args()

profile_file = Path(__file__).resolve().parent / "run_profiles" / f"{args.profile}.yaml"
if not profile_file.is_file():
    stop(f"Profile not found: {profile_file}")

with open(profile_file) as f:
    cnf = yaml.safe_load(f)

log(f"Profile:    {profile_file}")
DATA_SCHEME = cnf["Mode"]["DataScheme"]
DB_FILE     = Path(f"{cnf['Data']['AERONET_duckdb']}_{DATA_SCHEME}_INV.duckdb")
PLOTS_DIR   = Path(cnf["LOGs"]["Plots"])
MAIN_LEVEL  = int(cnf["Inversions"]["MainLevel"])
INV_COLS    = dict(cnf["InversionColumns"])
SEED        = int(cnf["Models"]["Splits"]["Seed"])
log(f"DataScheme: {DATA_SCHEME}")
log(f"Input db:   {DB_FILE}")
log(f"Plots:      {PLOTS_DIR}")

if not DB_FILE.is_file():
    stop(f"Inversion db not found, run A013 first: {DB_FILE}")
PLOTS_DIR.mkdir(parents = True, exist_ok = True)

##  Targets read from the table (names of InversionColumns, A013)
NEED_T = ["INV_RF_TOA", "INV_FUP_TOA", "INV_FDN_TOA", "INV_RF_BOA", "INV_FDN_BOA", "INV_FUP_BOA"]
miss = [t for t in NEED_T if t not in INV_COLS]
if miss:
    stop(f"Not in InversionColumns of the profile: {miss}")

##  Input columns, AERONET names (Product ALL). SSA / asymmetry 440 are renamed
##  by A013 when they are in InversionColumns
IN_COLS = {
    "Coincident_AOD440nm":                                   "AOD440",
    "Angstrom_Exponent_440-870nm_from_Coincident_Input_AOD": "AE",
    "Average_Solar_Zenith_Angles_for_Flux_Calculation(Degrees)": "SZA",
    "AOD_Extinction-Fine[440nm]":                            "AODF440",
    "AOD_Extinction-Total[440nm]":                           "AODT440",
    ("INV_SSA_440" if "INV_SSA_440" in INV_COLS else "Single_Scattering_Albedo[440nm]"): "SSA440",
    "Single_Scattering_Albedo[870nm]":                       "SSA870",
    ("INV_ASY_440" if "INV_ASY_440" in INV_COLS else "Asymmetry_Factor-Total[440nm]"): "ASY440",
    "Asymmetry_Factor-Total[870nm]":                         "ASY870",
    ##  "[440m]" (sic) in the AERONET files
    "Surface_Albedo[440m]":  "ALB440",
    "Surface_Albedo[675m]":  "ALB675",
    "Surface_Albedo[870m]":  "ALB870",
    "Surface_Albedo[1020m]": "ALB1020",
}

##  Input sets, each adds a group to the previous one
SETS = {
    "S0_geom":      ["cos_sza"],
    "S1_DS":        ["cos_sza", "AOD440", "AE", "FMF440"],
    "S2_DS_surf":   ["cos_sza", "AOD440", "AE", "FMF440", "ALB440", "ALB675", "ALB870", "ALB1020", "elevation_m"],
    "S3_full":      ["cos_sza", "AOD440", "AE", "FMF440", "ALB440", "ALB675", "ALB870", "ALB1020", "elevation_m",
                     "SSA440", "SSA870", "ASY440", "ASY870"],
    "S4_DS_optics": ["cos_sza", "AOD440", "AE", "FMF440", "SSA440", "SSA870", "ASY440", "ASY870"],
}

##  Targets of the comparison (derived ones made in step 2)
TARGETS = ["INV_FUP_TOA", "INV_RF_TOA", "FUP_TOA_noaer", "ALB_TOA", "RFN_TOA", "INV_RF_BOA"]
UNITS   = {"INV_FUP_TOA": "W/m2", "INV_RF_TOA": "W/m2", "FUP_TOA_noaer": "W/m2",
           "ALB_TOA": "1", "RFN_TOA": "1", "INV_RF_BOA": "W/m2"}

log(f"Input sets: {SETS}")
log(f"Targets:    {TARGETS}")


##  1. Read the tables  --------------------------------------------------------
con = ibis.duckdb.connect(str(DB_FILE), read_only = True)
tables = con.list_tables()
LEVELS = sorted(int(t.split("lev")[1]) for t in tables if re.fullmatch(r"inversions_lev\d+", t))
log(f"Levels in the db: {LEVELS}")
if MAIN_LEVEL not in LEVELS:
    stop(f"Table inversions_lev{MAIN_LEVEL} (MainLevel) not in {DB_FILE}")

report = [f"{SCRIPT_NAME}  {datetime.now():%F %T}",
          f"Profile:    {profile_file}",
          f"DB:         {DB_FILE}",
          f"Levels:     {LEVELS}",
          f"Models:     HistGradientBoostingRegressor (fixed settings), {NFOLD} station-wise folds, seed {SEED}",
          "Input sets:"] + [f"   {k:<13s} {v}" for k, v in SETS.items()] + [""]

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)

for LEV in LEVELS:
    pfx = PLOTS_DIR / f"{SCRIPT_NAME}_{DATA_SCHEME}_lev{LEV}"
    log(f"======== Level {LEV} ========")
    tbl  = con.table(f"inversions_lev{LEV}")
    cols = tbl.columns
    miss_t = [t for t in NEED_T if t not in cols]
    if miss_t:
        stop(f"inversions_lev{LEV} has no columns {miss_t}")
    miss_i = [c for c in IN_COLS if c not in cols]
    if miss_i:
        ##  SSA / asymmetry / albedo need Product ALL: stop, the comparison is about them
        stop(f"inversions_lev{LEV} has no input columns {miss_i}. Needs Inversions.Product ALL")
    ##  ibis: only the columns needed, the table has ~200
    df = tbl.select(["Site", "time"] + NEED_T + list(IN_COLS)).execute().rename(columns = IN_COLS)
    st = con.table(f"stations_inversions_lev{LEV}").select("Site", "elevation_m").execute()
    df = df.merge(st, on = "Site", how = "left")
    log(f"lev{LEV}: {len(df)} retrievals, {df.Site.nunique()} stations")
    if len(df) == 0:
        if LEV == MAIN_LEVEL:
            stop(f"inversions_lev{LEV} is empty (MainLevel)")
        continue
    if len(df) > MAX_ROWS:
        log(f"   random sample of {MAX_ROWS} rows (MAX_ROWS)")
        df = df.sample(MAX_ROWS, random_state = SEED).reset_index(drop = True)

    ##  Inputs
    df["cos_sza"] = np.cos(np.deg2rad(df.SZA))
    ##  fine mode fraction at 440 nm, the SDA fine mode fraction is its direct sun analogue
    df["FMF440"]  = df.AODF440 / df.AODT440
    log("Missing inputs (fraction): " +
        str(df[sorted(set(sum(SETS.values(), [])))].isna().mean().round(3).to_dict()))


    ##  2. Derived targets and variance budget  -----------------------------------
    df["FUP_TOA_noaer"] = df.INV_FUP_TOA + df.INV_RF_TOA          ##  eq. (1)
    df["ALB_TOA"]       = df.INV_FUP_TOA / df.INV_FDN_TOA
    df["RFN_TOA"]       = df.INV_RF_TOA  / df.INV_FDN_TOA

    ##  fail-safe of eq. (1): a clean sky flux can not be negative
    n_neg = int((df.FUP_TOA_noaer < 0).sum())
    log(f"FUP_TOA_noaer < 0: {n_neg}")
    if n_neg > 0.01 * len(df):
        stop(f"FUP_TOA + RF_TOA < 0 for {n_neg} rows: the sign convention of RF_TOA is not "
             f"RF = net_aer - net_clean, eq. (1) does not hold, CHECK before going on")

    ##  How much of the FUP_TOA variance is the aerosol part:
    ##  var(FUP) = var(noaer) + var(RF) - 2 cov(noaer, RF)
    v_up, v_cl, v_rf = df.INV_FUP_TOA.var(), df.FUP_TOA_noaer.var(), df.INV_RF_TOA.var()
    cov = df[["FUP_TOA_noaer", "INV_RF_TOA"]].cov().iloc[0, 1]
    budget = pd.DataFrame([
        dict(part = "var FUP_TOA",           value = v_up, share = 1.0),
        dict(part = "var FUP_TOA_noaer",     value = v_cl, share = v_cl / v_up),
        dict(part = "var RF_TOA",            value = v_rf, share = v_rf / v_up),
        dict(part = "-2 cov(noaer, RF_TOA)", value = -2 * cov, share = -2 * cov / v_up),
    ])
    ##  the same in relative terms per retrieval: aerosol part / actual flux
    rel = (df.INV_RF_TOA.abs() / df.INV_FUP_TOA)
    report += [f"{'=' * 30}  Level {LEV}  {'=' * 30}",
               f"Retrievals {len(df)}  stations {df.Site.nunique()}",
               f"FUP_TOA_noaer < 0: {n_neg}",
               "2. Variance budget of FUP_TOA = FUP_TOA_noaer - RF_TOA",
               budget.round(4).to_string(index = False),
               f"|RF_TOA| / FUP_TOA per retrieval: median {rel.median():.3f}, p90 {rel.quantile(0.9):.3f}, "
               f"p99 {rel.quantile(0.99):.3f}",
               f"Positive RF_TOA (warming, absorbing aerosol over a bright surface): "
               f"{(df.INV_RF_TOA > 0).mean():.3f} of the retrievals", ""]
    log(f"Variance shares of FUP_TOA: clean {v_cl / v_up:.3f}  aerosol {v_rf / v_up:.3f}  "
        f"cov {-2 * cov / v_up:.3f};  median |RF_TOA| / FUP_TOA {rel.median():.3f}")


    ##  4. Models per target and input set  ---------------------------------------
    preds = {}
    rows  = []
    for t in TARGETS:
        for sname, inputs in SETS.items():
            p = oof_predict(df, t, inputs, NFOLD, SEED)
            preds[(t, sname)] = p
            s = scores(df.loc[p.index, t], p)
            rows.append(dict(target = t, units = UNITS[t], inputs = sname, **s))
            log(f"   {t:<15s} {sname:<13s} R2 {s['R2']:7.3f}  RMSE {s['RMSE']:9.3f}  n {s['n']}")
    sc = pd.DataFrame(rows)

    ##  5. FUP_TOA three ways  -----------------------------------------------------
    ##  A: direct model; B: FUP_TOA_noaer_hat - RF_TOA_hat (eq. 1); C: ALB_TOA_hat x FDN_TOA
    rows_ab = []
    for sname in SETS:
        pa = preds[("INV_FUP_TOA", sname)]
        pb = preds[("FUP_TOA_noaer", sname)] - preds[("INV_RF_TOA", sname)]
        y  = df.INV_FUP_TOA
        ##  C: TOA albedo model times the incoming flux (FDN_TOA is known exactly,
        ##     S0 cos(SZA) / d^2, so the model learns only the reflection)
        pc = preds[("ALB_TOA", sname)] * df.loc[preds[("ALB_TOA", sname)].index, "INV_FDN_TOA"]
        for way, p in [("A_direct", pa), ("B_noaer_minus_RF", pb), ("C_ALB_TOA_x_FDN_TOA", pc)]:
            rows_ab.append(dict(inputs = sname, way = way, **scores(y.loc[p.index], p)))
    ab = pd.DataFrame(rows_ab)

    sc.to_csv(f"{pfx}_scores.csv", index = False)
    report += ["4. Out-of-fold scores, station-wise folds",
               sc.round(4).to_string(index = False), "",
               "5. FUP_TOA: direct (A), clean sky minus forcing (B), TOA albedo x FDN_TOA (C)",
               ab.round(4).to_string(index = False), ""]
    print(ab.round(3).to_string(index = False))


    ##  6. Plots  ------------------------------------------------------------------
    ##  a. R2 and RMSE heat maps, target x input set
    r2m = sc.pivot(index = "target", columns = "inputs", values = "R2").loc[TARGETS, list(SETS)]
    rmm = sc.pivot(index = "target", columns = "inputs", values = "RMSE").loc[TARGETS, list(SETS)]
    fig, axs = plt.subplots(1, 2, figsize = (15, 4.8))
    im = axs[0].imshow(r2m.values, cmap = "Blues", vmin = 0, vmax = 1)
    for i in range(r2m.shape[0]):
        for j in range(r2m.shape[1]):
            axs[0].text(j, i, f"{r2m.values[i, j]:.2f}", ha = "center", va = "center", fontsize = 8,
                        color = "w" if r2m.values[i, j] > 0.6 else "k")
            axs[1].text(j, i, f"{rmm.values[i, j]:.3g}", ha = "center", va = "center", fontsize = 8)
    fig.colorbar(im, ax = axs[0], label = "out-of-fold R2")
    axs[1].imshow(np.zeros_like(rmm.values), cmap = "Greys", vmin = 0, vmax = 1)
    for ax, ttl in zip(axs, ["R2", "RMSE (target units, W/m2 or 1)"]):
        ax.set_xticks(range(len(SETS)))
        ax.set_xticklabels(list(SETS), rotation = 30, ha = "right", fontsize = 8)
        ax.set_yticks(range(len(TARGETS)))
        ax.set_yticklabels([f"{t} [{UNITS[t]}]" for t in TARGETS], fontsize = 8)
        ax.set_title(ttl)
    fig.suptitle(f"lev{LEV} gradient boosting, station-wise {NFOLD} fold: target choice x inputs")
    fig.tight_layout()
    fig.savefig(f"{pfx}_scores.png", dpi = 140)
    plt.close(fig)

    ##  b. FUP_TOA predicted against true, A and B, with the DS+surface inputs
    show = "S2_DS_surf"
    fig, axs = plt.subplots(1, 2, figsize = (11, 5))
    for ax, (way, p) in zip(axs, [("A direct", preds[("INV_FUP_TOA", show)]),
                                  ("B noaer - RF", preds[("FUP_TOA_noaer", show)] - preds[("INV_RF_TOA", show)])]):
        y = df.loc[p.index, "INV_FUP_TOA"]
        ax.scatter(y, p, s = 1, alpha = 0.3, rasterized = True)
        lo, hi = np.nanmin(y), np.nanmax(y)
        ax.plot([lo, hi], [lo, hi], "k--", lw = 1)
        s = scores(y, p)
        ax.set(xlabel = "FUP_TOA [W/m2]", ylabel = "predicted [W/m2]",
               title = f"{way}  ({show})  R2 {s['R2']:.3f}  RMSE {s['RMSE']:.1f}")
        ax.grid(alpha = 0.3)
    fig.tight_layout()
    fig.savefig(f"{pfx}_FUP_TOA_A_vs_B.png", dpi = 130)
    plt.close(fig)

    ##  c. RF_TOA against surface albedo, colour SSA: the TOA forcing turns
    ##     positive over bright surfaces when the aerosol absorbs (low SSA)
    sm = df.sample(min(len(df), 30000), random_state = SEED)
    fig, axs = plt.subplots(1, 3, figsize = (17, 4.8))
    a = axs[0].scatter(sm.ALB675, sm.INV_RF_TOA / sm.AOD440, c = sm.SSA440, s = 2, cmap = "viridis",
                       vmin = sm.SSA440.quantile(0.02), vmax = 1, rasterized = True)
    fig.colorbar(a, ax = axs[0], label = "SSA 440")
    axs[0].axhline(0, c = "k", lw = 0.8)
    axs[0].set(xlabel = "surface albedo 675", ylabel = "RF_TOA / AOD440 [W/m2]",
               title = "TOA forcing per AOD: surface and absorption", ylim = (-250, 150))
    axs[1].scatter(sm.FUP_TOA_noaer, sm.INV_FUP_TOA, s = 1, alpha = 0.3, c = sm.AOD440, cmap = "viridis",
                   vmax = 0.6, rasterized = True)
    lo, hi = sm.FUP_TOA_noaer.min(), sm.INV_FUP_TOA.max()
    axs[1].plot([lo, hi], [lo, hi], "k--", lw = 1)
    axs[1].set(xlabel = "FUP_TOA_noaer = FUP_TOA + RF_TOA [W/m2]", ylabel = "FUP_TOA [W/m2]",
               title = "actual against implied clean sky (colour AOD440)")
    axs[2].bar(budget.part[1:], budget.share[1:], color = ["tab:gray", "tab:blue", "tab:orange"])
    axs[2].set(ylabel = "share of var(FUP_TOA)", title = "variance budget of FUP_TOA")
    axs[2].tick_params(axis = "x", labelsize = 8)
    for ax in axs:
        ax.grid(alpha = 0.3)
    fig.tight_layout()
    fig.savefig(f"{pfx}_TOA_physics.png", dpi = 130)
    plt.close(fig)
    log(f"Plots saved: {pfx}_*.png")

con.disconnect()

report_file = PLOTS_DIR / f"{SCRIPT_NAME}_{DATA_SCHEME}_report.txt"
with open(report_file, "w") as f:
    f.write("\n".join(str(r) for r in report) + "\n")
log(f"Report: {report_file}")
log(f"Done in {datetime.now() - TIC}")
