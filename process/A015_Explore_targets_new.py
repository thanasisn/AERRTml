#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
A015_Explore_targets.py

Explore the ML targets (Targets.TargetVars) of the AERONET inversion tables
written by A013, to understand each target and to judge if it is feasible to
predict it from the direct sun features (AOD, Angstrom, SZA, ...).
Nothing is written to the databases, this script only reads, reports and plots.

Scientific logic, step by step
  1. Read the inversion tables of every level (inversions_lev15, inversions_lev20)
     of the A013 db with ibis: the targets plus a few helper columns of the
     inversion file (coincident AOD 440, Angstrom 440-870, SZA of the flux
     calculation, SSA 440, surface albedo, sky residual). The station table
     gives the longitude, for the local solar time.
     Fail-safes: the db, the MainLevel table and every target column must exist.
     Targets of DerivedTargets (e.g. TOA albedo = FUP_TOA / FDN_TOA) are not in
     the table, they are computed here from their formula (pandas eval of
     target names), in the order of the profile.
  Steps 2-9 are done for each level apart (the levels are never merged, a
  Level 2.0 retrieval is also in Level 1.5).
  2. Summary of each target: valid / missing / zero counts, number of distinct
     values, quantiles, values outside Targets.TargetVars.physical_limits,
     stations with data, and the share of the variance that is between stations
     (eta^2 = variance of the station means / total variance; high = the target
     is mostly a station property, a station-wise split will be hard).
  3. Coverage: valid values per station and target (heat map), retrievals per
     station.
  4. Time behaviour: monthly and local solar hour medians with the IQR.
  5. Dependence on the main drivers: each target against coincident AOD 440
     and SZA (binned medians), Spearman correlation with AOD 440, cos(SZA),
     Angstrom exponent, SSA 440 and surface albedo 440.
  6. Simple baselines, a first answer to "can it be predicted": a look-up table
     of the mean target in bins of the drivers, fitted on some stations and
     tested on the others (station-wise K fold, the same idea as
     Models.Splits.Method "station"). Out-of-fold R2 for
        B1  cos(SZA) only                 (geometry only)
        B2  AOD 440 x cos(SZA)
        B3  AOD 440 x cos(SZA) x Angstrom (the core of the direct sun features)
     NOTE the drivers here are the inversion's coincident values, a proxy for
     the direct sun features that A030 will match. B3 is a LOWER bound of what
     a real model can do, not an estimate of its score.
  7. Redundancy: Spearman correlation between all targets, pairs above
     REDUNDANT_RHO are listed (no need to train both).
  8. Noise of the forcing efficiency at low AOD: RFE = RF / AOD 550, so at
     small AOD the ratio of two small numbers is noisy. Spread (IQR / |median|)
     per AOD 440 bin, for RF and RFE.
  9. Physical consistency checks, they answer open questions on the targets:
       a. RF_TOA - RF_BOA >= 0 (shortwave absorption heats the atmosphere)
       b. RF / (RFE x AOD550) ~ 1, with AOD550 from AOD440 and the Angstrom
          exponent: tells which AOD the efficiency is normalised with
       c. FDN_TOA / (S0 cos(SZA) / d^2) ~ 1 (incoming sun at the top)
       d. FUP_BOA / FDN_BOA (broadband surface albedo) and DIF_BOA / FDN_BOA
          (broadband diffuse fraction) inside [0, 1]
       e. Spectral fluxes BOA or TOA: SFDN / (E0 cos(SZA) / d^2) is the
          transmittance when SFDN is at the surface (< 1 and falling with AOD),
          ~1 when it is at the top. SFUP / SFDN against Surface_Albedo of the
          file: equal when both are at the surface.
       f. Spectral diffuse: compared with the broadband diffuse fraction
          DIF_BOA / FDN_BOA and with AOD (a fraction rises with AOD)
 10. Level 1.5 against Level 2.0: the same retrieval (Site, time, scan) in
     both levels must give the same target values; fraction of the L1.5
     retrievals that are in L2.0, per AOD 440 bin (is L2.0 a biased subset?).
 11. Feasibility table: one row per target with the numbers above and simple,
     printed rules (thresholds below), giving flags and a verdict. The rules
     are a guide for the choice of targets, not a decision.

Output (LOGs.Plots folder)
    A015_Explore_targets_<DataScheme>_report.txt             full report
    A015_Explore_targets_<DataScheme>_lev<L>_summary.csv     step 2
    A015_Explore_targets_<DataScheme>_lev<L>_feasibility.csv step 11
    A015_Explore_targets_<DataScheme>_lev<L>_*.png           plots of steps 2-9
    A015_Explore_targets_<DataScheme>_levels_*.png           step 10

Usage
    python A015_Explore_targets.py -p hpc_AER_RF_DS_2025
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


def binned_median(x, y, edges):
    """Median, 25 and 75 % quantiles and counts of y in bins of x (edges)"""
    b = pd.cut(x, edges)
    g = pd.DataFrame({"b": b, "y": y}).dropna().groupby("b", observed = False).y
    out = pd.DataFrame({"x":   [iv.mid for iv in g.median().index],
                        "med": g.median().values,
                        "q25": g.quantile(0.25).values,
                        "q75": g.quantile(0.75).values,
                        "n":   g.size().values})
    return out


def lookup_r2(df, target, drivers, nbins, nfold, seed):
    """
    Out-of-fold R2 of a look-up table baseline, station-wise K fold.
      - the stations are shuffled (seed) and split in nfold groups
      - for each fold: bin edges = quantiles of every driver on the TRAIN
        stations, the prediction of a bin = mean target of the train rows in it,
        a bin without train rows gets the train mean
      - R2 = 1 - SSE / SST over all out-of-fold predictions
    Returns (R2, number of rows used)
    """
    d = df[["Site", target] + drivers].dropna()
    sites = np.array(sorted(d.Site.unique()))
    if len(d) < 50 or len(sites) < 2:
        return np.nan, len(d)
    rng = np.random.default_rng(seed)
    rng.shuffle(sites)
    folds = np.array_split(sites, min(nfold, len(sites)))
    pred  = pd.Series(np.nan, index = d.index)
    for test_sites in folds:
        is_test = d.Site.isin(test_sites)
        train, test = d[~is_test], d[is_test]
        if len(train) == 0 or len(test) == 0:
            continue
        key_tr = pd.Series("", index = train.index)
        key_te = pd.Series("", index = test.index)
        for c in drivers:
            edges = np.unique(train[c].quantile(np.linspace(0, 1, nbins + 1)).values)
            edges[0], edges[-1] = -np.inf, np.inf
            key_tr = key_tr + "_" + pd.Series(np.digitize(train[c], edges), index = train.index).astype(str)
            key_te = key_te + "_" + pd.Series(np.digitize(test[c],  edges), index = test.index).astype(str)
        means = train.groupby(key_tr)[target].mean()
        pred[test.index] = key_te.map(means).fillna(train[target].mean()).values
    ok  = pred.notna()
    y   = d.loc[ok, target]
    sse = ((y - pred[ok]) ** 2).sum()
    sst = ((y - y.mean()) ** 2).sum()
    return (1 - sse / sst) if sst > 0 else np.nan, int(ok.sum())


def panel_grid(n, ncol = 4, w = 4.0, h = 3.2):
    """Figure with n panels in a grid, the empty panels are hidden"""
    ncol = min(ncol, n)
    nrow = int(np.ceil(n / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize = (w * ncol, h * nrow), squeeze = False)
    axs = axs.ravel()
    for ax in axs[n:]:
        ax.set_visible(False)
    return fig, axs


##  Thresholds of the feasibility rules (step 11)  -----------------------------
##  Kept here, not in the profile, they are only for this exploration
MIN_VALID_ROWS  = 1000   ##  fewer valid values than this -> "too_few"
MAX_NULL_FRAC   = 0.50   ##  more missing than this -> "mostly_missing"
GEOMETRY_R2     = 0.95   ##  B1 (cos SZA only) R2 above this -> "geometry_only", nothing aerosol to learn
LOW_SKILL_R2    = 0.30   ##  B3 R2 below this -> "low_baseline_skill", needs more than AOD / SZA / AE
REDUNDANT_RHO   = 0.98   ##  |Spearman| with an earlier target above this -> "redundant"
STATION_ETA2    = 0.50   ##  between station variance share above this -> "station_dominated"
NOISY_REL_IQR   = 0.50   ##  RFE only: largest IQR / |median| of the AOD440 bins < 0.2 above this -> "noisy_low_AOD"

##  Look-up baseline options (step 6)
BASE_NBINS = 10          ##  quantile bins per driver (10 x 10 x 10 cells for B3)
BASE_NFOLD = 5           ##  station-wise folds

##  AOD 440 bins for the binned plots and the low AOD noise (step 8)
AOD_EDGES = np.array([0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.6, 0.8, 1.0, 1.5, 3.0])
SZA_EDGES = np.arange(0, 85, 5)

##  Sun constants for the checks of step 9 (approximate, enough for a ~5 % test)
S0 = 1361.0              ##  W m-2, total solar irradiance
##  Extraterrestrial spectral irradiance at the AERONET bands, W m-2 um-1
##  (approximate, from the Thuillier 2003 spectrum smoothed to ~10 nm, +- 5 %)
E0 = {"440": 1810.0, "675": 1510.0, "870": 960.0, "1020": 710.0}


##  Read profile  --------------------------------------------------------------
parser = argparse.ArgumentParser(description = "Explore the ML targets of the inversion tables")
parser.add_argument("-p", "--profile", required = True,
                    help = "profile name, file in process/run_profiles/<profile>.yaml")
args = parser.parse_args()

profile_file = Path(__file__).resolve().parent / "run_profiles" / f"{args.profile}.yaml"
if not profile_file.is_file():
    stop(f"Profile not found: {profile_file}")

with open(profile_file) as f:
    cnf = yaml.safe_load(f)

log(f"Profile:    {profile_file}")
log(f"DataScheme: {cnf['Mode']['DataScheme']}")

##  Options used here
DATA_SCHEME = cnf["Mode"]["DataScheme"]
DB_FILE     = Path(f"{cnf['Data']['AERONET_duckdb']}_{DATA_SCHEME}_INV.duckdb")
PLOTS_DIR   = Path(cnf["LOGs"]["Plots"])
MAIN_LEVEL  = int(cnf["Inversions"]["MainLevel"])
INV_COLS    = dict(cnf["InversionColumns"])               ##  target name -> AERONET column
TARGETS     = cnf.get("Targets", {}).get("TargetVars", {}) or {}
SEED        = int(cnf["Models"]["Splits"]["Seed"])
TNAMES      = list(TARGETS)                               ##  targets in the profile order
DERIVED     = dict(cnf.get("DerivedTargets") or {})       ##  target name -> formula

log(f"Input db:   {DB_FILE}")
log(f"Plots:      {PLOTS_DIR}")
log(f"Targets:    {len(TNAMES)}  {TNAMES}")
log(f"Derived:    {DERIVED}")

if not DB_FILE.is_file():
    stop(f"Inversion db not found, run A013 first: {DB_FILE}")
if len(TNAMES) == 0:
    stop("Targets.TargetVars is empty, nothing to explore")
##  every target is read from the inversion table with the name of InversionColumns,
##  or computed from a DerivedTargets formula
not_inv = [t for t in TNAMES if t not in INV_COLS and t not in DERIVED]
if not_inv:
    stop(f"Targets without an InversionColumns or DerivedTargets entry: {not_inv}")
##  Columns read from the table: the stored targets and the inputs of the formulas
##  (a formula may use only stored targets or derived targets defined before it)
known = set(INV_COLS)
for dname, formula in DERIVED.items():
    used = set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", formula))
    bad  = used - known
    if bad:
        stop(f"DerivedTargets {dname} = '{formula}' uses names that are not stored targets "
             f"or earlier derived targets: {sorted(bad)}")
    known.add(dname)
READ_T = [t for t in TNAMES if t not in DERIVED]
READ_T += sorted({c for f in DERIVED.values() for c in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", f)
                  if c in INV_COLS and c not in READ_T})
PLOTS_DIR.mkdir(parents = True, exist_ok = True)

##  Helper columns of the inversion file (AERONET names, Product ALL)
##  Missing ones give a warning, the steps that use them are skipped
C_AOD440 = "Coincident_AOD440nm"
C_AE     = "Angstrom_Exponent_440-870nm_from_Coincident_Input_AOD"
C_SZA    = "Average_Solar_Zenith_Angles_for_Flux_Calculation(Degrees)"
##  SSA 440 is renamed by A013 to INV_SSA_440 when it is in InversionColumns
C_SSA    = "INV_SSA_440" if "INV_SSA_440" in INV_COLS else "Single_Scattering_Albedo[440nm]"
C_SKY    = "Sky_Residual(%)"
C_L2R    = "If_Retrieval_is_L2(without_L2_0.4_AOD_440_threshold)"
##  the surface albedo columns are named "[440m]" (sic) in the AERONET files
C_ALB    = {wl: f"Surface_Albedo[{wl}m]" for wl in ["440", "675", "870", "1020"]}
HELPERS  = [C_AOD440, C_AE, C_SZA, C_SSA, C_SKY, C_L2R] + list(C_ALB.values())

##  Short names of the helper columns in this script
SHORT = {C_AOD440: "AOD440", C_AE: "AE", C_SZA: "SZA", C_SSA: "SSA440", C_SKY: "sky_res",
         C_L2R: "L2_criteria", **{v: f"ALB{k}" for k, v in C_ALB.items()}}


##  1. Read the tables  --------------------------------------------------------
con = ibis.duckdb.connect(str(DB_FILE), read_only = True)
tables = con.list_tables()
inv_tables = sorted(t for t in tables if re.fullmatch(r"inversions_lev\d+", t))
LEVELS = [int(t.split("lev")[1]) for t in inv_tables]
log(f"Inversion tables: {inv_tables}")

if MAIN_LEVEL not in LEVELS:
    stop(f"Table inversions_lev{MAIN_LEVEL} (MainLevel) not in {DB_FILE}, tables: {tables}")

data = {}        ##  level -> DataFrame
for LEV in LEVELS:
    tbl  = con.table(f"inversions_lev{LEV}")
    cols = tbl.columns
    miss_t = [t for t in READ_T if t not in cols]
    if miss_t:
        stop(f"inversions_lev{LEV} has no column for the targets {miss_t}. "
             f"Rerun A013 with Inversions.Product ALL (spectral fluxes)")
    miss_h = [c for c in HELPERS if c not in cols]
    if miss_h:
        log(f"WARNING lev{LEV}: helper columns not in the table, their checks are skipped: {miss_h}")
    keep = ["Site", "time", "scan", "wl_renamed"] + READ_T + [c for c in HELPERS if c in cols]
    keep = [c for c in keep if c in cols]
    ##  ibis: select the columns, the table has ~200 columns with Product ALL
    df = tbl.select(keep).execute()
    df = df.rename(columns = SHORT)

    ##  Derived targets, in the order of the profile; a zero denominator gives
    ##  inf, it is set to NULL and counted
    for dname, formula in DERIVED.items():
        df[dname] = df.eval(formula).replace([np.inf, -np.inf], np.nan)
        log(f"lev{LEV}: derived {dname} = {formula}   valid {df[dname].notna().sum()} / {len(df)}")

    ##  Station coordinates for the local solar time
    st_name = f"stations_inversions_lev{LEV}"
    if st_name not in tables:
        stop(f"Table {st_name} not in the db (written by A013)")
    st = con.table(st_name).select("Site", "latitude", "longitude", "elevation_m").execute()
    df = df.merge(st, on = "Site", how = "left")
    if df.longitude.isna().any():
        stop(f"lev{LEV}: stations without coordinates: {sorted(df.Site[df.longitude.isna()].unique())}")

    ##  Derived drivers, used in the dependence, baseline and check steps
    df["cos_sza"] = np.cos(np.deg2rad(df.SZA)) if "SZA" in df else np.nan
    df["month"]   = df.time.dt.month
    df["doy"]     = df.time.dt.day_of_year
    ##  local solar (mean) time, hours: UTC + longitude / 15
    df["solar_hour"] = (df.time.dt.hour + df.time.dt.minute / 60 + df.longitude / 15) % 24
    ##  Earth-Sun distance factor 1 / d^2 (simple cosine form, ~0.1 % accuracy)
    df["inv_d2"] = 1 + 0.033 * np.cos(2 * np.pi * df.doy / 365)
    ##  AOD 550 from AOD 440 and the Angstrom exponent 440-870
    if {"AOD440", "AE"} <= set(df.columns):
        df["AOD550"] = df.AOD440 * (550 / 440) ** (-df.AE)

    data[LEV] = df
    log(f"lev{LEV}: {len(df)} retrievals, {df.Site.nunique()} stations, "
        f"{df.time.min()} .. {df.time.max()}")
    if len(df) == 0:
        if LEV == MAIN_LEVEL:
            stop(f"inversions_lev{LEV} is empty (MainLevel)")
        log(f"WARNING lev{LEV} is empty, skipped")

con.disconnect()
data = {k: v for k, v in data.items() if len(v) > 0}

##  Report goes to a list of text blocks, written at the end
report = [f"{SCRIPT_NAME}  {datetime.now():%F %T}",
          f"Profile:    {profile_file}",
          f"DataScheme: {DATA_SCHEME}",
          f"DB:         {DB_FILE}",
          f"Levels:     {list(data)}  (MainLevel {MAIN_LEVEL})",
          f"Targets:    {len(TNAMES)}",
          "",
          "Thresholds of the feasibility rules:",
          f"   MIN_VALID_ROWS {MIN_VALID_ROWS}  MAX_NULL_FRAC {MAX_NULL_FRAC}  GEOMETRY_R2 {GEOMETRY_R2}",
          f"   LOW_SKILL_R2 {LOW_SKILL_R2}  REDUNDANT_RHO {REDUNDANT_RHO}  STATION_ETA2 {STATION_ETA2}",
          f"   NOISY_REL_IQR {NOISY_REL_IQR}",
          f"Baselines: look-up table, {BASE_NBINS} quantile bins per driver, "
          f"{BASE_NFOLD} station-wise folds, seed {SEED}",
          "   B1 cos(SZA)   B2 AOD440 x cos(SZA)   B3 AOD440 x cos(SZA) x AE440-870",
          "   (drivers = coincident values of the inversion file, a proxy of the direct sun features)",
          ""]

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)

level_colors = {15: "tab:blue", 20: "tab:red"}



##  Steps 2 to 9, for each level apart  =======================================
for LEV, df in data.items():
    pfx = PLOTS_DIR / f"{SCRIPT_NAME}_{DATA_SCHEME}_lev{LEV}"
    log(f"======== Level {LEV}  {'(MainLevel)' if LEV == MAIN_LEVEL else ''}  ========")
    report += [f"{'=' * 30}  Level {LEV}  {'=' * 30}",
               f"Retrievals {len(df)}  stations {df.Site.nunique()}  "
               f"scans {df.scan.value_counts().to_dict()}",
               f"SeaPRISM stations (443/667/865 renamed): {sorted(df.Site[df.wl_renamed].unique())}",
               ""]

    ##  2. Summary of each target  -----------------------------------------------
    rows = []
    for t in TNAMES:
        v   = df[t]
        vv  = v.dropna()
        lim = (TARGETS.get(t) or {}).get("physical_limits") or {}
        lo, hi = lim.get("lower"), lim.get("upper")
        ##  between station variance share (eta^2): sum n_s (mean_s - mean)^2 / sum (y - mean)^2
        g   = df[["Site", t]].dropna().groupby("Site")[t]
        sst = ((vv - vv.mean()) ** 2).sum()
        ssb = (g.size() * (g.mean() - vv.mean()) ** 2).sum()
        rows.append(dict(
            target   = t,
            units    = (TARGETS.get(t) or {}).get("units", ""),
            n_valid  = len(vv),
            frac_null = round(v.isna().mean(), 4),
            frac_zero = round((vv == 0).mean(), 4),
            n_unique = vv.nunique(),
            min = vv.min(), p01 = vv.quantile(0.01), p25 = vv.quantile(0.25),
            median = vv.median(), p75 = vv.quantile(0.75), p99 = vv.quantile(0.99), max = vv.max(),
            mean = vv.mean(), std = vv.std(),
            skew = vv.skew(),
            n_below = int((vv < lo).sum()) if lo is not None else np.nan,
            n_above = int((vv > hi).sum()) if hi is not None else np.nan,
            n_stations = int(g.ngroups),
            eta2_station = round(ssb / sst, 3) if sst > 0 else np.nan,
        ))
    summary = pd.DataFrame(rows)
    summary.to_csv(f"{pfx}_summary.csv", index = False)
    report += ["2. Summary of the targets (eta2_station = between station variance share)",
               summary.round(3).to_string(index = False), ""]
    log("Summary:")
    print(summary[["target", "n_valid", "frac_null", "frac_zero", "median", "std",
                   "n_below", "n_above", "eta2_station"]].round(3).to_string(index = False))

    ##  fail-safe: a target that is empty in the MainLevel is a problem of A013
    empty = summary.target[summary.n_valid == 0].tolist()
    if empty and LEV == MAIN_LEVEL:
        stop(f"Targets with no valid value in lev{LEV} (MainLevel): {empty}")

    ##  Plot: distributions, with physical limits, zero marked, log counts
    fig, axs = panel_grid(len(TNAMES))
    for ax, t in zip(axs, TNAMES):
        vv = df[t].dropna()
        if len(vv) == 0:
            ax.set_title(f"{t}: no data", fontsize = 8)
            continue
        bins = np.linspace(vv.quantile(0.001), vv.quantile(0.999), 70)
        if bins[0] == bins[-1]:
            bins = 10
        ax.hist(vv, bins = bins, color = "tab:blue", alpha = 0.8)
        ax.set_yscale("log")
        lim = (TARGETS.get(t) or {}).get("physical_limits") or {}
        for k in ["lower", "upper"]:
            if lim.get(k) is not None and vv.min() <= lim[k] * 1.5 + 1 and lim[k] <= vv.max() * 1.5 + 1:
                ax.axvline(lim[k], c = "r", ls = "--", lw = 1)
        ax.axvline(vv.median(), c = "k", lw = 1)
        ax.set_title(f"{t}  n={len(vv)}  null={df[t].isna().mean():.1%}", fontsize = 8)
        ax.tick_params(labelsize = 7)
    fig.suptitle(f"lev{LEV} target distributions (0.1-99.9 %, black median, red physical limits)")
    fig.tight_layout()
    fig.savefig(f"{pfx}_distributions.png", dpi = 130)
    plt.close(fig)


    ##  3. Coverage per station  -------------------------------------------------
    ##  Valid values per station and target, as a fraction of the retrievals of
    ##  the station (1 = the target exists for every retrieval)
    cov_n   = df.groupby("Site")[TNAMES].count()
    n_ret   = df.groupby("Site").size()
    cov_f   = cov_n.div(n_ret, axis = 0)
    order   = df.groupby("Site").latitude.first().sort_values().index
    cov_f   = cov_f.loc[order]
    report += ["3. Coverage: stations with a valid fraction < 0.9 for some target",
               cov_f[(cov_f < 0.9).any(axis = 1)].round(2).to_string() if (cov_f < 0.9).any().any()
               else "   none, every target exists for >= 90 % of the retrievals of every station", ""]

    fig, axs = plt.subplots(1, 2, figsize = (16, max(4, 0.12 * len(order) + 2)),
                            gridspec_kw = dict(width_ratios = [3, 1]))
    im = axs[0].imshow(cov_f.values, aspect = "auto", cmap = "Blues", vmin = 0, vmax = 1,
                       interpolation = "nearest")
    axs[0].set_xticks(range(len(TNAMES)))
    axs[0].set_xticklabels(TNAMES, rotation = 90, fontsize = 7)
    axs[0].set_yticks(range(len(order)))
    axs[0].set_yticklabels(order, fontsize = max(3, min(7, 400 / len(order))))
    fig.colorbar(im, ax = axs[0], label = "valid fraction of the station retrievals")
    axs[0].set_title("Valid values per station and target (stations by latitude)")
    nn = n_ret.loc[order]
    axs[1].barh(range(len(order)), nn.values, color = "tab:blue")
    axs[1].set_ylim(-0.5, len(order) - 0.5)
    axs[1].invert_yaxis()
    axs[1].set_yticks([])
    axs[1].set_xlabel("retrievals")
    fig.tight_layout()
    fig.savefig(f"{pfx}_coverage.png", dpi = 130)
    plt.close(fig)


    ##  4. Time behaviour  -------------------------------------------------------
    ##  Monthly and local solar hour medians with the IQR. The diurnal shape is
    ##  mostly the sun geometry (SZA), the monthly shape mixes the sun with the
    ##  aerosol season (dust in summer, ...)
    for key, xlab, xs, tag in [("month", "month", np.arange(1, 13), "seasonal"),
                               ("solar_hour", "local solar hour", None, "diurnal")]:
        fig, axs = panel_grid(len(TNAMES))
        for ax, t in zip(axs, TNAMES):
            if key == "solar_hour":
                b = binned_median(df.solar_hour, df[t], np.arange(4, 21, 1))
            else:
                g = df.groupby("month")[t]
                b = pd.DataFrame({"x": g.median().index, "med": g.median().values,
                                  "q25": g.quantile(0.25).values, "q75": g.quantile(0.75).values,
                                  "n": g.count().values})
            b = b[b.n > 0]
            ax.fill_between(b.x, b.q25, b.q75, color = "tab:blue", alpha = 0.25, lw = 0)
            ax.plot(b.x, b.med, "-o", color = "tab:blue", ms = 3, lw = 1.5)
            ax.set_title(t, fontsize = 8)
            ax.tick_params(labelsize = 7)
            ax.grid(alpha = 0.3)
            if xs is not None:
                ax.set_xticks(xs)
        fig.supxlabel(xlab)
        fig.suptitle(f"lev{LEV} {tag}: median and 25-75 % range")
        fig.tight_layout()
        fig.savefig(f"{pfx}_{tag}.png", dpi = 130)
        plt.close(fig)


    ##  5. Dependence on AOD and SZA  --------------------------------------------
    drivers = [c for c in ["AOD440", "cos_sza", "AE", "SSA440", "ALB440"] if c in df and df[c].notna().any()]
    rho = df[TNAMES + drivers].corr(method = "spearman").loc[TNAMES, drivers]
    report += ["5. Spearman correlation of the targets with the drivers "
               "(SSA440 exists only for part of the rows at L1.5 / AOD440 >= 0.4 at L2.0)",
               rho.round(2).to_string(), ""]

    for xc, edges, xlab, tag in [("AOD440", AOD_EDGES, "coincident AOD 440 nm", "vs_AOD"),
                                 ("SZA", SZA_EDGES, "SZA [°]", "vs_SZA")]:
        if xc not in df:
            continue
        fig, axs = panel_grid(len(TNAMES))
        for ax, t in zip(axs, TNAMES):
            ##  sub sample of the points, the medians use all rows
            sm = df[[xc, t, "SZA" if xc == "AOD440" else "AOD440"]].dropna()
            sm = sm.sample(min(len(sm), 20000), random_state = SEED)
            ccol = "SZA" if xc == "AOD440" else "AOD440"
            sc = ax.scatter(sm[xc], sm[t], c = sm[ccol], s = 1, cmap = "viridis", alpha = 0.5,
                            vmax = sm[ccol].quantile(0.98) if len(sm) else None, rasterized = True)
            b = binned_median(df[xc], df[t], edges)
            b = b[b.n >= 20]
            ax.plot(b.x, b.med, "k-", lw = 1.5)
            ax.plot(b.x, b.q25, "k--", lw = 0.8)
            ax.plot(b.x, b.q75, "k--", lw = 0.8)
            ax.set_title(f"{t}  rho={rho.loc[t, 'AOD440' if xc == 'AOD440' else 'cos_sza']:+.2f}",
                         fontsize = 8)
            ax.tick_params(labelsize = 7)
            ax.grid(alpha = 0.3)
            if xc == "AOD440":
                ax.set_xscale("log")
                ax.set_xlim(0.01, 3)
        fig.supxlabel(xlab)
        fig.suptitle(f"lev{LEV} targets {tag.replace('_', ' ')} (black: binned median, 25 / 75 %; "
                     f"rho: Spearman with {'AOD440' if xc == 'AOD440' else 'cos SZA'})")
        ##  panels on the left 93 %, the colour bar in its own axes on the right
        fig.tight_layout(rect = (0, 0, 0.93, 0.97))
        cax = fig.add_axes((0.945, 0.3, 0.012, 0.4))
        fig.colorbar(sc, cax = cax, label = "SZA [°]" if xc == "AOD440" else "AOD 440")
        fig.savefig(f"{pfx}_{tag}.png", dpi = 120)
        plt.close(fig)


    ##  6. Look-up baselines, station-wise out-of-fold R2  -----------------------
    base_sets = {"B1_sza": ["cos_sza"], "B2_aod_sza": ["AOD440", "cos_sza"],
                 "B3_aod_sza_ae": ["AOD440", "cos_sza", "AE"]}
    base_rows = []
    for t in TNAMES:
        r = dict(target = t)
        for bname, drv in base_sets.items():
            if all(c in df for c in drv):
                r[bname], r[f"n_{bname}"] = lookup_r2(df, t, drv, BASE_NBINS, BASE_NFOLD, SEED)
            else:
                r[bname], r[f"n_{bname}"] = np.nan, 0
        base_rows.append(r)
    base = pd.DataFrame(base_rows)
    report += ["6. Look-up baselines, out-of-fold R2 (station-wise folds)",
               base.round(3).to_string(index = False), ""]
    log("Baseline R2:")
    print(base[["target"] + list(base_sets)].round(3).to_string(index = False))

    fig, ax = plt.subplots(figsize = (13, 4.5))
    xx = np.arange(len(TNAMES))
    for i, (bname, col) in enumerate(zip(base_sets, ["#9ecae1", "#4292c6", "#08519c"])):
        ax.bar(xx + (i - 1) * 0.27, base[bname].clip(lower = -0.2), width = 0.25, color = col, label = bname)
    ax.axhline(GEOMETRY_R2, c = "gray", ls = ":", lw = 1, label = f"GEOMETRY_R2 {GEOMETRY_R2}")
    ax.axhline(LOW_SKILL_R2, c = "gray", ls = "--", lw = 1, label = f"LOW_SKILL_R2 {LOW_SKILL_R2}")
    ax.set_xticks(xx)
    ax.set_xticklabels(TNAMES, rotation = 60, ha = "right", fontsize = 8)
    ax.set_ylabel("out-of-fold R2 (clipped at -0.2)")
    ax.set_ylim(-0.2, 1.02)
    ax.legend(fontsize = 8, ncol = 5, loc = "lower left")
    ax.grid(alpha = 0.3, axis = "y")
    ax.set_title(f"lev{LEV} look-up table baselines, station-wise {BASE_NFOLD} fold")
    fig.tight_layout()
    fig.savefig(f"{pfx}_baselines.png", dpi = 130)
    plt.close(fig)


    ##  7. Redundancy between targets  -------------------------------------------
    cmat = df[TNAMES].corr(method = "spearman")
    pairs = []
    for i, a in enumerate(TNAMES):
        for b in TNAMES[i + 1:]:
            if abs(cmat.loc[a, b]) >= REDUNDANT_RHO:
                pairs.append(dict(target_1 = a, target_2 = b, rho = round(cmat.loc[a, b], 4)))
    pairs = pd.DataFrame(pairs, columns = ["target_1", "target_2", "rho"])
    report += [f"7. Target pairs with |Spearman| >= {REDUNDANT_RHO}",
               pairs.to_string(index = False) if len(pairs) else "   none", ""]

    fig, ax = plt.subplots(figsize = (10, 8.5))
    im = ax.imshow(cmat.values, cmap = "RdBu_r", vmin = -1, vmax = 1)
    for i in range(len(TNAMES)):
        for j in range(len(TNAMES)):
            if np.isfinite(cmat.values[i, j]):
                ax.text(j, i, f"{cmat.values[i, j]:.2f}", ha = "center", va = "center", fontsize = 5,
                        color = "w" if abs(cmat.values[i, j]) > 0.7 else "k")
    ax.set_xticks(range(len(TNAMES)))
    ax.set_xticklabels(TNAMES, rotation = 90, fontsize = 7)
    ax.set_yticks(range(len(TNAMES)))
    ax.set_yticklabels(TNAMES, fontsize = 7)
    fig.colorbar(im, ax = ax, label = "Spearman rho", shrink = 0.8)
    ax.set_title(f"lev{LEV} correlation between the targets")
    fig.tight_layout()
    fig.savefig(f"{pfx}_target_correlation.png", dpi = 140)
    plt.close(fig)


    ##  8. Noise of the forcing and efficiency at low AOD  -----------------------
    ##  Spread per AOD bin: IQR / |median|, a relative measure that compares RF
    ##  with RFE. The lowest bin value is used for the "noisy_low_AOD" flag
    noise = {}
    rf_targets = [t for t in TNAMES if re.match(r"INV_RFE?_", t)]
    if "AOD440" in df and rf_targets:
        fig, axs = plt.subplots(2, len(rf_targets), figsize = (4.2 * len(rf_targets), 7.5),
                                squeeze = False)
        noise_rows = []
        for j, t in enumerate(rf_targets):
            b = binned_median(df.AOD440, df[t], AOD_EDGES)
            b["rel_iqr"] = (b.q75 - b.q25) / b.med.abs()
            b.insert(0, "target", t)
            noise_rows.append(b)
            ##  largest relative spread in the low AOD bins (< 0.2, ~65 % of the data)
            low = b[(b.n >= 20) & (b.x < 0.2)]
            noise[t] = low.rel_iqr.max() if len(low) else np.nan
            sm = df[["AOD440", t]].dropna().sample(min(len(df), 20000), random_state = SEED, replace = False) \
                if df[["AOD440", t]].dropna().shape[0] > 20000 else df[["AOD440", t]].dropna()
            axs[0, j].scatter(sm.AOD440, sm[t], s = 1, alpha = 0.3, c = "tab:blue", rasterized = True)
            axs[0, j].plot(b.x, b.med, "k-", lw = 1.5)
            axs[0, j].fill_between(b.x, b.q25, b.q75, color = "k", alpha = 0.15, lw = 0)
            axs[0, j].set_xscale("log")
            axs[0, j].set_xlim(0.01, 3)
            axs[0, j].set_title(t, fontsize = 9)
            axs[0, j].grid(alpha = 0.3)
            axs[1, j].plot(b.x, b.rel_iqr, "-o", ms = 3)
            axs[1, j].axhline(NOISY_REL_IQR, c = "r", ls = "--", lw = 1)
            axs[1, j].set_xscale("log")
            axs[1, j].set_xlim(0.01, 3)
            axs[1, j].set_ylabel("IQR / |median|")
            axs[1, j].grid(alpha = 0.3)
            axs[1, j].set_xlabel("coincident AOD 440")
        fig.suptitle(f"lev{LEV} forcing and efficiency against AOD, relative spread per AOD bin")
        fig.tight_layout()
        fig.savefig(f"{pfx}_RFE_noise.png", dpi = 130)
        plt.close(fig)
        noise_tab = pd.concat(noise_rows)
        aod_frac = {f"AOD440 < {a}": round(float((df.AOD440 < a).mean()), 3) for a in [0.05, 0.1, 0.2, 0.4]}
        report += ["8. Forcing / efficiency per AOD 440 bin (rel_iqr = IQR / |median|)",
                   f"   fraction of the retrievals: {aod_frac}",
                   noise_tab.round(3).to_string(index = False), ""]


    ##  9. Physical consistency checks  ------------------------------------------
    chk = []          ##  (name, median, p05, p95, n, comment)

    def add_check(name, x, comment):
        x = pd.Series(x).replace([np.inf, -np.inf], np.nan).dropna()
        chk.append(dict(check = name, n = len(x),
                        median = x.median() if len(x) else np.nan,
                        p05 = x.quantile(0.05) if len(x) else np.nan,
                        p95 = x.quantile(0.95) if len(x) else np.nan,
                        frac_lt0 = (x < 0).mean() if len(x) else np.nan,
                        frac_gt1 = (x > 1).mean() if len(x) else np.nan,
                        comment = comment))
        return x

    have = set(df.columns)
    ##  a. atmospheric absorption
    if {"INV_RF_TOA", "INV_RF_BOA"} <= have:
        add_check("RF_TOA - RF_BOA [W/m2]", df.INV_RF_TOA - df.INV_RF_BOA,
                  "atmospheric forcing, expected >= 0")
    ##  b. which AOD normalises the efficiency
    if {"INV_RF_BOA", "INV_RFE_BOA", "AOD550"} <= have:
        add_check("RF_BOA / (RFE_BOA AOD550)", df.INV_RF_BOA / (df.INV_RFE_BOA * df.AOD550),
                  "~1 if RFE = RF / AOD550")
        add_check("RF_BOA / (RFE_BOA AOD440)", df.INV_RF_BOA / (df.INV_RFE_BOA * df.AOD440),
                  "~1 if RFE = RF / AOD440")
    if {"INV_RF_TOA", "INV_RFE_TOA", "AOD550"} <= have:
        add_check("RF_TOA / (RFE_TOA AOD550)", df.INV_RF_TOA / (df.INV_RFE_TOA * df.AOD550),
                  "~1 if RFE = RF / AOD550")
    ##  c. top of atmosphere incoming sun
    if {"INV_FDN_TOA", "cos_sza"} <= have:
        df["chk_fdn_toa"] = df.INV_FDN_TOA / (S0 * df.cos_sza * df.inv_d2)
        add_check("FDN_TOA / (S0 cosSZA / d2)", df.chk_fdn_toa, "~1 (0.2-4 um holds ~97-99 % of S0)")
    ##  d. broadband albedo and diffuse fraction at the surface
    if {"INV_FUP_BOA", "INV_FDN_BOA"} <= have:
        df["alb_bb"] = df.INV_FUP_BOA / df.INV_FDN_BOA
        add_check("FUP_BOA / FDN_BOA", df.alb_bb, "broadband surface albedo, 0-1")
    if {"INV_DIF_BOA", "INV_FDN_BOA"} <= have:
        df["dif_frac_bb"] = df.INV_DIF_BOA / df.INV_FDN_BOA
        add_check("DIF_BOA / FDN_BOA", df.dif_frac_bb, "broadband diffuse fraction, 0-1")
    have = set(df.columns)     ##  with the ratios made above
    ##  e. spectral fluxes, BOA or TOA
    for wl in E0:
        dn, up, dif = f"INV_SFDN_{wl}", f"INV_SFUP_{wl}", f"INV_SFDIF_{wl}"
        if {dn, "cos_sza"} <= have:
            df[f"T_{wl}"] = df[dn] / (E0[wl] * df.cos_sza * df.inv_d2)
            add_check(f"SFDN_{wl} / (E0 cosSZA / d2)", df[f"T_{wl}"],
                      "transmittance if BOA (<1, falls with AOD), ~1 if TOA")
        if {dn, up} <= have:
            df[f"salb_{wl}"] = df[up] / df[dn]
            add_check(f"SFUP_{wl} / SFDN_{wl}", df[f"salb_{wl}"], "surface albedo if both BOA")
            if f"ALB{wl}" in have:
                add_check(f"SFUP/SFDN_{wl} - Surface_Albedo[{wl}]", df[f"salb_{wl}"] - df[f"ALB{wl}"],
                          "~0 if SFUP / SFDN is the surface albedo of the file")
        if {dif, "dif_frac_bb"} <= have:
            add_check(f"SFDIF_{wl} - DIF_BOA/FDN_BOA", df[dif] - df.dif_frac_bb,
                      "spectral diffuse fraction against the broadband one")
    chk = pd.DataFrame(chk)
    report += ["9. Physical consistency checks (frac_lt0 / frac_gt1: fraction of values < 0 / > 1)",
               chk.round(4).to_string(index = False) if len(chk) else "   no check possible", ""]
    log("Physical checks:")
    if len(chk):
        print(chk.drop(columns = "comment").round(4).to_string(index = False))

    ##  Plot of the checks: spectral transmittance and diffuse against AOD,
    ##  spectral albedo against the file surface albedo, broadband ratios
    fig, axs = plt.subplots(2, 3, figsize = (16, 9))
    sm = df.sample(min(len(df), 20000), random_state = SEED)
    wl_col = {"440": "tab:blue", "675": "tab:green", "870": "tab:orange", "1020": "tab:red"}
    for wl, c in wl_col.items():
        if f"T_{wl}" in sm and "AOD440" in sm:
            axs[0, 0].scatter(sm.AOD440, sm[f"T_{wl}"], s = 1, alpha = 0.3, c = c, label = wl, rasterized = True)
        if f"INV_SFDIF_{wl}" in sm and "AOD440" in sm:
            axs[0, 1].scatter(sm.AOD440, sm[f"INV_SFDIF_{wl}"], s = 1, alpha = 0.3, c = c, label = wl,
                              rasterized = True)
        if f"salb_{wl}" in sm and f"ALB{wl}" in sm:
            axs[0, 2].scatter(sm[f"ALB{wl}"], sm[f"salb_{wl}"], s = 1, alpha = 0.3, c = c, label = wl,
                              rasterized = True)
    axs[0, 0].axhline(1, c = "k", ls = "--", lw = 1)
    axs[0, 0].set(xscale = "log", xlabel = "AOD 440", ylabel = "SFDN / (E0 cosSZA / d2)",
                  title = "spectral down flux: transmittance if BOA")
    axs[0, 1].set(xscale = "log", xlabel = "AOD 440", ylabel = "Spectral_Flux_Diffuse",
                  title = "spectral diffuse: a fraction rises with AOD")
    axs[0, 2].plot([0, 1], [0, 1], "k--", lw = 1)
    axs[0, 2].set(xlabel = "Surface_Albedo of the file", ylabel = "SFUP / SFDN",
                  title = "spectral albedo: 1:1 if SFUP, SFDN at BOA")
    if "chk_fdn_toa" in sm:
        axs[1, 0].hist(sm.chk_fdn_toa.dropna(), bins = 80, color = "tab:gray")
        axs[1, 0].set(xlabel = "FDN_TOA / (S0 cosSZA / d2)", title = "broadband incoming sun at TOA")
    if "dif_frac_bb" in sm and "INV_SFDIF_440" in sm:
        for wl, c in wl_col.items():
            if f"INV_SFDIF_{wl}" in sm:
                axs[1, 1].scatter(sm.dif_frac_bb, sm[f"INV_SFDIF_{wl}"], s = 1, alpha = 0.3, c = c,
                                  rasterized = True)
        axs[1, 1].plot([0, 1], [0, 1], "k--", lw = 1)
        axs[1, 1].set(xlabel = "DIF_BOA / FDN_BOA (broadband)", ylabel = "Spectral_Flux_Diffuse",
                      title = "spectral vs broadband diffuse fraction")
    if {"INV_RF_BOA", "INV_RFE_BOA", "AOD550"} <= set(sm.columns):
        axs[1, 2].scatter(sm.INV_RFE_BOA * sm.AOD550, sm.INV_RF_BOA, s = 1, alpha = 0.3, c = "tab:blue",
                          label = "BOA", rasterized = True)
        if {"INV_RF_TOA", "INV_RFE_TOA"} <= set(sm.columns):
            axs[1, 2].scatter(sm.INV_RFE_TOA * sm.AOD550, sm.INV_RF_TOA, s = 1, alpha = 0.3, c = "tab:red",
                              label = "TOA", rasterized = True)
        lo = np.nanmin(sm.INV_RF_BOA)
        axs[1, 2].plot([lo, 0], [lo, 0], "k--", lw = 1)
        axs[1, 2].set(xlabel = "RFE x AOD550 [W/m2]", ylabel = "RF [W/m2]",
                      title = "is RFE = RF / AOD550 ?")
    for ax in axs.ravel():
        ax.grid(alpha = 0.3)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize = 7, markerscale = 6)
    fig.suptitle(f"lev{LEV} physical consistency checks")
    fig.tight_layout()
    fig.savefig(f"{pfx}_physical_checks.png", dpi = 120)
    plt.close(fig)

    ##  Per station distributions of the forcing targets (stations by latitude)
    if rf_targets:
        fig, axs = plt.subplots(len(rf_targets), 1, figsize = (14, 2.6 * len(rf_targets)),
                                sharex = True, squeeze = False)
        for ax, t in zip(axs[:, 0], rf_targets):
            vals = [df.loc[df.Site == s, t].dropna().values for s in order]
            ax.boxplot(vals, showfliers = False, widths = 0.6)
            ax.set_ylabel(t, fontsize = 8)
            ax.grid(alpha = 0.3)
        axs[-1, 0].set_xticks(np.arange(1, len(order) + 1))
        axs[-1, 0].set_xticklabels(order, rotation = 90, fontsize = max(3, min(7, 400 / len(order))))
        fig.suptitle(f"lev{LEV} forcing per station (south to north)")
        fig.tight_layout()
        fig.savefig(f"{pfx}_per_station_forcing.png", dpi = 130)
        plt.close(fig)


    ##  11. Feasibility table (for this level)  ----------------------------------
    feas = summary[["target", "n_valid", "frac_null", "frac_zero", "n_unique", "std",
                    "eta2_station"]].merge(base[["target"] + list(base_sets)], on = "target")
    feas["low_AOD_rel_iqr"] = feas.target.map(noise)
    ##  largest |rho| with an EARLIER target of the list: the later one is the
    ##  redundant one, the first of a group stays
    red_with, red_rho = [], []
    for i, t in enumerate(TNAMES):
        prev = cmat.loc[t, TNAMES[:i]].abs() if i > 0 else pd.Series(dtype = float)
        prev = prev.dropna()
        red_with.append(prev.idxmax() if len(prev) else "")
        red_rho.append(prev.max() if len(prev) else np.nan)
    feas["max_rho_earlier"] = np.round(red_rho, 3)
    feas["with"]            = red_with

    def flags_of(r):
        """The rules, in words, each true rule adds a flag"""
        f = []
        if r.n_valid < MIN_VALID_ROWS:
            f.append("too_few")
        if r.frac_null > MAX_NULL_FRAC:
            f.append("mostly_missing")
        if r.n_unique <= 1 or not (r["std"] > 0):
            f.append("constant")
        if r.B1_sza >= GEOMETRY_R2:
            f.append("geometry_only")
        if r.B3_aod_sza_ae < LOW_SKILL_R2:
            f.append("low_baseline_skill")
        if r.max_rho_earlier >= REDUNDANT_RHO:
            f.append(f"redundant({r['with']})")
        if r.eta2_station > STATION_ETA2:
            f.append("station_dominated")
        ##  only for the efficiencies: RF itself is small at low AOD and its relative
        ##  spread is large by construction, RFE = RF / AOD is the ratio of two
        ##  small numbers there and the noise goes into the target
        if r.target.startswith("INV_RFE") and r.low_AOD_rel_iqr > NOISY_REL_IQR:
            f.append("noisy_low_AOD")
        return f

    def verdict_of(f):
        """Verdict from the flags: hard stops first, then the weaker ones"""
        if any(x in f for x in ["too_few", "mostly_missing", "constant"]):
            return "not_usable"
        if "geometry_only" in f:
            return "trivial"
        if any(x.startswith("redundant") for x in f):
            return "redundant"
        if any(x in f for x in ["low_baseline_skill", "noisy_low_AOD", "station_dominated"]):
            return "feasible_with_care"
        return "feasible"

    feas["flags"]   = feas.apply(lambda r: " ".join(flags_of(r)), axis = 1)
    feas["verdict"] = feas["flags"].str.split().apply(verdict_of)
    feas.to_csv(f"{pfx}_feasibility.csv", index = False)
    report += ["11. Feasibility (rules and thresholds at the top of the report)",
               feas.round(3).to_string(index = False), ""]
    log("Feasibility:")
    print(feas[["target", "n_valid", "B1_sza", "B3_aod_sza_ae", "max_rho_earlier", "flags", "verdict"]]
          .round(3).to_string(index = False))
    log(f"Plots saved: {pfx}_*.png")



##  10. Level 1.5 against Level 2.0  ===========================================
if {15, 20} <= set(data):
    log("======== Level 1.5 against Level 2.0 ========")
    d15, d20 = data[15], data[20]
    key = ["Site", "time", "scan"]
    both = d15[key + TNAMES + ["AOD440"]].merge(d20[key + TNAMES], on = key, how = "inner",
                                                suffixes = ("_15", "_20"))
    report += [f"{'=' * 30}  Level 1.5 against 2.0  {'=' * 30}",
               f"Retrievals lev15 {len(d15)}  lev20 {len(d20)}  in both (Site, time, scan) {len(both)}",
               f"lev20 retrievals not in lev15: {len(d20) - len(both)}  (expected 0)",
               ""]
    if len(d20) - len(both) > 0:
        log(f"WARNING {len(d20) - len(both)} lev20 retrievals are not in lev15 "
            f"(reprocessed times?), the comparison uses the common ones")

    ##  Same retrieval, same values?
    rows = []
    for t in TNAMES:
        a, b = both[f"{t}_15"], both[f"{t}_20"]
        ok   = a.notna() & b.notna()
        diff = (b - a)[ok]
        rows.append(dict(target = t, n_both = int(ok.sum()),
                         null_15_given_20 = int((a.isna() & b.notna()).sum()),
                         null_20_given_15 = int((b.isna() & a.notna()).sum()),
                         frac_identical = round((diff.abs() < 1e-6).mean(), 4) if ok.any() else np.nan,
                         max_abs_diff = diff.abs().max() if ok.any() else np.nan))
    lev_tab = pd.DataFrame(rows)
    report += ["Target values of the same retrieval in both levels", lev_tab.to_string(index = False), ""]
    print(lev_tab.to_string(index = False))

    ##  Is L2.0 a biased subset? fraction of the L1.5 retrievals in L2.0 per AOD bin
    d15m = d15[key + ["AOD440"]].merge(d20[key].assign(in20 = True), on = key, how = "left")
    d15m["in20"] = d15m.in20.fillna(False).astype(bool)
    fr = binned_median(d15m.AOD440, d15m.in20.astype(float), AOD_EDGES)
    ##  per bin mean of the 0 / 1 flag is the fraction (median is not)
    fr["frac_in_20"] = d15m.groupby(pd.cut(d15m.AOD440, AOD_EDGES), observed = False).in20.mean().values
    st_fr = d15m.groupby("Site").in20.mean().sort_values()
    report += ["Fraction of the lev15 retrievals that are in lev20, per AOD 440 bin",
               fr[["x", "n", "frac_in_20"]].round(3).to_string(index = False),
               f"Per station: median {st_fr.median():.3f}, stations with none in lev20: "
               f"{list(st_fr.index[st_fr == 0])}", ""]

    fig, axs = plt.subplots(1, 3, figsize = (17, 4.5))
    axs[0].plot(fr.x, fr.frac_in_20, "-o")
    axs[0].set(xscale = "log", xlabel = "coincident AOD 440 (lev15)", ylabel = "fraction also in lev20",
               ylim = (0, 1.02), title = "Level 2.0 coverage of the 1.5 retrievals")
    axs[0].grid(alpha = 0.3)
    axs[1].bar(range(len(st_fr)), st_fr.values, color = "tab:blue")
    axs[1].set_xticks(range(len(st_fr)))
    axs[1].set_xticklabels(st_fr.index, rotation = 90, fontsize = max(3, min(7, 400 / len(st_fr))))
    axs[1].set(ylabel = "fraction also in lev20", title = "per station")
    for LEV, c in level_colors.items():
        if LEV in data and "AOD440" in data[LEV]:
            axs[2].hist(data[LEV].AOD440.dropna(), bins = np.logspace(-2.3, 0.6, 60), histtype = "step",
                        color = c, density = True, label = f"lev{LEV} ({len(data[LEV])})")
    axs[2].set(xscale = "log", xlabel = "coincident AOD 440", ylabel = "density",
               title = "AOD distribution of the two levels")
    axs[2].legend()
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / f"{SCRIPT_NAME}_{DATA_SCHEME}_levels_coverage.png", dpi = 130)
    plt.close(fig)

    ##  Distributions of the targets in the two levels
    fig, axs = panel_grid(len(TNAMES))
    for ax, t in zip(axs, TNAMES):
        allv = pd.concat([data[L][t] for L in (15, 20)]).dropna()
        if len(allv) == 0:
            continue
        bins = np.linspace(allv.quantile(0.001), allv.quantile(0.999), 60)
        if bins[0] == bins[-1]:
            bins = 10
        for LEV, c in level_colors.items():
            ax.hist(data[LEV][t].dropna(), bins = bins, histtype = "step", color = c, density = True,
                    label = f"lev{LEV}")
        ax.set_title(t, fontsize = 8)
        ax.tick_params(labelsize = 7)
    axs[0].legend(fontsize = 7)
    fig.suptitle("Target distributions, lev15 (blue) and lev20 (red), normalised")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / f"{SCRIPT_NAME}_{DATA_SCHEME}_levels_distributions.png", dpi = 130)
    plt.close(fig)


##  Write the report  ----------------------------------------------------------
report_file = PLOTS_DIR / f"{SCRIPT_NAME}_{DATA_SCHEME}_report.txt"
with open(report_file, "w") as f:
    f.write("\n".join(str(r) for r in report) + "\n")
log(f"Report: {report_file}")
log(f"Done in {datetime.now() - TIC}")
