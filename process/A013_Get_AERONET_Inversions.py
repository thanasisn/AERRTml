#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
A013_Get_AERONET_Inversions.py

Download the AERONET inversion product with the radiative forcing (the
targets) for the stations of A011, and store it in a duckdb.

Scientific logic, step by step
  1. Read the selected stations (Stations.File, from A011).
  2. Download, for every station and enabled scan (Inversions.Scans: ALM15,
     HYB15, ALM20, HYB20), the inversion product Inversions.Product for the whole Range,
     all points (AVG 10). ALL: every retrieval product in one file (size
     distribution, refractive index, SSA, asymmetry, broadband and spectral
     fluxes, radiative forcing, ...); FRC: only fluxes and radiative forcing.
     One raw text file (gzip, .txt.gz) per station and scan is kept on disk
     (Data.Raw_path/INV_<Product>_<SCAN><LEVEL>/).
       - files on disk are skipped, unless Download.Replace
       - files that came back with no data are requested again when
         Download.RetryEmpty
  3. Fail-safe: when some downloads failed stop BEFORE building the tables,
     a rerun downloads only the missing files.
  4. Read every raw file, with checks that stop on a format change:
       - the header must be the same for all stations of a scan
         (ALM and HYB differ only in the names of the scattering angle bins)
       - the site, the quality level and the scan type in the file must be
         the requested ones
       - every value of a numeric column must convert to a number
     Rows are kept only inside the Range [Start, Until).
     AERONET fill values (Inversions.FillValue) become NULL.
  5. The columns of InversionColumns are renamed to the target names
     (INV_RF_BOA, ...). The script stops when one is missing and prints the
     headers of the file. All other columns keep the AERONET names.
  Steps 6 to 10 are done for each level apart (15 = Level 1.5, 20 = Level 2.0),
  every level has its own tables, reports and plots. The levels are NOT merged:
  a Level 2.0 retrieval is also in Level 1.5, merging would count it twice.
  The fail-safes on "too few" stop only for Inversions.MainLevel, the level
  used in the next steps, for the other level they are warnings.
  6. Double counting fail-safe: an ALM and a HYB retrieval of one station
     within Inversions.DuplicateMin minutes are the same sky conditions,
     only the Inversions.PreferScan one is kept.
  7. Stations with fewer than Stations.MinInversions kept retrievals are
     dropped (their rows go to the dropped table, with the reason).
     Then the station-wise split check of A011 is done again with the
     stations that are left (Models.Splits.MinStationsPerSet), stop if too few.
  8. Write the tables, read back and compare the counts (fail-safe).
  9. Checks and report: retrievals per station and scan, the AERONET Level 2
     criteria flags, coincident AOD 440, the targets against
     Targets.TargetVars.physical_limits (counted, not removed), and the
     atmospheric forcing RF_TOA - RF_BOA, which must be >= 0 for shortwave
     (aerosol absorption heats the layer).
 10. Plots: retrievals per station, target distributions, forcing against
     AOD 440, time of day / month, map, one time series per station.

Output
    duckdb:  <Data.AERONET_duckdb>_<DataScheme>_INV.duckdb
             table inversions_lev<L>           kept retrievals, used by A020 / A030
             table inversions_dropped_lev<L>   dropped retrievals with drop_reason
             table stations_inversions_lev<L>  counts and flags per station
             table download_log                one row per station and scan
             (<L> = 15, 20)
    NOTE a separate db from A012 (_DS.duckdb): A012 and A013 run at the same
    time in the Slurm chain, duckdb allows one writer.

Usage
    python A013_Get_AERONET_Inversions.py -p hpc_AER_RF_DS_2025
"""

##  Imports  -------------------------------------------------------------------
import argparse
import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import ibis
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from helpers.aeronet_web import (build_url, fetch_to_file, read_raw, read_aeronet_text,
                                 aeronet_time, split_column_types, to_typed)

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


def write_table(con, name, df):
    """
    Drop `name` if it exists and create it from a DataFrame.
    Schema first, then insert, datetimes are stored as TIMESTAMP (us)
    (same way as in A012 and the DUSTR scripts).
    """
    df = df.copy()
    for col in df.select_dtypes("datetime").columns:
        df[col] = df[col].astype("datetime64[us]")
    if name in con.list_tables():
        con.drop_table(name)
    con.create_table(name, schema = ibis.memtable(df).schema())
    if len(df) > 0:
        con.insert(name, df)


##  Read profile  --------------------------------------------------------------
parser = argparse.ArgumentParser(description = "Download AERONET inversions with radiative forcing")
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
DATA_SCHEME  = cnf["Mode"]["DataScheme"]
INV          = cnf["Inversions"]
DL           = cnf["Download"]
RANGE_START  = pd.Timestamp(cnf["Range"]["Start"])
RANGE_UNTIL  = pd.Timestamp(cnf["Range"]["Until"])
STATIONS_FL  = Path(cnf["Stations"]["File"])
MIN_INV      = int(cnf["Stations"]["MinInversions"])
SPLITS       = cnf["Models"]["Splits"]
RAW_DIR      = Path(cnf["Data"]["Raw_path"])
DB_FILE      = Path(f"{cnf['Data']['AERONET_duckdb']}_{DATA_SCHEME}_INV.duckdb")
PLOTS_DIR    = Path(cnf["LOGs"]["Plots"])
PRODUCT      = INV["Product"]
FILL_VALUE   = float(INV["FillValue"])
DUP_MIN      = float(INV["DuplicateMin"])
PREFER       = INV["PreferScan"]
INV_COLS     = dict(cnf["InversionColumns"])          ##  target name -> AERONET column
TARGETS      = cnf.get("Targets", {}).get("TargetVars", {}) or {}

##  Scans to download: the service flag is <SCAN><LEVEL>, e.g. ALM15
SCAN_FLAGS = [s for s, on in INV["Scans"].items() if on]

##  Levels of the enabled scans, each level is processed apart (steps 6-10)
LEVELS     = sorted({int(s[3:]) for s in SCAN_FLAGS if s[3:].isdigit()})
MAIN_LEVEL = int(INV["MainLevel"])

##  Scan type text in the file (Retrieval_Measurement_Scan_Type) of each scan code
SCAN_TYPE = {"ALM": "Almucantar", "HYB": "Hybrid"}

##  Days requested: the service includes both days, Until is exclusive
FIRST_DAY = RANGE_START.normalize()
LAST_DAY  = (RANGE_UNTIL - pd.Timedelta(seconds = 1)).normalize()

##  Show the options, so the log documents the run
log(f"Range:          {RANGE_START} .. {RANGE_UNTIL}  (request days {FIRST_DAY:%F} .. {LAST_DAY:%F})")
log(f"Service:        {INV['ServiceURL']}")
log(f"Product:        {PRODUCT}  Scans: {SCAN_FLAGS}  AVG: {INV['AVG']}")
log(f"Levels:         {LEVELS}  MainLevel: {MAIN_LEVEL}")
log(f"DuplicateMin:   {DUP_MIN}  PreferScan: {PREFER}")
log(f"MinInversions:  {MIN_INV}")
log(f"Target columns: {INV_COLS}")
log(f"Stations:       {STATIONS_FL}")
log(f"Raw files:      {RAW_DIR}")
log(f"Output db:      {DB_FILE}")
log(f"Download:       NWorkers={DL['NWorkers']}  Pause={DL['Pause']}  "
    f"Replace={DL['Replace']}  RetryEmpty={DL['RetryEmpty']}")

##  Sanity of the options
if RANGE_UNTIL <= RANGE_START:
    stop("Range.Until must be after Range.Start")
if len(SCAN_FLAGS) == 0:
    stop("No scan enabled in Inversions.Scans")
bad_flags = [s for s in SCAN_FLAGS if not re.fullmatch(r"(ALM|HYB)(10|15|20)", s)]
if bad_flags:
    stop(f"Inversions.Scans must be ALM / HYB with level 10, 15 or 20, got {bad_flags}")
if MAIN_LEVEL not in LEVELS:
    stop(f"Inversions.MainLevel {MAIN_LEVEL} has no enabled scan in Inversions.Scans {SCAN_FLAGS}")
if int(INV["AVG"]) != 10:
    stop(f"Inversions.AVG must be 10 (all points), got {INV['AVG']}")
if PREFER not in ("ALM", "HYB"):
    stop(f"Inversions.PreferScan must be ALM or HYB, got {PREFER}")
if len(INV_COLS) == 0:
    stop("InversionColumns is empty, there are no targets to read")
if not STATIONS_FL.is_file():
    stop(f"Stations file not found, run A011 first: {STATIONS_FL}")

##  Output folders are created when missing (the first run on the hpc stopped
##  here because Data.AERONET_duckdb pointed to a folder not made yet)
for folder in [DB_FILE.parent, RAW_DIR]:
    if not folder.is_dir():
        log(f"Create missing folder: {folder}")
RAW_DIR.mkdir(parents = True, exist_ok = True)
DB_FILE.parent.mkdir(parents = True, exist_ok = True)
PLOTS_DIR.mkdir(parents = True, exist_ok = True)


##  1. Selected stations  ------------------------------------------------------
stations = pd.read_parquet(STATIONS_FL)
log(f"Stations from A011: {len(stations)}")

if len(stations) == 0:
    stop("The stations file is empty")
if stations.Site.duplicated().any():
    stop(f"Duplicate sites in the stations file: {sorted(stations.Site[stations.Site.duplicated()])}")
if (stations.Data_Scheme != DATA_SCHEME).any():
    stop(f"Stations file is of another DataScheme: {stations.Data_Scheme.unique()}")


##  2. Download  ---------------------------------------------------------------
tasks = []
for flag in SCAN_FLAGS:
    tag      = f"INV_{PRODUCT}_{flag}"
    scan_dir = RAW_DIR / tag
    scan_dir.mkdir(parents = True, exist_ok = True)
    for site in stations.Site:
        raw_file = scan_dir / f"{site}_{FIRST_DAY:%Y%m%d}_{LAST_DAY:%Y%m%d}.txt.gz"
        url      = build_url(INV["ServiceURL"], site, FIRST_DAY, LAST_DAY,
                             {"product": PRODUCT, "AVG": INV["AVG"], flag: 1})
        tasks.append(dict(flag = flag, scan = flag[:3], level = int(flag[3:]), tag = tag,
                          Site = site, file = raw_file, url = url))


def has_rows(raw_file):
    """True when a raw file has at least one data row after the header"""
    info, df = read_aeronet_text(read_raw(raw_file))
    return df is not None and len(df) > 0


##  Decide what to request, the reason is logged per task
todo = []
for t in tasks:
    if not t["file"].exists():
        t["action"] = "get_new"
    elif DL["Replace"]:
        t["action"] = "get_replace"
    elif DL["RetryEmpty"] and not has_rows(t["file"]):
        t["action"] = "get_retry_empty"
    else:
        t["action"] = "on_disk"
    if t["action"] != "on_disk":
        todo.append(t)

log(f"Station x scan files: {len(tasks)}  to download: {len(todo)}")
for act in ["get_new", "get_replace", "get_retry_empty", "on_disk"]:
    log(f"   {act:<16s} {sum(t['action'] == act for t in tasks)}")


def download(t):
    """Download one task, never raises, the status goes to the log table"""
    try:
        nbytes = fetch_to_file(t["url"], t["file"], timeout = 300, retries = 3,
                               pause = DL["Pause"])
        return dict(status = "downloaded", bytes = nbytes, error = "")
    except Exception as e:
        return dict(status = "error", bytes = 0, error = str(e)[:300])


##  Parallel requests, kept low (Download.NWorkers), it is a public service
if len(todo) > 0:
    done_n = 0
    with ThreadPoolExecutor(max_workers = int(DL["NWorkers"])) as pool:
        futures = {pool.submit(download, t): t for t in todo}
        for fut in as_completed(futures):
            t = futures[fut]
            t.update(fut.result())
            done_n += 1
            log(f"   {done_n:4d}/{len(todo)}  {t['flag']:<6s} {t['Site']:<28s} "
                f"{t['status']:<10s} {t['bytes'] / 1024:8.1f} kB  {t['error']}")

for t in tasks:
    if t["action"] == "on_disk":
        t.update(dict(status = "on_disk", bytes = t["file"].stat().st_size, error = ""))

dl_log = pd.DataFrame(tasks)[["flag", "scan", "level", "tag", "Site", "action",
                              "status", "bytes", "error", "file", "url"]]
dl_log["file"] = dl_log.file.astype(str)

dl_log_file = STATIONS_FL.parent / f"{SCRIPT_NAME}_{DATA_SCHEME}_download_log.csv"
dl_log.to_csv(dl_log_file, index = False)
log(f"Download log: {dl_log_file}")


##  3. Fail-safe on failed downloads  ------------------------------------------
failed = dl_log[dl_log.status == "error"]
if len(failed) > 0:
    print(failed[["flag", "Site", "error"]].to_string(index = False))
    stop(f"{len(failed)} downloads failed. Run again, the files on disk are skipped. "
         f"If a station fails always, check it on the AERONET site, "
         f"or add it to Stations.Exclude and rerun A011")


##  4.-5. Read the raw files  --------------------------------------------------
frames   = []    ##  one DataFrame per station and scan
per_file = []    ##  counts per station and scan

##  Instrument wavelengths in the column names of the inversion files
##  Standard Cimel: 440, 675, 870, 1020 nm. SeaPRISM sites (AERONET-OC, ocean
##  platforms such as AAOT) measure at 443, 667, 865 nm, so their files name
##  every spectral column with these wavelengths: with Product ALL this is SSA,
##  asymmetry, refractive index, AOD extinction, spectral fluxes, lidar /
##  depolarization ratio, scattering angle bins and surface albedo.
##  The broadband targets (Rad_Forcing, Forcing_Eff, Flux_*) are named the same.
##  All "[443nm]" like columns are renamed to the nominal wavelength, so all
##  stations go to one table. The 3-5 nm shift is small for SSA / asymmetry, but
##  the stations renamed are flagged (wl_renamed) and reported, to drop or test
##  them later.
WL_NOMINAL = {"443": "440", "667": "675", "865": "870"}
wl_renamed_sites = set()

##  Product ALL: the volume size distribution dV/dlnr (um^3/um^2) has one column
##  per radius bin, and the header gives only the radius (e.g. "0.050000").
##  These columns are renamed to "dVdlnr[r=0.050000um]" so the names say what
##  they are (22 bins, 0.05 to 15 um).
size_bin_renamed = False

for flag in SCAN_FLAGS:
    scan, level = flag[:3], int(flag[3:])
    log(f"---- {flag}  ({SCAN_TYPE[scan]}, lev{level})")

    header_ref   = None
    numeric_cols = None
    text_cols    = None

    scan_log = dl_log[dl_log.flag == flag]
    for i, row in enumerate(scan_log.itertuples(), start = 1):
        site     = row.Site
        raw_file = Path(row.file)
        info, df = read_aeronet_text(read_raw(raw_file))

        ##  A reply with only the title line ("AERONET Data Download ...") and no
        ##  header is how the service answers when a level has no data at all for
        ##  the site (seen for Level 2.0 of 2025): no data, not a format error
        title_only = all(l.startswith("AERONET Data Download") for l in info if l.strip())
        if df is None and title_only:
            df = pd.DataFrame()

        if df is None:
            print("\n".join(info))
            stop(f"No 'AERONET_Site,' header in {raw_file}, first lines above")

        if len(df) == 0:
            per_file.append(dict(Site = site, scan = scan, level = level, rows_file = 0, rows_range = 0,
                                 dup_time = 0))
            log(f"   {i:4d}/{len(scan_log)}  {site:<28s} no data")
            continue

        ##  Size distribution bins: radius only in the header -> dVdlnr[r=...um]
        size_map = {c: f"dVdlnr[r={c}um]" for c in df.columns
                    if re.fullmatch(r"\d+\.\d+", c)}
        if size_map:
            df = df.rename(columns = size_map)
            if not size_bin_renamed:
                log(f"Size distribution: {len(size_map)} radius bins renamed, "
                    f"{list(size_map.values())[0]} .. {list(size_map.values())[-1]}")
                size_bin_renamed = True

        ##  SeaPRISM wavelengths of the spectral columns -> nominal (see above)
        wl_map = {c: re.sub(r"\[(443|667|865)(nm|m)\]",
                            lambda m: f"[{WL_NOMINAL[m.group(1)]}{m.group(2)}]", c)
                  for c in df.columns}
        wl_map = {k: v for k, v in wl_map.items() if k != v}
        if wl_map:
            df = df.rename(columns = wl_map)
            wl_renamed_sites.add(site)
            log(f"   {site}: {len(wl_map)} columns at 443 / 667 / 865 nm renamed to 440 / 675 / 870 nm")

        ##  Same header for all stations of one scan (after the renaming above)
        if header_ref is None:
            header_ref = list(df.columns)
            log(f"Header of {flag} ({len(header_ref)} columns) from {site}")
        elif list(df.columns) != header_ref:
            print("only in this file: ", sorted(set(df.columns) - set(header_ref)))
            print("missing here:      ", sorted(set(header_ref) - set(df.columns)))
            stop(f"Header of {raw_file.name} differs from the first {flag} file")

        ##  The target columns must exist, print the headers to fix InversionColumns
        missing = [c for c in INV_COLS.values() if c not in df.columns]
        if missing:
            print("Headers in the file:")
            print("\n".join(f"   {c}" for c in df.columns))
            stop(f"InversionColumns not in the {PRODUCT} file: {missing}. "
                 f"Fix the names in the profile (headers above). Single scattering "
                 f"albedo / asymmetry are not in FRC, they need Inversions.Product ALL")

        ##  Time, UTC, of the sky scan
        df = df.copy()
        df["time"], date_time_cols = aeronet_time(df)
        if df.time.isna().any():
            print(df[df.time.isna()].iloc[:5, :4].to_string())
            stop(f"{df.time.isna().sum()} rows with bad date / time in {raw_file}")
        df = df.drop(columns = date_time_cols)

        sites_in_file = df["AERONET_Site"].str.strip().unique()
        if list(sites_in_file) != [site]:
            stop(f"{raw_file.name}: requested site {site}, file has {sites_in_file}")

        ##  Types are decided once per scan, on the first file
        if numeric_cols is None:
            numeric_cols, text_cols = split_column_types(df.drop(columns = ["time"]))
            text_cols = [c for c in text_cols if c != "AERONET_Site"]
            log(f"Numeric columns: {len(numeric_cols)}")
            log(f"Text columns:    {text_cols}")
            not_num = [c for c in INV_COLS.values() if c not in numeric_cols]
            if not_num:
                stop(f"Target columns are not numeric: {not_num}")

        typed, n_bad = to_typed(df, numeric_cols, text_cols, FILL_VALUE)
        if n_bad > 0:
            stop(f"{raw_file.name}: {n_bad} values of numeric columns are not numbers")

        ##  Requested level and scan type
        levels = typed["Inversion_Data_Quality_Level"].unique()
        if list(levels) != [f"lev{level}"]:
            stop(f"{raw_file.name}: requested lev{level}, file has {levels}")
        stypes = typed["Retrieval_Measurement_Scan_Type"].unique()
        if list(stypes) != [SCAN_TYPE[scan]]:
            stop(f"{raw_file.name}: requested {SCAN_TYPE[scan]}, file has {stypes}")

        ##  Identification columns, File as in Init.Table.Columns
        typed.insert(0, "wl_renamed", bool(wl_map))
        typed.insert(0, "File",  raw_file.name)
        typed.insert(0, "level", level)
        typed.insert(0, "scan",  scan)
        typed.insert(0, "time",  df["time"])
        typed.insert(0, "Site",  site)

        ##  Range [Start, Until)
        n_file = len(typed)
        typed  = typed[(typed.time >= RANGE_START) & (typed.time < RANGE_UNTIL)]

        ##  Same time twice in one scan file is a repeated row
        n_dup = int(typed.time.duplicated().sum())
        if n_dup > 0:
            log(f"   WARNING {site} {flag}: {n_dup} duplicate times, the first is kept")
            typed = typed[~typed.time.duplicated()]

        per_file.append(dict(Site = site, scan = scan, level = level, rows_file = n_file,
                             rows_range = len(typed), dup_time = n_dup))
        frames.append(typed)
        log(f"   {i:4d}/{len(scan_log)}  {site:<28s} retrievals {len(typed):5d}  "
            f"(file {n_file}, dup {n_dup})")

if len(frames) == 0:
    stop("No station has inversions in Range")

##  ALM and HYB differ in the scattering angle bin names, concat keeps both (NULL in the other)
inv = pd.concat(frames, ignore_index = True)
per_file = pd.DataFrame(per_file)

##  Target names, the AERONET name is in the profile and in the report
inv = inv.rename(columns = {v: k for k, v in INV_COLS.items()})
log(f"Retrievals read: {len(inv)}  ({inv.groupby(['level', 'scan']).size().to_dict()})")

##  All levels, each level is taken from here in the loop below
inv_all = inv

##  Download log in the db, once for all levels
con = ibis.duckdb.connect(str(DB_FILE))
log(f"DB opened {DB_FILE}")
write_table(con, "download_log", dl_log)

level_counts = []   ##  kept retrievals per station and level, for the comparison



##  Steps 6 to 10, for each level apart  ======================================
##  Level 2.0 retrievals are also in Level 1.5, so the levels are never merged:
##  every level gets its own tables (suffix _lev15, _lev20), reports and plots
for LEV in LEVELS:
    IS_MAIN = LEV == MAIN_LEVEL
    LSFX    = f"_lev{LEV}"
    log(f"======== Level {LEV}  {'(MainLevel)' if IS_MAIN else ''}  ========")

    inv = inv_all[inv_all.level == LEV].copy()
    if len(inv) == 0:
        if IS_MAIN:
            stop(f"No lev{LEV} inversion inside the Range (MainLevel)")
        log(f"WARNING: no lev{LEV} inversion inside the Range, no tables for this level")
        continue

    ##  6. ALM / HYB duplicates  ---------------------------------------------------
    ##  For every retrieval of the other scan, find the nearest retrieval of the
    ##  preferred scan at the same station. Closer than DuplicateMin -> duplicate
    inv = inv.sort_values("time").reset_index(drop = True)
    inv["drop_reason"] = ""

    other = "HYB" if PREFER == "ALM" else "ALM"
    pref_t  = inv[inv.scan == PREFER][["Site", "time"]].rename(columns = {"time": "time_pref"})
    pref_t["time"] = pref_t.time_pref
    oth     = inv[inv.scan == other][["Site", "time"]].reset_index()
    n_dup_scan = 0
    if len(pref_t) > 0 and len(oth) > 0:
        near = pd.merge_asof(oth.sort_values("time"), pref_t.sort_values("time"),
                             on = "time", by = "Site", direction = "nearest",
                             tolerance = pd.Timedelta(minutes = DUP_MIN))
        dup_idx = near.loc[near.time_pref.notna(), "index"]
        inv.loc[dup_idx, "drop_reason"] = "duplicate_scan"
        n_dup_scan = len(dup_idx)
        if n_dup_scan > 0:
            dt = (near.time - near.time_pref).abs().dt.total_seconds() / 60
            log(f"Time difference of the duplicates [min]: {dt.dropna().describe().round(2).to_dict()}")
    log(f"{other} retrievals within {DUP_MIN} min of a {PREFER} one (dropped): {n_dup_scan}")


    ##  7. MinInversions per station  ----------------------------------------------
    kept_n = (inv[inv.drop_reason == ""].groupby("Site").size()
              .reindex(stations.Site, fill_value = 0))
    few    = kept_n[kept_n < MIN_INV]
    inv.loc[(inv.drop_reason == "") & inv.Site.isin(few.index), "drop_reason"] = "min_inversions"
    log(f"Stations with < {MIN_INV} retrievals: {len(few)} "
        f"(with zero: {(few == 0).sum()})")

    st_inv = stations[["Site", "latitude", "longitude", "elevation_m"]].copy()
    for scan in ["ALM", "HYB"]:
        st_inv[f"n_{scan}"] = st_inv.Site.map(inv[inv.scan == scan].groupby("Site").size()).fillna(0).astype(int)
    st_inv["n_duplicate_scan"] = st_inv.Site.map(inv[inv.drop_reason == "duplicate_scan"]
                                                 .groupby("Site").size()).fillna(0).astype(int)
    st_inv["n_kept"]           = st_inv.Site.map(kept_n).astype(int)
    st_inv["ok_min_inversions"] = st_inv.n_kept >= MIN_INV
    st_inv.insert(0, "Data_Scheme", DATA_SCHEME)

    kept    = inv[inv.drop_reason == ""].drop(columns = ["drop_reason"]).reset_index(drop = True)
    dropped = inv[inv.drop_reason != ""].reset_index(drop = True)
    n_st_ok = int(st_inv.ok_min_inversions.sum())
    log(f"Kept retrievals: {len(kept)} at {n_st_ok} stations,  dropped: {len(dropped)} "
        f"{dropped.drop_reason.value_counts().to_dict()}")

    ##  Fail-safe: retrievals must be left, and the station-wise split must be possible
    ##  (stop for the MainLevel, warning for the other level)
    if len(kept) == 0:
        if IS_MAIN:
            stop(f"No retrieval left after the duplicate and MinInversions filters (lev{LEV})")
        log(f"WARNING: no lev{LEV} retrieval left after the filters, no tables for this level")
        continue
    if SPLITS["Method"] == "station":
        min_pct  = min(SPLITS["Train"], SPLITS["Valid"], SPLITS["Test"])
        smallest = int(np.floor(n_st_ok * min_pct / 100))
        log(f"Station split check: {n_st_ok} stations -> smallest set ~{smallest} "
            f"(need {SPLITS['MinStationsPerSet']})")
        if smallest < SPLITS["MinStationsPerSet"]:
            msg = (f"Too few lev{LEV} stations with >= {MIN_INV} retrievals for a station-wise "
                   f"split: {n_st_ok}. Lower Stations.MinInversions, enable more scans, or widen the Domain")
            if IS_MAIN:
                st_inv.to_csv(STATIONS_FL.parent / f"{SCRIPT_NAME}_{DATA_SCHEME}_stations{LSFX}.csv", index = False)
                stop(msg)
            log(f"WARNING: {msg}")


    ##  8. Write the tables and read back  -----------------------------------------
    write_table(con, f"inversions{LSFX}",          kept)
    write_table(con, f"inversions_dropped{LSFX}",  dropped)
    write_table(con, f"stations_inversions{LSFX}", st_inv)

    ##  Counts per station and scan in the db must equal the DataFrame
    tbl  = con.table(f"inversions{LSFX}")
    db_n = (tbl.group_by(["Site", "scan"]).aggregate(n = tbl.count())
               .execute().set_index(["Site", "scan"]).n.sort_index())
    df_n = kept.groupby(["Site", "scan"]).size().sort_index()
    if not db_n.equals(df_n.astype(db_n.dtype)):
        print(pd.concat([db_n.rename("db"), df_n.rename("df")], axis = 1).to_string())
        stop(f"Counts of table inversions{LSFX} differ from the kept retrievals")
    tr = tbl.aggregate(t0 = tbl.time.min(), t1 = tbl.time.max(), n = tbl.count()).execute().iloc[0]
    log(f"Table inversions{LSFX}: {tr.n} rows, {tr.t0} .. {tr.t1}")
    if tr.t0 < RANGE_START or tr.t1 >= RANGE_UNTIL:
        stop(f"Table inversions{LSFX} has times outside the Range")
    for name in [f"inversions_dropped{LSFX}", f"stations_inversions{LSFX}"]:
        log(f"Table {name}: {con.table(name).count().execute()} rows")

    ##  for the level comparison after the loop
    level_counts.append(st_inv[["Site", "n_kept"]].assign(level = LEV))


    ##  9. Checks and report  ------------------------------------------------------
    ##  a. Targets against the physical limits of the profile (counted only, the
    ##     limits are applied later, when the target dataset is exported)
    target_rows = []
    for tname in INV_COLS:
        v   = kept[tname]
        lim = (TARGETS.get(tname) or {}).get("physical_limits") or {}
        lo, hi = lim.get("lower"), lim.get("upper")
        target_rows.append(dict(
            target = tname, aeronet_column = INV_COLS[tname], n = int(v.notna().sum()),
            n_null = int(v.isna().sum()),
            min = v.min(), p01 = v.quantile(0.01), median = v.median(),
            p99 = v.quantile(0.99), max = v.max(),
            lower = lo, upper = hi,
            n_below = int((v < lo).sum()) if lo is not None else np.nan,
            n_above = int((v > hi).sum()) if hi is not None else np.nan,
        ))
    target_stats = pd.DataFrame(target_rows)

    ##  b. Atmospheric forcing, shortwave: RF_atm = RF_TOA - RF_BOA >= 0 expected
    n_atm_neg = np.nan
    if {"INV_RF_BOA", "INV_RF_TOA"} <= set(kept.columns):
        rf_atm    = kept.INV_RF_TOA - kept.INV_RF_BOA
        n_atm_neg = int((rf_atm < -1).sum())          ##  1 W/m2 tolerance for rounding

    ##  c. AERONET quality information of the kept retrievals
    c_l2r  = "If_Retrieval_is_L2(without_L2_0.4_AOD_440_threshold)"
    c_l2a  = "If_AOD_is_L2"
    c_a440 = "Coincident_AOD440nm"
    c_sky  = "Sky_Residual(%)"
    c_sza  = "Average_Solar_Zenith_Angles_for_Flux_Calculation(Degrees)"
    qual = {}
    for c in [c_l2r, c_l2a, c_a440, c_sky, c_sza]:
        if c not in kept.columns:
            log(f"WARNING column {c} not in the file, its check is skipped")
    qual["frac_retrieval_L2_criteria"] = kept[c_l2r].eq(1).mean() if c_l2r in kept else np.nan
    qual["frac_AOD_is_L2"]             = kept[c_l2a].eq(1).mean() if c_l2a in kept else np.nan
    ##  L2 needs AOD440 >= 0.4 for the absorption products; the forcing is given
    ##  also below that, its uncertainty is larger there (CHECK if to filter later)
    qual["frac_AOD440_ge_0.4"]         = kept[c_a440].ge(0.4).mean() if c_a440 in kept else np.nan
    qual["median_sky_residual_%"]      = kept[c_sky].median() if c_sky in kept else np.nan

    ##  d. per station and scan, from the files
    per_station = (st_inv.merge(per_file[per_file.level == LEV].pivot_table(index = "Site", columns = "scan",
                                                     values = "rows_file", aggfunc = "sum")
                                        .add_prefix("file_").reset_index(),
                                on = "Site", how = "left"))

    st_inv_file = STATIONS_FL.parent / f"{SCRIPT_NAME}_{DATA_SCHEME}_stations{LSFX}.csv"
    per_station.to_csv(st_inv_file, index = False)
    log(f"Station table: {st_inv_file}")

    report_file = STATIONS_FL.parent / f"{SCRIPT_NAME}_{DATA_SCHEME}_report{LSFX}.txt"
    with open(report_file, "w") as f:
        f.write(f"{SCRIPT_NAME}  {datetime.now():%F %T}\n")
        f.write(f"Profile:    {profile_file}\n")
        f.write(f"DataScheme: {DATA_SCHEME}\n")
        f.write(f"Range:      {RANGE_START} .. {RANGE_UNTIL}\n")
        f.write(f"Product:    {PRODUCT}   Scans: {SCAN_FLAGS}\n")
        f.write(f"Level:      lev{LEV}   (MainLevel: {MAIN_LEVEL})\n")
        f.write(f"DB:         {DB_FILE}\n")
        f.write(f"Raw files:  {RAW_DIR}\n\n")
        f.write("Downloads:\n")
        f.write(dl_log.groupby(["flag", "status"]).size().to_string() + "\n\n")
        f.write(f"Stations with columns renamed from 443 / 667 / 865 nm (SeaPRISM): "
                f"{sorted(wl_renamed_sites)}\n\n")
        f.write(f"Retrievals in Range:          {len(inv)}  {inv.groupby('scan').size().to_dict()}\n")
        f.write(f"Dropped duplicate_scan:       {n_dup_scan}  ({other} within {DUP_MIN} min of {PREFER})\n")
        f.write(f"Dropped min_inversions:       {(dropped.drop_reason == 'min_inversions').sum()}  "
                f"(stations < {MIN_INV}: {len(few)})\n")
        f.write(f"Kept:                         {len(kept)}  {kept.groupby('scan').size().to_dict()}\n")
        f.write(f"Stations kept:                {n_st_ok} / {len(stations)}\n")
        f.write(f"Stations without any retrieval: {list(kept_n.index[kept_n == 0])}\n")
        f.write(f"Stations below MinInversions:   {list(few.index[few > 0])}\n\n")
        f.write("Quality of the kept retrievals:\n")
        for k, v in qual.items():
            f.write(f"   {k:<28s} {v:.3f}\n")
        f.write(f"\nAtmospheric forcing RF_TOA - RF_BOA < -1 W/m2 (not expected in SW): {n_atm_neg}\n\n")
        f.write("Targets (kept retrievals), physical_limits from Targets.TargetVars:\n")
        with pd.option_context("display.width", 300, "display.max_columns", 30):
            f.write(target_stats.to_string(index = False) + "\n")
            f.write("\nPer station:\n")
            f.write(per_station.to_string(index = False) + "\n")
    log(f"Report: {report_file}")

    ##  Also on the log, these decide if the targets are usable
    log("Targets summary:")
    print(target_stats[["target", "n", "min", "median", "max", "n_below", "n_above"]].to_string(index = False))
    for k, v in qual.items():
        log(f"   {k:<28s} {v:.3f}")
    log(f"Atmospheric forcing < -1 W/m2: {n_atm_neg}")


    ##  10. Plots  -----------------------------------------------------------------
    pfx = PLOTS_DIR / f"{SCRIPT_NAME}_{DATA_SCHEME}{LSFX}"
    scan_colors = {"ALM": "tab:blue", "HYB": "tab:orange"}

    ##  a. Retrievals per station and scan, with the MinInversions line
    s = st_inv.sort_values("Site").reset_index(drop = True)
    fig, ax = plt.subplots(figsize = (13, 4.5))
    xx = np.arange(len(s))
    ax.bar(xx, s.n_ALM, color = scan_colors["ALM"], label = "ALM")
    ax.bar(xx, s.n_HYB, bottom = s.n_ALM, color = scan_colors["HYB"], label = "HYB")
    ax.axhline(MIN_INV, c = "r", ls = "--", lw = 1, label = f"MinInversions {MIN_INV}")
    ax.set_xticks(xx)
    ax.set_xticklabels(s.Site, rotation = 90, fontsize = 4)
    ax.set_ylabel("retrievals in Range")
    ax.set_title(f"{PRODUCT} retrievals per station, kept stations {n_st_ok} / {len(s)}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(f"{pfx}_per_station.png", dpi = 150)
    plt.close(fig)

    ##  b. Distributions of the targets, per scan, with the physical limits
    ##  Grid of 4 columns, with all radiation targets there are more than 20 panels
    nt    = len(INV_COLS)
    ncol  = min(4, nt)
    nrow  = int(np.ceil(nt / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize = (4 * ncol, 3.4 * nrow), squeeze = False)
    axs = axs.ravel()
    for ax in axs[nt:]:
        ax.set_visible(False)
    for ax, tname in zip(axs, INV_COLS):
        vals = kept[tname].dropna()
        if len(vals) == 0:
            continue
        bins = np.linspace(vals.quantile(0.001), vals.quantile(0.999), 60)
        for scan in ["ALM", "HYB"]:
            ax.hist(kept.loc[kept.scan == scan, tname].dropna(), bins = bins, histtype = "step",
                    color = scan_colors[scan], label = scan)
        lim = (TARGETS.get(tname) or {}).get("physical_limits") or {}
        for k in ["lower", "upper"]:
            if lim.get(k) is not None:
                ax.axvline(lim[k], c = "r", ls = "--", lw = 1)
        ax.set_xlabel(f"{tname}\n{INV_COLS[tname]}", fontsize = 8)
        ax.legend(fontsize = 7)
    fig.suptitle(f"Targets, kept retrievals ({len(kept)})")
    fig.tight_layout()
    fig.savefig(f"{pfx}_targets_hist.png", dpi = 150)
    plt.close(fig)

    ##  c. Forcing against coincident AOD 440 (colour SZA), and TOA against BOA
    if {"INV_RF_BOA", "INV_RF_TOA"} <= set(kept.columns) and c_a440 in kept and c_sza in kept:
        fig, axs = plt.subplots(1, 3, figsize = (15, 4.5))
        for ax, tname in zip(axs[:2], ["INV_RF_BOA", "INV_RF_TOA"]):
            sc = ax.scatter(kept[c_a440], kept[tname], c = kept[c_sza], s = 2, cmap = "plasma")
            ax.set_xlabel("Coincident AOD 440 nm")
            ax.set_ylabel(f"{tname} [W/m2]")
            ax.grid(alpha = 0.3)
        fig.colorbar(sc, ax = axs[1], label = "SZA [°]")
        axs[2].scatter(kept.INV_RF_BOA, kept.INV_RF_TOA, s = 2, c = kept.scan.map(scan_colors))
        lo = np.nanmin([kept.INV_RF_BOA.min(), kept.INV_RF_TOA.min()])
        axs[2].plot([lo, 0], [lo, 0], "k--", lw = 1, label = "1:1 (no absorption)")
        axs[2].set_title("blue ALM, orange HYB", fontsize = 8)
        axs[2].set_xlabel("INV_RF_BOA [W/m2]")
        axs[2].set_ylabel("INV_RF_TOA [W/m2]")
        axs[2].legend(fontsize = 8)
        axs[2].grid(alpha = 0.3)
        fig.tight_layout()
        fig.savefig(f"{pfx}_forcing_vs_AOD.png", dpi = 150)
        plt.close(fig)

    ##  d. When the retrievals are: hour of day (UTC) and month, per scan
    fig, axs = plt.subplots(1, 2, figsize = (11, 4))
    for scan in ["ALM", "HYB"]:
        tt = kept.loc[kept.scan == scan, "time"]
        axs[0].hist(tt.dt.hour + tt.dt.minute / 60, bins = np.arange(0, 24.5, 0.5),
                    histtype = "step", color = scan_colors[scan], label = scan)
        axs[1].hist(tt.dt.month, bins = np.arange(0.5, 13.5, 1), histtype = "step",
                    color = scan_colors[scan], label = scan)
    axs[0].set_xlabel("hour UTC")
    axs[1].set_xlabel("month")
    axs[0].legend()
    fig.suptitle("Kept retrievals in time")
    fig.tight_layout()
    fig.savefig(f"{pfx}_time_of_retrievals.png", dpi = 150)
    plt.close(fig)

    ##  e. Map, size = kept retrievals, red x = dropped station
    fig, ax = plt.subplots(figsize = (11, 6))
    bad = st_inv[~st_inv.ok_min_inversions]
    ax.scatter(bad.longitude, bad.latitude, marker = "x", c = "tab:red",
               label = f"< {MIN_INV} retrievals ({len(bad)})")
    okk = st_inv[st_inv.ok_min_inversions]
    sc = ax.scatter(okk.longitude, okk.latitude, c = okk.n_kept, s = 10 + 80 * okk.n_kept / max(1, okk.n_kept.max()),
                    cmap = "viridis", edgecolor = "k", linewidth = 0.3, label = f"kept ({len(okk)})")
    fig.colorbar(sc, ax = ax, label = "kept retrievals")
    ax.set_xlabel("Longitude [°]")
    ax.set_ylabel("Latitude [°]")
    ax.legend(loc = "lower left", fontsize = 8)
    ax.grid(alpha = 0.3)
    ax.set_title(f"Inversion stations, {DATA_SCHEME}")
    fig.tight_layout()
    fig.savefig(f"{pfx}_map.png", dpi = 150)
    plt.close(fig)

    ##  f. One time series per station (all retrievals, dropped ones as x)
    if INV["Plot"]["Enable"]:
        st_dir = PLOTS_DIR / f"{SCRIPT_NAME}_{DATA_SCHEME}{LSFX}_stations"
        st_dir.mkdir(parents = True, exist_ok = True)
        for site, g in inv.groupby("Site"):
            if INV["Plot"]["Stations"] != "all" and site not in INV["Plot"]["Stations"]:
                continue
            rf_cols = [c for c in ["INV_RF_BOA", "INV_RF_TOA"] if c in g.columns]
            fig, axs = plt.subplots(len(rf_cols), 1, figsize = (11, 2.8 * len(rf_cols)),
                                    sharex = True, squeeze = False)
            for ax, c in zip(axs[:, 0], rf_cols):
                for scan in ["ALM", "HYB"]:
                    gk = g[(g.scan == scan) & (g.drop_reason == "")]
                    gd = g[(g.scan == scan) & (g.drop_reason != "")]
                    ax.plot(gk.time, gk[c], ".", ms = 3, c = scan_colors[scan], label = f"{scan} kept {len(gk)}")
                    if len(gd):
                        ax.plot(gd.time, gd[c], "x", ms = 3, c = scan_colors[scan], alpha = 0.6,
                                label = f"{scan} dropped {len(gd)}")
                ax.set_ylabel(f"{c} [W/m2]")
                ax.grid(alpha = 0.3)
                ax.legend(fontsize = 7)
            axs[0, 0].set_xlim(RANGE_START, RANGE_UNTIL)
            fig.suptitle(f"{site}  {PRODUCT}")
            fig.tight_layout()
            fig.savefig(st_dir / f"{site}_{PRODUCT}.png", dpi = 110)
            plt.close(fig)

    log(f"Plots saved: {pfx}_*.png")

con.disconnect()


##  11. Level 2.0 against Level 1.5  -------------------------------------------
##  Kept retrievals per station of each level, and the fraction of the 1.5
##  retrievals that are also 2.0 (2025 may not be calibrated everywhere yet)
if len(level_counts) > 1:
    lev_cmp = (pd.concat(level_counts)
                 .pivot_table(index = "Site", columns = "level", values = "n_kept", fill_value = 0)
                 .astype(int)
                 .add_prefix("n_kept_lev"))
    if {"n_kept_lev15", "n_kept_lev20"} <= set(lev_cmp.columns):
        n15 = lev_cmp.n_kept_lev15
        lev_cmp["frac_20_of_15"] = (lev_cmp.n_kept_lev20 / n15.where(n15 > 0)).round(3)
        log(f"Kept retrievals lev20 / lev15: {lev_cmp.n_kept_lev20.sum()} / {n15.sum()},  "
            f"stations with lev15 but no lev20: {int(((n15 > 0) & (lev_cmp.n_kept_lev20 == 0)).sum())},  "
            f"median station fraction {lev_cmp.frac_20_of_15.median():.3f}")
        fig, ax = plt.subplots(figsize = (5.5, 5))
        ax.scatter(n15, lev_cmp.n_kept_lev20, s = 10)
        mx = max(1, n15.max())
        ax.plot([0, mx], [0, mx], "k--", lw = 1, label = "1:1")
        ax.set_xlabel("kept retrievals lev15")
        ax.set_ylabel("kept retrievals lev20")
        ax.set_title("Inversions, one point per station")
        ax.legend()
        ax.grid(alpha = 0.3)
        fig.tight_layout()
        fig.savefig(PLOTS_DIR / f"{SCRIPT_NAME}_{DATA_SCHEME}_levels_15_vs_20.png", dpi = 150)
        plt.close(fig)
    lev_file = STATIONS_FL.parent / f"{SCRIPT_NAME}_{DATA_SCHEME}_levels.csv"
    lev_cmp.to_csv(lev_file)
    log(f"Level comparison: {lev_file}")

log(f"Done in {datetime.now() - TIC}")
