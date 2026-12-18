#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
A012_Get_AERONET_DirectSun.py

Download the AERONET direct sun products (the features) for the stations of
A011 and store them in a duckdb, one table per product.

Scientific logic, step by step
  1. Read the selected stations (Stations.File, from A011).
  2. Download, for every station and product (DirectSun.Products: AOD, SDA),
     the all points file (AVG 10) of every level in DirectSun.Levels
     (15 = Level 1.5, 20 = Level 2.0) for the whole Range.
     Each level goes to its own raw folder and table, the levels are NOT
     merged: Level 2.0 rows are a subset of the Level 1.5 rows (after the
     post field calibration), merging them would count a measurement twice.
     One raw text file (gzip, .txt.gz) per station and product is kept on disk
     (Data.Raw_path/<PRODUCT><LEVEL>/), so the tables can be rebuilt and
     checked without downloading again.
       - files on disk are skipped, unless Download.Replace
       - files that came back with no data are requested again when
         Download.RetryEmpty (a station may have uploaded data since)
  3. Fail-safe: when some downloads failed (network, service) stop BEFORE
     building the tables, a rerun downloads only the missing files.
  4. Read every raw file, with checks that stop on a format change:
       - the header must be the same for all stations of a product
       - the site in the file must be the requested one
       - the quality level in the file must be the requested one
       - every value of a numeric column must convert to a number
     Rows are kept only inside the Range [Start, Until).
     SDA: only solar measurements are kept (lunar rows are counted and dropped).
     AERONET fill values (DirectSun.FillValue) become NULL.
     Placeholder columns ("*Empty*") are dropped, all other columns are kept
     with the AERONET names, the date and time columns become one "time" (UTC).
  5. Write the rows of each station to the table (insert per station, the
     whole year of all stations does not have to fit in memory).
  6. Read back the tables with ibis and compare the row counts per station
     with what was inserted (fail-safe).
  7. Per station summary (csv + report): rows, days with data, first / last
     time, availability of the AOD bands used as features (440, 500, 675,
     870, 1020 nm), values outside physical ranges (counted, not removed).
     Level 2.0 against Level 1.5: rows per station of each level, the
     fraction of the 1.5 rows that reached 2.0 (2025 may not be calibrated
     everywhere yet).
  8. Plots: daily counts of all stations, distributions, and one time series
     image per station (DirectSun.Plot), for every product and level.
  Fail-safes on "no data" stop only for DirectSun.MainLevel, the level used
  in the next steps; an empty other level is reported as a warning.

Output
    duckdb:  <Data.AERONET_duckdb>_<DataScheme>_DS.duckdb
             tables  aod<LEVEL>, sda<LEVEL>   (e.g. aod15, sda15, aod20, sda20)
             table   download_log   (one row per station and product)
    NOTE A013 writes the inversions to a separate db (_INV.duckdb): A012 and
    A013 run at the same time in the Slurm chain, duckdb allows one writer.

Usage
    python A012_Get_AERONET_DirectSun.py -p hpc_AER_RF_DS_2025
"""

##  Imports  -------------------------------------------------------------------
import argparse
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


##  Read profile  --------------------------------------------------------------
parser = argparse.ArgumentParser(description = "Download AERONET direct sun products")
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
DS           = cnf["DirectSun"]
DL           = cnf["Download"]
RANGE_START  = pd.Timestamp(cnf["Range"]["Start"])
RANGE_UNTIL  = pd.Timestamp(cnf["Range"]["Until"])
STATIONS_FL  = Path(cnf["Stations"]["File"])
RAW_DIR      = Path(cnf["Data"]["Raw_path"])
DB_FILE      = Path(f"{cnf['Data']['AERONET_duckdb']}_{DATA_SCHEME}_DS.duckdb")
PLOTS_DIR    = Path(cnf["LOGs"]["Plots"])
LEVELS       = [int(l) for l in DS["Levels"]]
MAIN_LEVEL   = int(DS["MainLevel"])
FILL_VALUE   = float(DS["FillValue"])

##  Products to download: the service flag is <PRODUCT><LEVEL>, e.g. AOD15
PRODUCTS = [p for p, on in DS["Products"].items() if on]

##  Every product at every level, e.g. [("AOD", 15), ("AOD", 20), ("SDA", 15), ...]
TAGS = [(prod, lev) for prod in PRODUCTS for lev in LEVELS]

##  Days requested: the service includes both days, Until is exclusive
FIRST_DAY = RANGE_START.normalize()
LAST_DAY  = (RANGE_UNTIL - pd.Timedelta(seconds = 1)).normalize()

##  Show the options, so the log documents the run
log(f"Range:        {RANGE_START} .. {RANGE_UNTIL}  (request days {FIRST_DAY:%F} .. {LAST_DAY:%F})")
log(f"Service:      {DS['ServiceURL']}")
log(f"Products:     {PRODUCTS}  Levels: {LEVELS}  MainLevel: {MAIN_LEVEL}  AVG: {DS['AVG']}")
log(f"Stations:     {STATIONS_FL}")
log(f"Raw files:    {RAW_DIR}")
log(f"Output db:    {DB_FILE}")
log(f"Download:     NWorkers={DL['NWorkers']}  Pause={DL['Pause']}  "
    f"Replace={DL['Replace']}  RetryEmpty={DL['RetryEmpty']}")

##  Sanity of the options
if RANGE_UNTIL <= RANGE_START:
    stop("Range.Until must be after Range.Start")
bad_lev = [l for l in LEVELS if l not in (15, 20)]
if len(LEVELS) == 0 or bad_lev or len(set(LEVELS)) != len(LEVELS):
    stop(f"DirectSun.Levels must be a list of 15 and / or 20 without repeats, got {LEVELS}")
if MAIN_LEVEL not in LEVELS:
    stop(f"DirectSun.MainLevel {MAIN_LEVEL} is not in DirectSun.Levels {LEVELS}")
if int(DS["AVG"]) != 10:
    stop(f"DirectSun.AVG must be 10 (all points), the matching to the inversions needs it, got {DS['AVG']}")
if len(PRODUCTS) == 0:
    stop("No product enabled in DirectSun.Products")
unknown = set(PRODUCTS) - {"AOD", "SDA"}
if unknown:
    stop(f"Unknown DirectSun.Products: {sorted(unknown)}, only AOD and SDA are handled")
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
##  The stations file must be made for this data scheme
if (stations.Data_Scheme != DATA_SCHEME).any():
    stop(f"Stations file is of another DataScheme: {stations.Data_Scheme.unique()}")


##  2. Download  ---------------------------------------------------------------
##  One task per station and product, the raw text is kept as it came (gzip)
##  File name has the requested days, a different Range gives other files
tasks = []
for prod, lev in TAGS:
    tag      = f"{prod}{lev}"
    prod_dir = RAW_DIR / tag
    prod_dir.mkdir(parents = True, exist_ok = True)
    for site in stations.Site:
        raw_file = prod_dir / f"{site}_{FIRST_DAY:%Y%m%d}_{LAST_DAY:%Y%m%d}.txt.gz"
        url      = build_url(DS["ServiceURL"], site, FIRST_DAY, LAST_DAY,
                             {tag: 1, "AVG": DS["AVG"]})
        tasks.append(dict(product = prod, level = lev, tag = tag, Site = site,
                          file = raw_file, url = url))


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

log(f"Station x product files: {len(tasks)}  to download: {len(todo)}")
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
            log(f"   {done_n:4d}/{len(todo)}  {t['tag']:<6s} {t['Site']:<28s} "
                f"{t['status']:<10s} {t['bytes'] / 1024:8.1f} kB  {t['error']}")

for t in tasks:
    if t["action"] == "on_disk":
        t.update(dict(status = "on_disk", bytes = t["file"].stat().st_size, error = ""))

dl_log = pd.DataFrame(tasks)[["product", "level", "tag", "Site", "action", "status", "bytes", "error", "file", "url"]]
dl_log["file"] = dl_log.file.astype(str)

##  Keep the log of the downloads next to the stations file, also when we stop
dl_log_file = STATIONS_FL.parent / f"{SCRIPT_NAME}_{DATA_SCHEME}_download_log.csv"
dl_log.to_csv(dl_log_file, index = False)
log(f"Download log: {dl_log_file}")


##  3. Fail-safe on failed downloads  ------------------------------------------
failed = dl_log[dl_log.status == "error"]
if len(failed) > 0:
    print(failed[["tag", "Site", "error"]].to_string(index = False))
    stop(f"{len(failed)} downloads failed. Run again, the files on disk are skipped. "
         f"If a station fails always, check it on the AERONET site, "
         f"or add it to Stations.Exclude and rerun A011")


##  4.-5. Read the raw files and write the tables  -----------------------------
con = ibis.duckdb.connect(str(DB_FILE))
log(f"DB opened {DB_FILE}")

summary    = []   ##  one row per station, product and level
daily_cnt  = {}   ##  tag -> DataFrame station x day of row counts
plot_cols  = {}   ##  tag -> columns kept for the overview plots

for prod, lev in TAGS:
    tag   = f"{prod}{lev}"
    table = tag.lower()
    log(f"---- {tag}  ->  table '{table}'")

    ##  Rebuild the table from the raw files at every run: the raw files are
    ##  the reference, the table is always what they contain now
    if table in con.list_tables():
        con.drop_table(table)
        log(f"Dropped old table '{table}'")

    header_ref   = None   ##  header of the first file with rows, all must match
    numeric_cols = None
    text_cols    = None
    schema_df    = None
    daily        = []
    overview     = []

    prod_log = dl_log[dl_log.tag == tag]
    for i, row in enumerate(prod_log.itertuples(), start = 1):
        site     = row.Site
        raw_file = Path(row.file)
        info, df = read_aeronet_text(read_raw(raw_file))

        ##  No header line: the reply is not an AERONET data file
        ##  A reply with only the title line ("AERONET Data Download ...") and no
        ##  header is how the service answers when a level has no data at all for
        ##  the site (seen for Level 2.0 of 2025): no data, not a format error
        title_only = all(l.startswith("AERONET Data Download") for l in info if l.strip())
        if df is None and title_only:
            df = pd.DataFrame()

        if df is None:
            print("\n".join(info))
            stop(f"No 'AERONET_Site,' header in {raw_file}, first lines above")

        ##  No rows: the station has no data of this product / level in Range
        if len(df) == 0:
            summary.append(dict(tag = tag, product = prod, level = lev, Site = site,
                                status = "no_data", rows = 0))
            log(f"   {i:4d}/{len(prod_log)}  {site:<28s} no data")
            continue

        ##  Placeholder columns of unused bands carry no information
        df = df[[c for c in df.columns if "empty" not in c.lower()]]

        ##  Same header for all stations, else the format changed between files
        if header_ref is None:
            header_ref = list(df.columns)
            log(f"Header of {tag} ({len(header_ref)} columns, *Empty* dropped) from {site}")
        elif list(df.columns) != header_ref:
            print("only in this file: ", sorted(set(df.columns) - set(header_ref)))
            print("missing here:      ", sorted(set(header_ref) - set(df.columns)))
            stop(f"Header of {raw_file.name} differs from the first {tag} file")

        ##  Time, UTC
        df = df.copy()
        df["time"], date_time_cols = aeronet_time(df)
        if df.time.isna().any():
            print(df[df.time.isna()].iloc[:5, :4].to_string())
            stop(f"{df.time.isna().sum()} rows with bad date / time in {raw_file}")
        df = df.drop(columns = date_time_cols)

        ##  The file must be of the requested site
        sites_in_file = df["AERONET_Site"].str.strip().unique()
        if list(sites_in_file) != [site]:
            stop(f"{raw_file.name}: requested site {site}, file has {sites_in_file}")

        ##  Types are decided once, on the first file, and applied to all
        if numeric_cols is None:
            numeric_cols, text_cols = split_column_types(df.drop(columns = ["time"]))
            text_cols = [c for c in text_cols if c != "AERONET_Site"]
            log(f"Numeric columns: {len(numeric_cols)}")
            log(f"Text columns:    {text_cols}")

        typed, n_bad = to_typed(df, numeric_cols, text_cols, FILL_VALUE)
        if n_bad > 0:
            stop(f"{raw_file.name}: {n_bad} values of numeric columns are not numbers, "
                 f"the format differs from the first {tag} file")

        ##  The file must have the requested quality level (lev15 for Level 15)
        lev_col = "Data_Quality_Level"
        if lev_col not in typed.columns:
            stop(f"No {lev_col} column in {raw_file.name}")
        levels = typed[lev_col].unique()
        if list(levels) != [f"lev{lev}"]:
            stop(f"{raw_file.name}: requested lev{lev}, file has {levels}")

        ##  SDA: solar measurements only (the lunar ones are other physics / times)
        n_lunar = 0
        mt_col  = [c for c in typed.columns if c.startswith("Measurement_Type")]
        if len(mt_col) == 1:
            is_solar = typed[mt_col[0]].str.lower() == "solar"
            n_lunar  = int((~is_solar).sum())
            typed    = typed[is_solar]

        ##  Keep rows inside the Range, [Start, Until)
        typed.insert(0, "time", df["time"])
        typed.insert(0, "Site", site)
        n_file = len(typed)
        typed  = typed[(typed.time >= RANGE_START) & (typed.time < RANGE_UNTIL)]
        n_out  = n_file - len(typed)

        ##  Duplicate times at one station would be double counted in the match
        n_dup = int(typed.time.duplicated().sum())
        if n_dup > 0:
            log(f"   WARNING {site}: {n_dup} duplicate times, the first is kept")
            typed = typed[~typed.time.duplicated()]

        typed = typed.sort_values("time").reset_index(drop = True)
        typed["time"] = typed.time.astype("datetime64[us]")

        ##  Create the table on the first station with rows, insert the rest
        ##  The schema is fixed by the first station, all others must match it
        if schema_df is None:
            schema_df = typed.iloc[:0]
            con.create_table(table, schema = ibis.memtable(schema_df).schema())
        if len(typed) > 0:
            con.insert(table, typed[schema_df.columns])

        ##  Station summary
        srow = dict(tag = tag, product = prod, level = lev, Site = site, status = "ok" if len(typed) > 0 else "no_data",
                    rows = len(typed), dropped_outside_range = n_out,
                    dropped_lunar = n_lunar, dropped_dup_time = n_dup)
        if len(typed) > 0:
            srow.update(first_time = typed.time.min(), last_time = typed.time.max(),
                        days = typed.time.dt.normalize().nunique())

        if prod == "AOD":
            ##  Availability of the bands used as features: fraction of rows with a value
            ##  Not all instruments have 500 nm (older ones have 440 / 675 / 870 / 1020 only)
            for wl in [440, 500, 675, 870, 1020]:
                srow[f"frac_AOD_{wl}"] = typed[f"AOD_{wl}nm"].notna().mean() if len(typed) else np.nan
            srow["frac_AE_440_870"] = typed["440-870_Angstrom_Exponent"].notna().mean() if len(typed) else np.nan
            srow["frac_PW"]         = typed["Precipitable_Water(cm)"].notna().mean() if len(typed) else np.nan
            ##  Physical ranges, counted only, the filtering is a later choice
            aod_cols = [c for c in numeric_cols if c.startswith("AOD_") and c.endswith("nm")]
            srow["n_AOD_negative"] = int((typed[aod_cols] < -0.02).sum().sum())
            srow["n_AOD_gt_5"]     = int((typed[aod_cols] > 5).sum().sum())
            srow["n_AE_out_-0.5_3"] = int(((typed["440-870_Angstrom_Exponent"] < -0.5) |
                                          (typed["440-870_Angstrom_Exponent"] >  3)).sum())
            srow["n_PW_gt_7cm"]    = int((typed["Precipitable_Water(cm)"] > 7).sum())
            srow["mean_AOD_500"]   = typed["AOD_500nm"].mean()
            srow["mean_AOD_440"]   = typed["AOD_440nm"].mean()
            ##  Site coordinates of the file against the station list of A011
            st = stations.set_index("Site").loc[site]
            srow["max_dlat"] = (typed["Site_Latitude(Degrees)"]  - st.latitude ).abs().max()
            srow["max_dlon"] = (typed["Site_Longitude(Degrees)"] - st.longitude).abs().max()
            pcols = ["AOD_440nm", "AOD_500nm", "AOD_675nm", "AOD_870nm", "AOD_1020nm",
                     "440-870_Angstrom_Exponent", "Precipitable_Water(cm)"]
        else:
            c_fine = "Fine_Mode_AOD_500nm[tau_f]"
            c_coar = "Coarse_Mode_AOD_500nm[tau_c]"
            c_fmf  = "FineModeFraction_500nm[eta]"
            c_tot  = "Total_AOD_500nm[tau_a]"
            for c in [c_fine, c_coar, c_fmf, c_tot]:
                if c not in typed.columns:
                    stop(f"SDA column {c} not found, columns: {list(typed.columns)}")
            srow["frac_SDA_fine"]  = typed[c_fine].notna().mean() if len(typed) else np.nan
            srow["n_FMF_out_0_1"]  = int(((typed[c_fmf] < 0) | (typed[c_fmf] > 1)).sum())
            ##  fine + coarse must give the total (it is how SDA is built)
            srow["max_abs_fine+coarse-total"] = (typed[c_fine] + typed[c_coar] - typed[c_tot]).abs().max()
            srow["mean_FMF_500"] = typed[c_fmf].mean()
            pcols = [c_tot, c_fine, c_coar, c_fmf]
        summary.append(srow)

        ##  Daily counts for the overview, and a light copy of a few columns
        if len(typed) > 0:
            daily.append(typed.groupby(typed.time.dt.normalize()).size().rename(site))
            overview.append(typed[["Site", "time"] + pcols])

        log(f"   {i:4d}/{len(prod_log)}  {site:<28s} rows {len(typed):6d}  "
            f"(outside Range {n_out}, lunar {n_lunar}, dup {n_dup})")

        ##  Per station time series plot
        if DS["Plot"]["Enable"] and len(typed) > 0 and \
           (DS["Plot"]["Stations"] == "all" or site in DS["Plot"]["Stations"]):
            st_dir = PLOTS_DIR / f"{SCRIPT_NAME}_{DATA_SCHEME}_stations"
            st_dir.mkdir(parents = True, exist_ok = True)
            fig, axs = plt.subplots(2, 1, figsize = (11, 6), sharex = True)
            if prod == "AOD":
                for c in pcols[:5]:
                    if typed[c].notna().any():
                        axs[0].plot(typed.time, typed[c], ".", ms = 1.5, label = c)
                axs[0].set_ylabel("AOD")
                axs[1].plot(typed.time, typed[pcols[5]], ".", ms = 1.5, c = "tab:green",
                            label = "AE 440-870")
                ax2 = axs[1].twinx()
                ax2.plot(typed.time, typed[pcols[6]], ".", ms = 1.5, c = "tab:blue", alpha = 0.4)
                ax2.set_ylabel("PW [cm]", color = "tab:blue")
                axs[1].set_ylabel("AE 440-870", color = "tab:green")
            else:
                for c in pcols[:3]:
                    axs[0].plot(typed.time, typed[c], ".", ms = 1.5, label = c)
                axs[0].set_ylabel("AOD 500 nm")
                axs[1].plot(typed.time, typed[pcols[3]], ".", ms = 1.5, c = "k")
                axs[1].set_ylabel("FMF 500 nm")
                axs[1].set_ylim(-0.05, 1.05)
            axs[0].legend(fontsize = 7, markerscale = 5, ncol = 3)
            axs[0].set_xlim(RANGE_START, RANGE_UNTIL)
            for ax in axs:
                ax.grid(alpha = 0.3)
            fig.suptitle(f"{site}  {tag}  rows {len(typed)}  days {srow['days']}")
            fig.tight_layout()
            fig.savefig(st_dir / f"{site}_{tag}.png", dpi = 110)
            plt.close(fig)

    ##  No station at all: stop for the main level, warn for the other
    if header_ref is None:
        if lev == MAIN_LEVEL:
            stop(f"No station has {tag} data in Range (MainLevel)")
        log(f"WARNING: no station has {tag} data in Range, table '{table}' is not created")

    daily_cnt[tag] = pd.concat(daily, axis = 1, sort = True).fillna(0).T if daily else pd.DataFrame()
    plot_cols[tag] = pd.concat(overview, ignore_index = True) if overview else pd.DataFrame()

##  Download log in the db too, to trace each table row to its file and URL
if "download_log" in con.list_tables():
    con.drop_table("download_log")
con.create_table("download_log", schema = ibis.memtable(dl_log).schema())
con.insert("download_log", dl_log)

summary = pd.DataFrame(summary)


##  6. Read back check  --------------------------------------------------------
##  Row counts per station in the db must equal what we inserted
for prod, lev in TAGS:
    tag   = f"{prod}{lev}"
    table = tag.lower()
    ##  A level without any data has no table (warned above)
    if (summary[summary.tag == tag].rows > 0).sum() == 0:
        if table in con.list_tables():
            stop(f"Table {table} exists but no rows were inserted")
        continue
    tbl   = con.table(table)
    db_n  = (tbl.group_by("Site")
                .aggregate(n = tbl.count())
                .execute()
                .set_index("Site").n)
    ins_n = summary[(summary.tag == tag) & (summary.rows > 0)].set_index("Site").rows
    if not db_n.sort_index().equals(ins_n.sort_index().astype(db_n.dtype)):
        print(pd.concat([db_n.rename("db"), ins_n.rename("inserted")], axis = 1).to_string())
        stop(f"Row counts of table {table} differ from the inserted rows")
    ##  time range of the table must be inside Range
    tr = tbl.aggregate(t0 = tbl.time.min(), t1 = tbl.time.max(), n = tbl.count()).execute().iloc[0]
    log(f"Table {table}: {tr.n} rows, {len(db_n)} stations, {tr.t0} .. {tr.t1}")
    if tr.t0 < RANGE_START or tr.t1 >= RANGE_UNTIL:
        stop(f"Table {table} has times outside the Range")

con.disconnect()


##  7. Summary and report  -----------------------------------------------------
summary_file = STATIONS_FL.parent / f"{SCRIPT_NAME}_{DATA_SCHEME}_stations_summary.csv"
summary.to_csv(summary_file, index = False)
log(f"Station summary: {summary_file}")

##  The band / range checks are reported for the main level
aod_sum = (summary[summary.tag == f"AOD{MAIN_LEVEL}"].set_index("Site")
           if "AOD" in PRODUCTS else None)

##  Level 2.0 against Level 1.5, rows per station of each product
lev_cmp = None
if set(LEVELS) == {15, 20}:
    lev_cmp = (summary.pivot_table(index = "Site", columns = "tag", values = "rows",
                                   aggfunc = "sum", fill_value = 0))
    for prod in PRODUCTS:
        n15 = lev_cmp[f"{prod}15"]
        lev_cmp[f"{prod}_frac_20_of_15"] = (lev_cmp[f"{prod}20"] / n15.where(n15 > 0)).round(3)
    lev_cmp_file = STATIONS_FL.parent / f"{SCRIPT_NAME}_{DATA_SCHEME}_levels.csv"
    lev_cmp.to_csv(lev_cmp_file)
    log(f"Level comparison: {lev_cmp_file}")

report_file = STATIONS_FL.parent / f"{SCRIPT_NAME}_{DATA_SCHEME}_report.txt"
with open(report_file, "w") as f:
    f.write(f"{SCRIPT_NAME}  {datetime.now():%F %T}\n")
    f.write(f"Profile:    {profile_file}\n")
    f.write(f"DataScheme: {DATA_SCHEME}\n")
    f.write(f"Range:      {RANGE_START} .. {RANGE_UNTIL}\n")
    f.write(f"Levels:     {LEVELS}  MainLevel: {MAIN_LEVEL}   Products: {PRODUCTS}\n")
    f.write(f"DB:         {DB_FILE}\n")
    f.write(f"Raw files:  {RAW_DIR}\n\n")
    f.write("Downloads:\n")
    f.write(dl_log.groupby(["tag", "status"]).size().to_string() + "\n\n")
    for prod, lev in TAGS:
        s = summary[summary.tag == f"{prod}{lev}"]
        f.write(f"{prod}{lev}: stations with data {(s.rows > 0).sum()} / {len(s)},  rows {s.rows.sum()}\n")
        f.write(f"   no data: {list(s.Site[s.rows == 0])}\n")
    if lev_cmp is not None:
        f.write("\nLevel 2.0 against Level 1.5 (rows in Range, fraction of 1.5 rows that are 2.0):\n")
        for prod in PRODUCTS:
            fr = lev_cmp[f"{prod}_frac_20_of_15"]
            f.write(f"   {prod}: total {lev_cmp[f'{prod}20'].sum()} / {lev_cmp[f'{prod}15'].sum()}"
                    f"  stations with 1.5 but no 2.0: {int(((lev_cmp[f'{prod}15'] > 0) & (lev_cmp[f'{prod}20'] == 0)).sum())}"
                    f"  median station fraction {fr.median():.3f}\n")
        with pd.option_context("display.width", 300, "display.max_columns", 40):
            f.write(lev_cmp.to_string() + "\n")
    if aod_sum is not None:
        f.write(f"\nChecks below are for AOD{MAIN_LEVEL} (MainLevel)\n")
        ok = aod_sum[aod_sum.rows > 0]
        ##  Targets.EXISTING_VARS asks DS_AOD_500, stations without 500 nm lose all rows
        no500 = ok[ok.frac_AOD_500 < 0.01]
        f.write(f"\nStations with AOD data but no 500 nm band ({len(no500)}):\n   {list(no500.index)}\n")
        f.write("   CHECK: Targets.EXISTING_VARS needs DS_AOD_500, these stations give no rows,\n"
                "   unless AOD 500 is interpolated from 440 / 675 with the Angstrom exponent.\n")
        moved = ok[(ok.max_dlat > 0.01) | (ok.max_dlon > 0.01)]
        f.write(f"\nStations where the file coordinates differ > 0.01° from the list ({len(moved)}):\n")
        if len(moved):
            f.write(moved[["max_dlat", "max_dlon"]].to_string() + "\n")
        f.write("\nValues outside physical ranges (kept in the table, counted here):\n")
        for c in ["n_AOD_negative", "n_AOD_gt_5", "n_AE_out_-0.5_3", "n_PW_gt_7cm"]:
            f.write(f"   {c:<18s} {int(ok[c].sum())}\n")
    ##  One block per product, only the columns of that product
    with pd.option_context("display.width", 300, "display.max_columns", 40):
        for prod, lev in TAGS:
            s = summary[summary.tag == f"{prod}{lev}"].dropna(axis = 1, how = "all")
            f.write(f"\nPer station, {prod}{lev}:\n")
            f.write(s.to_string(index = False) + "\n")
log(f"Report: {report_file}")


##  8. Overview plots  ---------------------------------------------------------
pfx = PLOTS_DIR / f"{SCRIPT_NAME}_{DATA_SCHEME}"

##  a. Daily counts, station x day: gaps and instrument changes are visible here
for tag, cnt in daily_cnt.items():
    if cnt.empty:
        continue
    ##  every day of the Range as a column, days without data at any station stay 0
    cnt = cnt.sort_index().reindex(columns = pd.date_range(FIRST_DAY, LAST_DAY, freq = "D"),
                                   fill_value = 0)
    fig, ax = plt.subplots(figsize = (12, max(4, 0.1 * len(cnt))))
    im = ax.imshow(cnt.values, aspect = "auto", interpolation = "none", cmap = "viridis",
                   extent = [matplotlib.dates.date2num(cnt.columns.min()),
                             matplotlib.dates.date2num(cnt.columns.max() + pd.Timedelta(days = 1)),
                             len(cnt) - 0.5, -0.5])
    ax.xaxis_date()
    ax.set_yticks(np.arange(len(cnt)))
    ax.set_yticklabels(cnt.index, fontsize = 4)
    fig.colorbar(im, ax = ax, label = "rows per day")
    ax.set_title(f"{tag} rows per station and day ({len(cnt)} stations)")
    fig.tight_layout()
    fig.savefig(f"{pfx}_{tag}_daily_counts.png", dpi = 150)
    plt.close(fig)

##  b. Rows per station, stations without data are listed in the report
fig, ax = plt.subplots(figsize = (12, 4))
for prod, lev in TAGS:
    s = summary[summary.tag == f"{prod}{lev}"].sort_values("Site")
    ax.plot(np.arange(len(s)), s.rows, "o-" if lev == 15 else "s--", ms = 3, label = f"{prod}{lev}")
ax.set_xticks(np.arange(len(s)))
ax.set_xticklabels(s.Site, rotation = 90, fontsize = 4)
ax.set_ylabel("rows in Range")
ax.set_yscale("symlog")
ax.legend()
ax.grid(alpha = 0.3)
fig.tight_layout()
fig.savefig(f"{pfx}_rows_per_station.png", dpi = 150)
plt.close(fig)

##  c. Distributions of the feature candidates, all stations
##  one figure per level with data
for tag in [f"AOD{lev}" for lev in LEVELS]:
    if tag not in plot_cols or plot_cols[tag].empty:
        continue
    pc = plot_cols[tag]
    fig, axs = plt.subplots(1, 3, figsize = (13, 4))
    for c in ["AOD_440nm", "AOD_500nm", "AOD_870nm"]:
        axs[0].hist(pc[c].dropna(), bins = np.linspace(0, 2, 81), histtype = "step", label = c)
    axs[0].set_yscale("log")
    axs[0].set_xlabel("AOD")
    axs[0].legend(fontsize = 7)
    axs[1].hist(pc["440-870_Angstrom_Exponent"].dropna(), bins = np.linspace(-0.5, 3, 71))
    axs[1].set_xlabel("AE 440-870")
    axs[2].hist(pc["Precipitable_Water(cm)"].dropna(), bins = 60)
    axs[2].set_xlabel("PW [cm]")
    fig.suptitle(f"{tag}, all stations, {len(pc)} rows")
    fig.tight_layout()
    fig.savefig(f"{pfx}_{tag}_distributions.png", dpi = 150)
    plt.close(fig)

##  one figure per level with data
for tag in [f"SDA{lev}" for lev in LEVELS]:
    if tag not in plot_cols or plot_cols[tag].empty:
        continue
    pc = plot_cols[tag]
    fig, axs = plt.subplots(1, 2, figsize = (10, 4))
    axs[0].hist(pc["Fine_Mode_AOD_500nm[tau_f]"].dropna(),   bins = np.linspace(0, 1.5, 61), histtype = "step", label = "fine")
    axs[0].hist(pc["Coarse_Mode_AOD_500nm[tau_c]"].dropna(), bins = np.linspace(0, 1.5, 61), histtype = "step", label = "coarse")
    axs[0].set_yscale("log")
    axs[0].set_xlabel("AOD 500 nm")
    axs[0].legend()
    axs[1].hist(pc["FineModeFraction_500nm[eta]"].dropna(), bins = np.linspace(0, 1, 51))
    axs[1].set_xlabel("FMF 500 nm")
    fig.suptitle(f"{tag}, all stations, {len(pc)} rows")
    fig.tight_layout()
    fig.savefig(f"{pfx}_{tag}_distributions.png", dpi = 150)
    plt.close(fig)

##  d. Map, stations coloured by the fraction of rows with AOD 500
if aod_sum is not None:
    ok = aod_sum.join(stations.set_index("Site")[["latitude", "longitude"]])
    fig, ax = plt.subplots(figsize = (11, 6))
    nod = ok[ok.rows == 0]
    ax.scatter(nod.longitude, nod.latitude, marker = "x", c = "tab:red", label = f"no AOD data ({len(nod)})")
    hav = ok[ok.rows > 0]
    sc = ax.scatter(hav.longitude, hav.latitude, c = hav.frac_AOD_500, s = 10 + 60 * hav.rows / hav.rows.max(),
                    cmap = "viridis", vmin = 0, vmax = 1, edgecolor = "k", linewidth = 0.3,
                    label = f"with data ({len(hav)}), size = rows")
    fig.colorbar(sc, ax = ax, label = "fraction of rows with AOD 500 nm")
    ax.set_xlabel("Longitude [°]")
    ax.set_ylabel("Latitude [°]")
    ax.legend(loc = "lower left", fontsize = 8)
    ax.grid(alpha = 0.3)
    ax.set_title(f"AOD{MAIN_LEVEL} stations (MainLevel), {DATA_SCHEME}")
    fig.tight_layout()
    fig.savefig(f"{pfx}_map_AOD{MAIN_LEVEL}_500.png", dpi = 150)
    plt.close(fig)

##  e. Level 2.0 rows against Level 1.5 rows per station
if lev_cmp is not None:
    fig, axs = plt.subplots(1, len(PRODUCTS), figsize = (5 * len(PRODUCTS), 4.5), squeeze = False)
    for ax, prod in zip(axs[0], PRODUCTS):
        ax.scatter(lev_cmp[f"{prod}15"], lev_cmp[f"{prod}20"], s = 10)
        mx = max(1, lev_cmp[f"{prod}15"].max())
        ax.plot([0, mx], [0, mx], "k--", lw = 1, label = "1:1")
        ax.set_xlabel(f"{prod}15 rows per station")
        ax.set_ylabel(f"{prod}20 rows per station")
        ax.legend()
        ax.grid(alpha = 0.3)
    fig.suptitle("Level 2.0 against Level 1.5, one point per station")
    fig.tight_layout()
    fig.savefig(f"{pfx}_levels_15_vs_20.png", dpi = 150)
    plt.close(fig)

log(f"Plots saved: {pfx}_*.png")


##  Final fail-safe: at least one station with every product of the MainLevel  -
for prod in PRODUCTS:
    if (summary[summary.tag == f"{prod}{MAIN_LEVEL}"].rows > 0).sum() == 0:
        stop(f"No station has {prod}{MAIN_LEVEL} rows in Range")

log(f"Done in {datetime.now() - TIC}")
