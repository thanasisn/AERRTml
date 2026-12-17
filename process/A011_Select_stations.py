#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
A011_Select_stations.py

Select the AERONET stations that drive the downloads (A012, A013).

Scientific logic, step by step
  1. Download the AERONET v3 extended site list (with first / last data dates
     and number of days per level).
     A dated raw copy is kept next to the output, so the selection can be
     reproduced and compared between runs.
  2. Parse the list. Columns are found by keyword, the script stops and prints
     the headers it found when one is missing.
  3. Apply the selection criteria of the profile, one at a time, and log how
     many stations each criterion removes:
       a. inside the spatial domain (Domain: North / South / West / East)
       b. elevation <= Stations.MaxElevation_m (high mountain sites see a
          different column and surface)
       c. the station data period overlaps the Range by at least
          Stations.MinOverlapDays
          NOTE: the overlap uses the first / last data dates of the list, it is
          the calendar span, NOT the number of days with data. Gaps are found
          later, Stations.MinInversions is applied after A013.
       d. not in Stations.Exclude
     Stations in Stations.Include are added even when a criterion drops them
     (explicit user choice), they are flagged in the output.
  4. Save a csv with every station of the list and its pass / fail flags,
     and the plots, before the fail-safes, so they can be reviewed when it stops.
  5. Fail-safes: stop when nothing is selected, or when the station-wise split
     (Models.Splits) cannot get Models.Splits.MinStationsPerSet stations in every
     set. The count can only shrink in later steps (MinInversions), so it is
     better to stop here.
  6. Save the selected stations (Stations.File, parquet) and a text report.

Usage
    python A011_Select_stations.py -p hpc_AER_RF_DS_2025
"""

##  Imports  -------------------------------------------------------------------
import argparse
import io
import sys
import urllib.request
from datetime import datetime
from pathlib import Path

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


def find_column(columns, keyword):
    """Return the one column whose name contains keyword (case insensitive)"""
    hits = [c for c in columns if keyword.lower() in c.lower()]
    if len(hits) != 1:
        stop(f"Expected one column with '{keyword}' in the station list, found {hits}\n"
             f"Headers found: {list(columns)}")
    return hits[0]


##  Read profile  --------------------------------------------------------------
parser = argparse.ArgumentParser(description = "Select AERONET stations for the downloads")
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
FORCE        = cnf["Mode"]["Force"]
DATA_SCHEME  = cnf["Mode"]["DataScheme"]
DOMAIN       = cnf["Domain"]
ST           = cnf["Stations"]
RANGE_START  = pd.Timestamp(cnf["Range"]["Start"])
RANGE_UNTIL  = pd.Timestamp(cnf["Range"]["Until"])
SPLITS       = cnf["Models"]["Splits"]
OUT_FILE     = Path(ST["File"])
OUT_DIR      = OUT_FILE.parent
PLOTS_DIR    = Path(cnf["LOGs"]["Plots"])
INCLUDE      = list(ST.get("Include") or [])
EXCLUDE      = list(ST.get("Exclude") or [])

##  Show the selection options, so the log documents the run
log(f"Domain {DOMAIN['Name']}: lat [{DOMAIN['South']}, {DOMAIN['North']}]  "
    f"lon [{DOMAIN['West']}, {DOMAIN['East']}]")
log(f"Range:          {RANGE_START} .. {RANGE_UNTIL}")
log(f"MinOverlapDays: {ST['MinOverlapDays']}")
log(f"MaxElevation_m: {ST['MaxElevation_m']}")
log(f"Include:        {INCLUDE}")
log(f"Exclude:        {EXCLUDE}")
log(f"Output:         {OUT_FILE}")

##  Sanity of the options
if RANGE_UNTIL <= RANGE_START:
    stop("Range.Until must be after Range.Start")
if DOMAIN["South"] >= DOMAIN["North"] or DOMAIN["West"] >= DOMAIN["East"]:
    stop("Domain limits are inverted (South >= North or West >= East)")
both = set(INCLUDE) & set(EXCLUDE)
if both:
    stop(f"Stations in both Include and Exclude: {sorted(both)}")

##  Skip when the output exists, unless Mode.Force
if OUT_FILE.exists() and not FORCE:
    log(f"Output exists and Mode.Force is no, nothing to do: {OUT_FILE}")
    sys.exit(0)

OUT_DIR.mkdir(parents = True, exist_ok = True)
PLOTS_DIR.mkdir(parents = True, exist_ok = True)


##  1. Download the master site list  ------------------------------------------
log(f"Download station list: {ST['ListURL']}")
try:
    with urllib.request.urlopen(ST["ListURL"], timeout = 120) as resp:
        raw_text = resp.read().decode("utf-8", errors = "replace")
except Exception as e:
    stop(f"Could not download the station list: {e}")

if len(raw_text.strip()) == 0:
    stop("The station list is empty")

##  Keep a dated raw copy, to reproduce / compare the selection later
raw_copy = OUT_DIR / f"{Path(ST['ListURL']).stem}_{datetime.now():%F}.txt"
raw_copy.write_text(raw_text)
log(f"Raw copy saved: {raw_copy}")


##  2. Parse the list  ---------------------------------------------------------
##  The extended AERONET list (aeronet_locations_extended_v3.txt) looks like:
##    AERONET_Database_Site_List,Date_Generated=dd-mm-yyyy
##    New_Site_ID,Name,Latitude(decimal_degrees),Longitude(decimal_degrees),Altitude(Meters),
##        Land_Use_type,Data_Start_date(dd-mm-yyyy),Data_End_Date(dd-mm-yyyy),
##        Number_of_days_L1,Number_of_days_L1.5,Number_of_days_L2,Number_of_days_Moon_L1.5
##  NOTE: this differs from the plain aeronet_locations_v3.txt (Site_Name, Elevation,
##  dd:mm:yyyy dates). We find the header as the first line that names both a
##  latitude and a longitude column, so an extra info line does not matter.
lines = raw_text.splitlines()
header_idx = [i for i, l in enumerate(lines)
              if "latitude" in l.lower() and "longitude" in l.lower()]
if len(header_idx) == 0:
    stop(f"No header line with 'Latitude' and 'Longitude'. First lines:\n" + "\n".join(lines[:5]))
log(f"Header at line {header_idx[0] + 1}: {lines[header_idx[0]]}")

stations = pd.read_csv(io.StringIO("\n".join(lines[header_idx[0]:])), dtype = str)
stations.columns = [c.strip() for c in stations.columns]
log(f"Stations in the list: {len(stations)}")

##  Find the columns we need by keyword, stop if not unique
##  "name" matches only "Name" (New_Site_ID is a code, we keep the name as Site,
##  it is what the AERONET downloads and Stations.Include / Exclude use)
c_site  = find_column(stations.columns, "name")
c_lon   = find_column(stations.columns, "longitude")
c_lat   = find_column(stations.columns, "latitude")
c_elev  = find_column(stations.columns, "altitude")
c_start = find_column(stations.columns, "start")
c_end   = find_column(stations.columns, "end_date")
c_dl2   = find_column(stations.columns, "number_of_days_l2")
log(f"Columns used: Site={c_site}  lon={c_lon}  lat={c_lat}  elev={c_elev}  "
    f"start={c_start}  end={c_end}  daysL2={c_dl2}")

##  Keep the columns we use with clear names and types
##  Dates in the extended list are dd-mm-yyyy
stations = pd.DataFrame({
    "Site":        stations[c_site].str.strip(),
    "longitude":   pd.to_numeric(stations[c_lon],  errors = "coerce"),
    "latitude":    pd.to_numeric(stations[c_lat],  errors = "coerce"),
    "elevation_m": pd.to_numeric(stations[c_elev], errors = "coerce").astype("float32"),
    "data_start":  pd.to_datetime(stations[c_start].str.strip(), format = "%d-%m-%Y", errors = "coerce"),
    "data_end":    pd.to_datetime(stations[c_end  ].str.strip(), format = "%d-%m-%Y", errors = "coerce"),
    "days_L2":     pd.to_numeric(stations[c_dl2],  errors = "coerce"),
})

##  Sites registered without any data: the list gives 01-01-1970 as start and end
##  and -999 days. These are not format errors, they are counted apart and set to
##  NaT so they get zero overlap (they fail ok_overlap below)
no_data = ((stations.data_start == pd.Timestamp("1970-01-01")) &
           (stations.data_end   == pd.Timestamp("1970-01-01")))
log(f"Sites with no data (01-01-1970 placeholder dates): {no_data.sum()}")
stations.loc[no_data, ["data_start", "data_end"]] = pd.NaT
stations.loc[stations.days_L2 < 0, "days_L2"] = np.nan

##  Checks on the parsed list
n_bad_coord = stations[["longitude", "latitude"]].isna().any(axis = 1).sum()
n_bad_date  = (stations[["data_start", "data_end"]].isna().any(axis = 1) & ~no_data).sum()
n_bad_elev  = stations["elevation_m"].isna().sum()
log(f"Rows with missing / bad coordinates: {n_bad_coord}")
log(f"Rows with missing / bad dates:       {n_bad_date}  (no-data sites not counted)")
log(f"Rows with missing elevation:         {n_bad_elev}")

##  A few bad rows are tolerated (they are dropped below), many means the format changed
if (n_bad_coord + n_bad_date) > 0.05 * len(stations):
    print(stations[stations.isna().any(axis = 1) & ~no_data].head(20).to_string())
    stop("More than 5% of the rows could not be parsed, check the list format")

out_of_range = ((stations.latitude.abs() > 90) | (stations.longitude.abs() > 180)).sum()
if out_of_range > 0:
    stop(f"{out_of_range} stations have coordinates outside the globe, check column order")

inverted = (stations.data_end < stations.data_start).sum()
if inverted > 0:
    log(f"WARNING: {inverted} stations have data_end before data_start, they will have no overlap")

##  Duplicate site names would break the station-wise split (GroupKey: Site)
dups = stations.Site[stations.Site.duplicated(keep = False)]
if len(dups) > 0:
    print(stations[stations.Site.isin(dups)].sort_values("Site").to_string())
    stop(f"Duplicate site names in the list: {sorted(dups.unique())}")

##  Include / Exclude names must exist, a typo should not pass silently
missing = sorted(set(INCLUDE + EXCLUDE) - set(stations.Site))
if missing:
    stop(f"Include / Exclude names not in the station list: {missing}")


##  3. Selection criteria  -----------------------------------------------------
##  Each criterion is a boolean column, so the csv shows why a station was dropped

##  a. inside the spatial domain (limits inclusive)
stations["in_domain"] = (
    stations.latitude .between(DOMAIN["South"], DOMAIN["North"]) &
    stations.longitude.between(DOMAIN["West"],  DOMAIN["East"])
)

##  b. elevation, missing elevation fails (we can not tell if it is a mountain site)
stations["ok_elevation"] = stations.elevation_m <= ST["MaxElevation_m"]

##  c. overlap of the station data period with the Range, in days
##     overlap = min(data_end, Until) - max(data_start, Start), negative means none
##     data_end is a date, +1 day to count the last day as a whole day
ov_start = stations.data_start.clip(lower = RANGE_START)
ov_end   = (stations.data_end + pd.Timedelta(days = 1)).clip(upper = RANGE_UNTIL)
stations["overlap_days"] = ((ov_end - ov_start).dt.total_seconds() / 86400).clip(lower = 0).fillna(0)
##  no-data sites have NaT dates, their overlap is 0
stations["ok_overlap"]   = stations.overlap_days >= ST["MinOverlapDays"]

##  d. user exclusion
stations["not_excluded"] = ~stations.Site.isin(EXCLUDE)

##  Combine: all criteria must pass, or the user included the station
stations["by_criteria"] = (stations.in_domain & stations.ok_elevation &
                           stations.ok_overlap & stations.not_excluded)
stations["by_include"]  = stations.Site.isin(INCLUDE)
stations["selected"]    = stations.by_criteria | stations.by_include

##  Log the cascade, how many stations survive each criterion in order
log("Selection cascade (stations left after each criterion):")
keep = pd.Series(True, index = stations.index)
cascade = []
for crit in ["in_domain", "ok_elevation", "ok_overlap", "not_excluded"]:
    before = keep.sum()
    keep   = keep & stations[crit]
    cascade.append((crit, before, keep.sum(), before - keep.sum()))
    log(f"   {crit:<14s} {before:5d} -> {keep.sum():5d}  (removed {before - keep.sum()})")

forced = stations[stations.by_include & ~stations.by_criteria]
log(f"Added by Include despite the criteria: {len(forced)} {list(forced.Site)}")
log(f"Selected stations: {stations.selected.sum()}")

##  Stations inside the domain that failed only on one criterion are useful
##  to review the thresholds
near = stations[stations.in_domain & ~stations.selected]
log(f"In domain but not selected: {len(near)}")
if len(near) > 0:
    print(near[["Site", "latitude", "longitude", "elevation_m",
                "data_start", "data_end", "overlap_days", "days_L2",
                "ok_elevation", "ok_overlap", "not_excluded"]]
          .sort_values("overlap_days", ascending = False).head(40).to_string(index = False))

selected = (stations[stations.selected]
            .sort_values("Site")
            .reset_index(drop = True))


##  4. Inspection outputs, saved before the fail-safes  ----------------------
##  So the flags and plots are there to review even when a fail-safe stops the run

##  Every station with its flags, to review why a station was dropped
flags_file = OUT_DIR / f"{OUT_FILE.stem}_all_flags.csv"
stations.sort_values("Site").to_csv(flags_file, index = False)
log(f"Saved all stations with flags: {flags_file}")

##  Plots
##  Plot file names start with the script and data scheme
pfx = PLOTS_DIR / f"{SCRIPT_NAME}_{DATA_SCHEME}"

##  a. Map: all stations, the domain box and the selected stations
##     colour of the selected = overlap days with the Range
fig, ax = plt.subplots(figsize = (11, 6))
ax.scatter(stations.longitude, stations.latitude, s = 4, c = "lightgrey",
           label = f"all list ({len(stations)})")
dropped_in = stations[stations.in_domain & ~stations.selected]
ax.scatter(dropped_in.longitude, dropped_in.latitude, s = 12, marker = "x", c = "tab:red",
           label = f"in domain, dropped ({len(dropped_in)})")
sc = ax.scatter(selected.longitude, selected.latitude, s = 18, c = selected.overlap_days,
                cmap = "viridis", edgecolor = "k", linewidth = 0.3,
                label = f"selected ({len(selected)})")
ax.add_patch(plt.Rectangle((DOMAIN["West"], DOMAIN["South"]),
                           DOMAIN["East"]  - DOMAIN["West"],
                           DOMAIN["North"] - DOMAIN["South"],
                           fill = False, ec = "k", lw = 1, ls = "--"))
fig.colorbar(sc, ax = ax, label = "overlap with Range [days]")
pad = 10
ax.set_xlim(DOMAIN["West"] - pad, DOMAIN["East"] + pad)
ax.set_ylim(DOMAIN["South"] - pad, DOMAIN["North"] + pad)
ax.set_xlabel("Longitude [°]")
ax.set_ylabel("Latitude [°]")
ax.set_title(f"AERONET stations, domain {DOMAIN['Name']}, {DATA_SCHEME}")
ax.legend(loc = "lower left", fontsize = 8)
ax.grid(alpha = 0.3)
fig.tight_layout()
fig.savefig(f"{pfx}_map.png", dpi = 150)
plt.close(fig)

##  b. Overlap days and elevation of the stations in the domain, with thresholds
in_dom = stations[stations.in_domain]
fig, axs = plt.subplots(1, 2, figsize = (11, 4))
axs[0].hist(in_dom.overlap_days, bins = 40, color = "tab:blue")
axs[0].axvline(ST["MinOverlapDays"], c = "r", ls = "--", label = "MinOverlapDays")
axs[0].set_xlabel("overlap with Range [days]")
axs[0].set_ylabel("stations in domain")
axs[0].legend()
axs[1].hist(in_dom.elevation_m.dropna(), bins = 40, color = "tab:brown")
axs[1].axvline(ST["MaxElevation_m"], c = "r", ls = "--", label = "MaxElevation_m")
axs[1].set_xlabel("elevation [m]")
axs[1].legend()
fig.suptitle(f"Stations in domain {DOMAIN['Name']} ({len(in_dom)})")
fig.tight_layout()
fig.savefig(f"{pfx}_thresholds.png", dpi = 150)
plt.close(fig)

##  c. Data period of each selected station against the Range
fig, ax = plt.subplots(figsize = (9, max(4, 0.12 * len(selected))))
yy = np.arange(len(selected))
ax.hlines(yy, selected.data_start, selected.data_end, color = "tab:blue", lw = 1.5)
ax.axvspan(RANGE_START, RANGE_UNTIL, color = "orange", alpha = 0.2, label = "Range")
ax.set_yticks(yy)
ax.set_yticklabels(selected.Site, fontsize = 5)
ax.set_xlim(RANGE_START - pd.Timedelta(days = 365 * 3), RANGE_UNTIL + pd.Timedelta(days = 90))
ax.set_title("Data period of the selected stations (first / last data date)")
ax.legend(loc = "lower left")
fig.tight_layout()
fig.savefig(f"{pfx}_periods.png", dpi = 150)
plt.close(fig)

log(f"Plots saved: {pfx}_*.png")

##  5. Fail-safes  -------------------------------------------------------------
if len(selected) == 0:
    stop("No station selected, check Domain, Range and Stations options")

##  The station-wise split needs MinStationsPerSet in each of Train / Valid / Test
##  Expected stations in the smallest set = N * smallest percentage
##  This is an upper bound, A013 (MinInversions) will remove more stations
if SPLITS["Method"] == "station":
    min_pct   = min(SPLITS["Train"], SPLITS["Valid"], SPLITS["Test"])
    smallest  = int(np.floor(len(selected) * min_pct / 100))
    needed_n  = int(np.ceil(SPLITS["MinStationsPerSet"] * 100 / min_pct))
    log(f"Station split check: {len(selected)} stations -> smallest set ~{smallest} "
        f"(need {SPLITS['MinStationsPerSet']}, i.e. at least {needed_n} stations)")
    if smallest < SPLITS["MinStationsPerSet"]:
        stop(f"Too few stations for a station-wise split: {len(selected)} < {needed_n}. "
             f"Widen Domain / lower MinOverlapDays, or change Models.Splits")


##  6. Save outputs  -----------------------------------------------------------
##  Selected stations, this file drives A012 / A013
selected.insert(0, "Data_Scheme", DATA_SCHEME)
selected["included_by_user"] = selected.by_include & ~selected.by_criteria
selected = selected[["Data_Scheme", "Site", "latitude", "longitude", "elevation_m",
                     "data_start", "data_end", "overlap_days", "days_L2", "included_by_user"]]
selected.to_parquet(OUT_FILE, index = False)
log(f"Saved selected stations: {OUT_FILE}")

##  Read back check, the saved file must match what we selected
check = pd.read_parquet(OUT_FILE)
if len(check) != len(selected) or check.Site.duplicated().any():
    stop("Read back of the saved parquet does not match the selection")

##  Text report
report_file = OUT_DIR / f"{OUT_FILE.stem}_report.txt"
with open(report_file, "w") as f:
    f.write(f"{SCRIPT_NAME}  {datetime.now():%F %T}\n")
    f.write(f"Profile:      {profile_file}\n")
    f.write(f"DataScheme:   {DATA_SCHEME}\n")
    f.write(f"Station list: {ST['ListURL']}  (raw copy: {raw_copy.name})\n")
    f.write(f"Range:        {RANGE_START} .. {RANGE_UNTIL}\n")
    f.write(f"Domain:       {DOMAIN}\n\n")
    f.write(f"Stations in the list: {len(stations)}\n")
    f.write("Selection cascade:\n")
    for crit, before, after, removed in cascade:
        f.write(f"   {crit:<14s} {before:5d} -> {after:5d}  (removed {removed})\n")
    f.write(f"Added by Include: {list(forced.Site)}\n")
    f.write(f"Selected: {len(selected)}\n\n")
    f.write("Selected stations summary:\n")
    f.write(selected[["latitude", "longitude", "elevation_m", "overlap_days"]]
            .describe().to_string() + "\n\n")
    f.write(selected.to_string(index = False) + "\n")
log(f"Saved report: {report_file}")


log(f"END in {(datetime.now() - TIC).total_seconds():.1f} s")
