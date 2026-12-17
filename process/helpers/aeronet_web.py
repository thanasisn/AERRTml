#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
helpers/aeronet_web.py

Small functions shared by A012_Get_AERONET_DirectSun.py and
A013_Get_AERONET_Inversions.py, so the two downloads request, store and read
the AERONET v3 web service in exactly the same way.

AERONET v3 web service (checked 2026-12-17)
    Direct sun : https://aeronet.gsfc.nasa.gov/cgi-bin/print_web_data_v3
                 flag <PRODUCT><LEVEL>=1, e.g. AOD15=1, SDA15=1
    Inversions : https://aeronet.gsfc.nasa.gov/cgi-bin/print_web_data_inv_v3
                 product=FRC (or ALL, SSA, ...) and flag <SCAN><LEVEL>=1, e.g. ALM15=1, HYB15=1
    Common     : site, year/month/day .. year2/month2/day2 (both days INCLUDED),
                 AVG=10 (all points), if_no_html=1 (plain text)

Format of the reply (plain text, comma separated)
    a few info lines (title, version, level, PI contact, ...)
    the header line, starts with "AERONET_Site,"
    the data rows
    When there is no data (or the site name is unknown) the reply has only the
    info lines and the header, it is NOT an error of the service.
"""

import gzip
import io
import time
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd


def build_url(service_url, site, first_day, last_day, flags):
    """
    Request URL for one site and one product.
    first_day, last_day: pd.Timestamp, both days are included by the service
    flags: dict of extra parameters, e.g. {"AOD15": 1} or {"product": "FRC", "ALM15": 1}
    """
    params = {
        "site":       site,
        "year":       first_day.year,
        "month":      first_day.month,
        "day":        first_day.day,
        "year2":      last_day.year,
        "month2":     last_day.month,
        "day2":       last_day.day,
        **flags,
        "if_no_html": 1,
    }
    return f"{service_url}?{urllib.parse.urlencode(params)}"


def fetch_to_file(url, out_file, timeout = 300, retries = 3, pause = 1):
    """
    Download url into out_file.
    The text goes first to a .part file and is renamed at the end, so a job
    killed in the middle (Slurm time limit) never leaves a half file that a
    rerun would take as done.
    Network errors are retried with a growing wait, after the last try the
    error is raised to the caller (the caller records it, it does not stop).
    Returns the number of bytes written.
    """
    tmp_file = out_file.with_suffix(out_file.suffix + ".part")
    for attempt in range(1, retries + 1):
        try:
            with urllib.request.urlopen(url, timeout = timeout) as resp:
                raw = resp.read()
            text = raw.decode("utf-8", errors = "replace")
            ##  An html page means a service error page, not data
            if "<html" in text[:2000].lower():
                raise RuntimeError("the service returned an html page, not data")
            ##  .gz files are compressed, the AOD text of one station-year is ~20 MB
            if out_file.suffix == ".gz":
                tmp_file.write_bytes(gzip.compress(raw))
            else:
                tmp_file.write_bytes(raw)
            tmp_file.rename(out_file)
            time.sleep(pause)
            return len(raw)
        except Exception as e:
            if attempt == retries:
                raise
            time.sleep(pause * 10 * attempt)


def read_raw(raw_file):
    """Text of a raw file, .gz files are decompressed"""
    if raw_file.suffix == ".gz":
        return gzip.decompress(raw_file.read_bytes()).decode("utf-8", errors = "replace")
    return raw_file.read_text(errors = "replace")


def read_aeronet_text(text):
    """
    Split an AERONET reply in (info_lines, DataFrame of strings).
    The header is the first line that starts with "AERONET_Site,".
    Returns (info, None) when there is no header line (unknown format),
    and an empty DataFrame when the reply has the header but no rows (no data).
    All values are kept as strings here, the caller converts them.
    """
    lines  = text.splitlines()
    hdr_ix = [i for i, l in enumerate(lines) if l.startswith("AERONET_Site,")]
    if len(hdr_ix) == 0:
        return lines[:10], None
    info = lines[:hdr_ix[0]]
    body = "\n".join(l for l in lines[hdr_ix[0]:] if l.strip())
    ##  dtype str: nothing is guessed by pandas, the conversion is explicit later
    ##  mangle of duplicate names: "AOD_Empty", "AOD_Empty.1", ... (dropped later)
    df = pd.read_csv(io.StringIO(body), dtype = str, keep_default_na = False)
    df.columns = [c.strip() for c in df.columns]
    return info, df


def aeronet_time(df):
    """
    UTC time of each row from the date (dd:mm:yyyy) and time (hh:mm:ss) columns.
    Column names differ between products:
        AOD, inversions : Date(dd:mm:yyyy), Time(hh:mm:ss)
        SDA             : Date_(dd:mm:yyyy), Time_(hh:mm:ss)
    The "Last_Processing_Date" columns are excluded.
    Returns (time Series, [date column, time column])
    """
    c_date = [c for c in df.columns if "dd:mm:yyyy" in c and "last" not in c.lower()]
    c_time = [c for c in df.columns if "hh:mm:ss"   in c and "last" not in c.lower()]
    if len(c_date) != 1 or len(c_time) != 1:
        raise ValueError(f"Can not find one date and one time column: {c_date} {c_time}")
    tt = pd.to_datetime(df[c_date[0]].str.strip() + " " + df[c_time[0]].str.strip(),
                        format = "%d:%m:%Y %H:%M:%S", errors = "coerce")
    return tt, [c_date[0], c_time[0]]


def split_column_types(df):
    """
    Decide for each column if it is numeric or text.
    A column is numeric when every non empty value converts to a number.
    Done once on the first file of a product, the result is applied to all
    stations, so every station goes to the same table schema.
    """
    numeric, text = [], []
    for c in df.columns:
        vals = df[c].str.strip()
        vals = vals[vals != ""]
        if len(vals) > 0 and pd.to_numeric(vals, errors = "coerce").notna().all():
            numeric.append(c)
        else:
            text.append(c)
    return numeric, text


def to_typed(df, numeric_cols, text_cols, fill_value):
    """
    Convert the string table to the fixed types.
    Numeric: float64, the AERONET fill value (-999) becomes NaN.
    Text: stripped strings.
    Returns (typed DataFrame, number of values that could not be converted).
    The count must be 0, else the format of this file differs from the first one.
    """
    out = {}
    n_bad = 0
    for c in numeric_cols:
        raw  = df[c].str.strip()
        vals = pd.to_numeric(raw, errors = "coerce")
        n_bad += int(((raw != "") & vals.isna()).sum())
        vals  = vals.mask(np.isclose(vals, fill_value))
        out[c] = vals.astype("float64")
    for c in text_cols:
        out[c] = df[c].str.strip()
    return pd.DataFrame(out, index = df.index), n_bad
