"""NOAA Marine Cadastre AIS daily files → common schema.

Two layouts are handled, matched by column name rather than position:

* up to 2024: MMSI, BaseDateTime, LAT, LON, SOG, COG, Heading, VesselName, IMO, CallSign, VesselType, Status,
  Length, Width, Draft, Cargo, TransceiverClass; "not available" written as sentinels (heading 511, SOG 102.3, …).
* from 2025: renamed columns (lower case / snake case, latitude / longitude spelled out) and nulls instead of sentinels.
  The exact 2025 names could not be confirmed when this was written (NOAA's index returned 403 to automated reads),
  so names are matched through `ALIASES` after removing case and punctuation, and a swapped latitude / longitude pair
  is detected from the values. If a new file fails, add its column names to `ALIASES`.

Files may be .zip (one CSV inside), .csv, compressed CSV (.csv.gz, .csv.zst) or .parquet.
"""

from __future__ import annotations

import logging
import re
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as pacsv
import pyarrow.parquet as pq

from ..config import CleanCfg
from .clean import clean_frame

LOG = logging.getLogger(__name__)

# common column ← normalised source names (lower case, letters and digits only)
ALIASES: dict[str, set[str]] = {
    "mmsi": {"mmsi"},
    "ts": {"basedatetime", "datetime", "timestamp", "time", "basedatetimeutc"},
    "lat": {"lat", "latitude"},
    "lon": {"lon", "long", "longitude"},
    "sog": {"sog", "speedoverground"},
    "cog": {"cog", "courseoverground"},
    "heading": {"heading", "trueheading"},
    "name": {"vesselname", "name", "shipname"},
    "imo": {"imo", "imonumber"},
    "ship_type": {"vesseltype", "shiptype", "vesseltypecode"},
    "nav_status": {"status", "navstatus", "navigationalstatus"},
    "length": {"length"},
    "width": {"width", "beam"},
    "draught": {"draft", "draught"},
    "cls": {"transceiverclass", "transceiver", "class", "aisclass"},
}
NAV_WORDS = [
    ("using engine", 0),
    ("anchor", 1),
    ("not under command", 2),
    ("restricted", 3),
    ("constrained", 4),
    ("moored", 5),
    ("aground", 6),
    ("fishing", 7),
    ("sailing", 8),
]


def norm_name(c: str) -> str:
    return re.sub(r"[^a-z0-9]", "", c.lower())


def map_columns(cols: list[str]) -> dict[str, str]:
    """Source column → common column, for the columns we use."""
    out = {}
    for c in cols:
        n = norm_name(c)
        for k, al in ALIASES.items():
            if n in al and k not in out.values():
                out[c] = k
    missing = {"mmsi", "ts", "lat", "lon"} - set(out.values())
    if missing:
        raise ValueError(f"NOAA file: could not find columns {sorted(missing)} among {cols}; extend ALIASES in ingest/noaa.py")
    return out


def _read_table(src: Path) -> pa.Table:
    name = src.name.lower()
    if name.endswith(".parquet"):
        return pq.read_table(src)
    read_opts = pacsv.ReadOptions(block_size=1 << 26)
    conv = pacsv.ConvertOptions(strings_can_be_null=True)
    if name.endswith(".zip"):
        with zipfile.ZipFile(src) as z:
            member = max((i for i in z.infolist() if i.filename.lower().endswith(".csv")), key=lambda i: i.file_size)
            with z.open(member) as fh:
                return pacsv.read_csv(fh, read_options=read_opts, convert_options=conv)
    with pa.input_stream(str(src), compression="detect") as fh:
        return pacsv.read_csv(fh, read_options=read_opts, convert_options=conv)


def nav_code(s: pd.Series) -> pd.Series:
    """Navigational status as an AIS code; numbers pass through, text is mapped by keyword, unknown → 15."""
    num = pd.to_numeric(s, errors="coerce")
    if num.notna().any() or s.isna().all():
        return num.fillna(15).astype("float32")
    t = s.astype("string").str.lower()
    out = pd.Series(15.0, index=s.index, dtype="float32")
    for w, k in reversed(NAV_WORDS):
        out[t.str.contains(w, regex=False).fillna(False).astype(bool)] = k
    return out


def fix_swapped_latlon(d: pd.DataFrame) -> tuple[pd.DataFrame, bool]:
    """Swap latitude and longitude if the values say they are the wrong way round."""
    lat, lon = d.lat.abs(), d.lon.abs()
    if len(d) and (lat > 90).mean() > 0.01 and (lon > 90).mean() == 0:
        return d.assign(lat=d.lon, lon=d.lat), True
    return d, False


def read_raw(src: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Read one NOAA file into a pre-clean frame with the common column names."""
    t = _read_table(src)
    cmap = map_columns(t.column_names)
    d = t.select(list(cmap)).rename_columns([cmap[c] for c in cmap]).to_pandas()
    st: dict[str, Any] = {"rows_total": len(d), "columns": ",".join(t.column_names)}
    d["mmsi"] = d.mmsi.astype("string")
    ts = pd.to_datetime(d.ts, errors="coerce", utc=True, format="ISO8601")
    d["ts"] = ts.dt.tz_localize(None).astype("datetime64[us]")
    for c in ("lat", "lon", "sog", "cog", "heading", "length", "width", "draught"):
        d[c] = pd.to_numeric(d[c], errors="coerce") if c in d else np.nan
    d, swapped = fix_swapped_latlon(d)
    st["latlon_swapped"] = swapped
    if swapped:
        LOG.warning("%s: latitude and longitude look swapped; swapped them back", src.name)
    d["ship_type"] = pd.to_numeric(d.get("ship_type"), errors="coerce").fillna(0).astype("int16")
    d["nav_status"] = nav_code(d["nav_status"]) if "nav_status" in d else np.float32(15)
    for c in ("length", "width", "draught"):
        d[c] = d[c].where(d[c] > 0).astype("float32")
    for c in ("sog", "cog", "heading"):
        d[c] = d[c].astype("float32")
    for c in ("name", "imo", "cls"):
        if c not in d:
            d[c] = None
    d["destination"], d["eta_reported"] = None, pd.NaT
    return d, st


def ingest_file(src: Path, cfg: CleanCfg, tmp: Path | None = None) -> tuple[pd.DataFrame, dict[str, Any]]:
    """One NOAA day file → cleaned common-schema frame and its stats."""
    raw, st = read_raw(src)
    df, st2 = clean_frame(raw, cfg)
    return df, {**st, **st2}


def day_of(path: Path) -> str | None:
    """'AIS_2023_01_01.zip' → '2023-01-01'."""
    m = re.search(r"(\d{4})[_-](\d{2})[_-](\d{2})", path.name)
    return f"{m.group(1)}-{m.group(2)}-{m.group(3)}" if m else None
