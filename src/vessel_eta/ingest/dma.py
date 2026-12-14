"""Danish Maritime Authority daily CSV (aisdk-YYYY-MM-DD.zip) → common schema.

Column order and formats are those of DMA's `!_README_information_CSV_files.txt`:
Timestamp (31/12/2015 23:59:59), Type of mobile, MMSI, Latitude, Longitude, Navigational status (text), ROT, SOG, COG,
Heading, IMO, Callsign, Name, Ship type (text), Cargo type, Width, Length, Type of position fixing device, Draught,
Destination, ETA (same timestamp format), Data source type, Size A–D.
DuckDB reads the large CSV and keeps the wanted ship types first; the rest of the cleaning is ingest/clean.py.
"""

from __future__ import annotations

import shutil
import zipfile
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

from ..config import CleanCfg
from ..util import scalar
from .clean import clean_frame

COLS = [
    "timestamp",
    "mobile_type",
    "mmsi",
    "lat",
    "lon",
    "nav_status",
    "rot",
    "sog",
    "cog",
    "heading",
    "imo",
    "callsign",
    "name",
    "ship_type",
    "cargo_type",
    "width",
    "length",
    "pos_device",
    "draught",
    "destination",
    "eta",
    "source_type",
    "size_a",
    "size_b",
    "size_c",
    "size_d",
]
TS_FORMATS = ["%d/%m/%Y %H:%M:%S", "%d/%m/%Y %H:%M", "%Y-%m-%d %H:%M:%S"]
NAV_SQL = """CASE WHEN n LIKE '%using engine%' THEN 0 WHEN n LIKE '%anchor%' THEN 1 WHEN n LIKE '%not under command%' THEN 2
  WHEN n LIKE '%restricted%' THEN 3 WHEN n LIKE '%constrained%' THEN 4 WHEN n LIKE '%moored%' THEN 5 WHEN n LIKE '%aground%' THEN 6
  WHEN n LIKE '%fishing%' THEN 7 WHEN n LIKE '%sailing%' THEN 8 ELSE 15 END"""
# DMA writes the ship type as text; these are the AIS codes for each (only the kept ones matter)
SHIP_TYPE_CODES = {
    "Cargo": 70,
    "Tanker": 80,
    "Passenger": 60,
    "Fishing": 30,
    "Towing": 31,
    "Towing long/wide": 32,
    "Dredging": 33,
    "Diving": 34,
    "Military": 35,
    "Sailing": 36,
    "Pleasure": 37,
    "HSC": 40,
    "Pilot": 50,
    "SAR": 51,
    "Tug": 52,
    "Port tender": 53,
    "Anti-pollution": 54,
    "Law enforcement": 55,
    "Medical": 58,
    "Not party to conflict": 59,
    "WIG": 20,
    "Other": 90,
}


def parse_ts(s: pd.Series) -> pd.Series:
    """DMA timestamps (several formats seen) → datetime; unparsable → NaT."""
    s = s.astype("string").str.strip()
    out = pd.Series(pd.NaT, index=s.index, dtype="datetime64[us]")
    for f in TS_FORMATS:
        miss = out.isna()
        if not miss.any():
            break
        out[miss] = pd.to_datetime(s[miss], format=f, errors="coerce")
    return out


def _csv_from_zip(src: Path, tmp: Path) -> Path:
    with zipfile.ZipFile(src) as z:
        member = max((i for i in z.infolist() if i.filename.lower().endswith(".csv")), key=lambda i: i.file_size)
        return Path(z.extract(member, tmp))


def read_raw(src: Path, cfg: CleanCfg, tmp: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Read one DMA day (zip or csv) into a pre-clean frame, keeping only the configured ship types (and class A)."""
    tmp.mkdir(parents=True, exist_ok=True)
    csv = _csv_from_zip(src, tmp) if src.suffix.lower() == ".zip" else src
    try:
        con = duckdb.connect()
        con.execute(f"SET temp_directory='{tmp}/duck'")
        con.execute(f"""CREATE VIEW raw AS SELECT * FROM read_csv('{csv}', header=true, all_varchar=true, names={COLS},
                        delim=',', quote='"', ignore_errors=true, null_padding=true)""")
        codes = ", ".join(f"('{k}', {v})" for k, v in SHIP_TYPE_CODES.items())
        keep = ", ".join(str(int(c)) for c in cfg.keep_ship_types)
        cls_filter = "AND mobile_type = 'Class A'" if cfg.class_a_only else ""
        rows_total = scalar(con, "SELECT count(*) FROM raw")
        num = lambda c: f"TRY_CAST(replace(nullif(trim({c}), ''), ',', '.') AS DOUBLE)"  # noqa: E731
        txt = lambda c: f"nullif(trim({c}), '')"  # noqa: E731
        df = con.sql(f"""
            WITH t AS (SELECT * FROM (VALUES {codes}) v(st, code))
            SELECT trim(r.mmsi) AS mmsi, r.timestamp AS ts_raw, {num("lat")} AS lat, {num("lon")} AS lon,
                   {num("sog")}::FLOAT AS sog, {num("cog")}::FLOAT AS cog, {num("heading")}::FLOAT AS heading,
                   ({NAV_SQL.replace("n LIKE", "lower(coalesce(r.nav_status, '')) LIKE")})::FLOAT AS nav_status,
                   coalesce(t.code, 0)::SMALLINT AS ship_type, CASE WHEN r.mobile_type = 'Class A' THEN 'A' ELSE r.mobile_type END AS cls,
                   {num("length")}::FLOAT AS length, {num("width")}::FLOAT AS width, {num("draught")}::FLOAT AS draught,
                   nullif({txt("imo")}, 'Unknown') AS imo, {txt("name")} AS name, upper({txt("destination")}) AS destination,
                   {txt("eta")} AS eta_raw
            FROM raw r LEFT JOIN t ON t.st = r.ship_type
            WHERE coalesce(t.code, 0) IN ({keep}) {cls_filter}""").df()
        con.close()
    finally:
        if csv != src:
            shutil.rmtree(tmp, ignore_errors=True)
    df["ts"] = parse_ts(df.pop("ts_raw"))
    return df, {"rows_total": int(rows_total)}


def ingest_file(src: Path, cfg: CleanCfg, tmp: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """One DMA day file → cleaned common-schema frame and its stats."""
    raw, st = read_raw(src, cfg, tmp)
    df, st2 = clean_frame(raw, cfg, eta_parser=parse_ts)
    return df, {**st, **st2}


def day_of(path: Path) -> str | None:
    """'aisdk-2026-09-01.zip' → '2026-09-01' (None for monthly files)."""
    stem = path.name.split(".")[0]
    part = stem.replace("aisdk-", "").replace("aisdk_", "")
    return part if len(part) == 10 else None
