"""The common position schema every source adapter writes.

One row per position report. Times are UTC, stored timezone-naive at microsecond precision.
`destination` and `eta_reported` are optional: sources without them (NOAA) leave them null,
and every crew-ETA feature downstream is then switched off.

nav_status follows the AIS codes (0 under way using engine, 1 at anchor, 5 moored, …, 15 undefined).
ship_type is the AIS ship-type code (70–79 cargo, 80–89 tanker; NOAA also uses 1004, 1016 cargo and 1024 tanker).
"""

from __future__ import annotations

import pandas as pd
import pyarrow as pa

SCHEMA = pa.schema(
    [
        ("mmsi", pa.int64()),
        ("ts", pa.timestamp("us")),
        ("lat", pa.float64()),
        ("lon", pa.float64()),
        ("sog", pa.float32()),
        ("cog", pa.float32()),
        ("heading", pa.float32()),
        ("nav_status", pa.float32()),
        ("ship_type", pa.int16()),
        ("length", pa.float32()),
        ("width", pa.float32()),
        ("draught", pa.float32()),
        ("imo", pa.string()),
        ("name", pa.string()),
        ("destination", pa.string()),
        ("eta_reported", pa.timestamp("us")),
        ("h3_7", pa.uint64()),
        ("h3_6", pa.uint64()),
    ]
)
COLUMNS = SCHEMA.names
OPTIONAL = ("destination", "eta_reported")
TANKER_CODES = set(range(80, 90)) | {1024}


def to_table(df: pd.DataFrame) -> pa.Table:
    """Cast a cleaned frame to the common schema (missing optional columns become null)."""
    df = df.copy()
    for c in OPTIONAL:
        if c not in df:
            df[c] = None
    missing = [c for c in COLUMNS if c not in df]
    if missing:
        raise ValueError(f"frame is missing columns {missing}")
    df = df[COLUMNS]
    for c in ("ts", "eta_reported"):
        df[c] = pd.to_datetime(df[c]).astype("datetime64[us]")
    for c in ("imo", "name", "destination"):
        df[c] = df[c].astype(object).where(df[c].notna(), None)
    return pa.Table.from_pandas(df, schema=SCHEMA, preserve_index=False)


def validate(df: pd.DataFrame) -> list[str]:
    """Problems with a frame in the common schema (empty list = fine)."""
    errs = []
    missing = [c for c in COLUMNS if c not in df]
    if missing:
        errs.append(f"missing columns {missing}")
        return errs
    if df.mmsi.isna().any():
        errs.append("null mmsi")
    if df.ts.isna().any():
        errs.append("null ts")
    if not df.lat.between(-90, 90).all() or not df.lon.between(-180, 180).all():
        errs.append("position out of range")
    if ((df.lat == 0) & (df.lon == 0)).any():
        errs.append("0/0 position")
    if (df.sog >= 102.2).any():
        errs.append("sog sentinel")
    if df.duplicated(["mmsi", "ts"]).any():
        errs.append("duplicate (mmsi, ts)")
    return errs


def is_tanker(ship_type: pd.Series) -> pd.Series:
    """1.0 for tanker codes, else 0.0."""
    return ship_type.isin(TANKER_CODES).astype(float)


def empty_frame() -> pd.DataFrame:
    return SCHEMA.empty_table().to_pandas()


__all__ = ["SCHEMA", "COLUMNS", "OPTIONAL", "to_table", "validate", "is_tanker", "empty_frame"]
