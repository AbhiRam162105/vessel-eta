"""Row cleaning shared by every source adapter.

Input: a frame with the common columns, plus `cls` (transceiver class) and optionally `eta_raw`
(the ETA text as sent, parsed after carrying it forward, as in the DMA notebook). Steps, in order:

1. drop rows with a bad MMSI, the wrong ship type or transceiver class, no time, or an impossible position
2. turn AIS "not available" values into nulls (SOG ≥ 102.2, COG ≥ 360, heading ≥ 360)
3. within the file, carry draught / destination / ETA forward and take each ship's static fields (DMA sends them in separate messages)
4. thin to one position per ship per `thin_sec`
5. drop duplicate (mmsi, ts) and single-position spikes faster than `jump_kn`
6. drop ships shorter than `min_length_m`
7. add H3 cells (res 7 for ports, res 6 for sea lanes)
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
from h3.api import basic_int as h3i

from ..config import CleanCfg
from ..util import KN_TO_KMH, hav_km

PORT_RES, SEA_RES = 7, 6


def filter_rows(d: pd.DataFrame, cfg: CleanCfg, stats: dict[str, Any]) -> pd.DataFrame:
    """Step 1: keep rows with a valid MMSI, a kept ship type and class, a time and a possible position."""
    n0 = len(d)
    mm = d.mmsi.astype("string").str.strip()
    ok = mm.str.fullmatch(rf"[0-9]{{{cfg.mmsi_digits}}}").fillna(False).astype(bool)
    stats["bad_mmsi"] = int((~ok).sum())
    d = d[ok].copy()
    d["mmsi"] = mm[ok].astype("int64")
    keep = d.ship_type.isin(cfg.keep_ship_types)
    if cfg.class_a_only and "cls" in d:
        keep &= d.cls.astype("string").str.upper().isin(["A", "CLASS A"]).fillna(False).astype(bool)
    stats["other_ship_or_class"] = int((~keep).sum())
    d = d[keep]
    pos = d.ts.notna() & d.lat.between(-90, 90) & d.lon.between(-180, 180) & ~((d.lat == 0) & (d.lon == 0))
    stats["bad_time_or_position"] = int((~pos).sum())
    d = d[pos]
    stats["rows_after_filters"] = len(d)
    stats["rows_in"] = n0
    return d


def null_sentinels(d: pd.DataFrame) -> pd.DataFrame:
    """Step 2: AIS 'not available' codes become nulls."""
    d = d.copy()
    d["sog"] = d.sog.where(d.sog < 102.2)
    d["cog"] = d.cog.where(d.cog < 360)
    d["heading"] = d.heading.where(d.heading < 360)
    return d


def carry_forward(d: pd.DataFrame, eta_parser: Callable[[pd.Series], pd.Series] | None = None) -> pd.DataFrame:
    """Step 3: per ship, static fields = the file's maximum; draught, destination and ETA carried forward in time."""
    d = d.sort_values(["mmsi", "ts"], kind="stable").copy()
    g = d.groupby("mmsi", sort=False)
    for c in ("name", "imo", "length", "width"):
        d[c] = g[c].transform("max")
    eta_col = "eta_raw" if "eta_raw" in d else "eta_reported"
    for c in ("draught", "destination", eta_col):
        if c in d:
            d[c] = g[c].ffill()
    if eta_col == "eta_raw":
        d["eta_reported"] = eta_parser(d.eta_raw) if eta_parser else pd.NaT
    return d


def thin(d: pd.DataFrame, sec: int | None) -> pd.DataFrame:
    """Step 4: first position of each ship in each `sec`-second bucket."""
    if not sec:
        return d
    d = d.sort_values(["mmsi", "ts"], kind="stable")
    b = d.ts.dt.floor(f"{sec}s")
    return d[~pd.DataFrame({"m": d.mmsi, "b": b}).duplicated()]


def drop_duplicates_and_spikes(d: pd.DataFrame, cfg: CleanCfg, stats: dict[str, Any]) -> pd.DataFrame:
    """Step 5: exact duplicates, and positions that jump away and straight back faster than `jump_kn`."""
    d = d.sort_values(["mmsi", "ts"], kind="stable")
    dup = d.duplicated(["mmsi", "ts"])
    stats["duplicates"] = int(dup.sum())
    d = d[~dup].reset_index(drop=True)
    if not cfg.drop_spikes or len(d) < 3:
        stats["spikes"] = 0
        return d
    same = d.mmsi.eq(d.mmsi.shift())
    km = hav_km(d.lat.shift(), d.lon.shift(), d.lat, d.lon)
    hrs = d.ts.diff().dt.total_seconds() / 3600
    with np.errstate(divide="ignore", invalid="ignore"):
        jump_in = same & (km > 1) & (km / KN_TO_KMH / hrs > cfg.jump_kn)
    jump_out = jump_in.shift(-1, fill_value=False) & d.mmsi.eq(d.mmsi.shift(-1))
    spike = jump_in & jump_out
    stats["spikes"] = int(spike.sum())
    return d[~spike].reset_index(drop=True)


def add_cells(d: pd.DataFrame) -> pd.DataFrame:
    """Step 7: H3 res-7 and res-6 cells of every position."""
    d = d.copy()
    c7 = np.fromiter(
        (h3i.latlng_to_cell(a, b, PORT_RES) for a, b in zip(d.lat.to_numpy(), d.lon.to_numpy(), strict=True)), np.uint64, len(d)
    )
    parents = {int(c): h3i.cell_to_parent(int(c), SEA_RES) for c in pd.unique(c7)}
    d["h3_7"] = c7
    d["h3_6"] = np.fromiter((parents[int(c)] for c in c7), np.uint64, len(d))
    return d


def clean_frame(
    d: pd.DataFrame, cfg: CleanCfg, eta_parser: Callable[[pd.Series], pd.Series] | None = None
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run steps 1–7; returns the cleaned frame and row counts for the manifest."""
    stats: dict[str, Any] = {}
    d = filter_rows(d, cfg, stats)
    d = null_sentinels(d)
    if cfg.carry_forward:
        d = carry_forward(d, eta_parser)
    elif "eta_raw" in d:
        d = d.assign(eta_reported=eta_parser(d.eta_raw) if eta_parser else pd.NaT)
    d = thin(d, cfg.thin_sec)
    d = drop_duplicates_and_spikes(d, cfg, stats)
    if cfg.min_length_m:
        small = ~(d.length >= cfg.min_length_m)
        stats["small"] = int(small.sum())
        d = d[~small]
    d = add_cells(d)
    stats["rows_kept"] = len(d)
    stats["vessels"] = int(d.mmsi.nunique())
    return d.reset_index(drop=True), stats
