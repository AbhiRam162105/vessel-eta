"""The crew-reported ETA and destination: matching destinations to ports, cleaning the ETA, and its features.

Only the value known at the moment is used: the slot table carries the latest ETA and destination sent at or before
each position (moments.py), and "valid" means it points between 1 h before and 30 days after the moment and the
destination maps to the port being predicted (DK v3.1). Sources without these fields get null columns and the
features are left out of the model.
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd

from ..config import FeatureCfg
from ..util import hours

COLUMNS = ["eta_lead_h", "eta_valid", "dest_kind", "eta_age_h", "dest_age_h", "eta_chg_24h", "eta_on_hour", "rep_minus_naive", "rep_h"]
HISTORY = ["ship_rep_bias", "port_rep_bias_7d"]


def norm(s: Any) -> str | None:
    """Destination text as crews write it → upper case, Nordic letters spelled out, punctuation → spaces."""
    if not isinstance(s, str):
        return None
    s = s.upper().replace("Æ", "AE").replace("Ø", "O").replace("Å", "AA").replace("Ö", "O").replace("Ä", "A").replace("Ü", "U")
    s = s.split(">")[-1]
    return re.sub(r"[^A-Z0-9 ]", " ", s).strip() or None


def to_port(s: str | None, aliases: dict[str, list[str]]) -> str | None:
    """Normalised destination → our port name, or None (DK rule: a whole word, the whole text, or a 5-letter LOCODE prefix)."""
    if not isinstance(s, str):
        return None
    toks, compact = s.split(), s.replace(" ", "")
    for port, al in aliases.items():
        for a in al:
            if a in toks or compact == a or (len(a) == 5 and a[:2] in ("DK", "SE", "DE") and compact.startswith(a)):
                return port
    return None


def dest_map(destinations: pd.Series, aliases: dict[str, list[str]]) -> pd.DataFrame:
    """Distinct raw destination → port (null when it names none of ours)."""
    d = pd.DataFrame({"destination": pd.unique(destinations.dropna())})
    d["port"] = [to_port(norm(x), aliases) for x in d.destination]
    return d


def parse_mmddhhmm(code: pd.Series, ref: pd.Series) -> pd.Series:
    """Raw AIS ETA 'MMDDHHMM' (no year) → timestamp, choosing the year so the ETA lies near the report time `ref`.

    AIS "not available" parts (month 0, day 0, hour 24, minute 60) give NaT. The year is the report's year, moved forward
    one year if that ETA would be more than 60 days in the past (a December report for a January arrival), or back one
    year if it would be more than 300 days ahead. DMA already sends full dates, so this is for raw AIS sources.
    """
    s = code.astype("string").str.strip().str.zfill(8)
    ok = s.str.fullmatch(r"\d{8}").fillna(False).astype(bool)
    mo = pd.to_numeric(s.str[0:2], errors="coerce").astype(float)
    dd = pd.to_numeric(s.str[2:4], errors="coerce").astype(float)
    hh = pd.to_numeric(s.str[4:6], errors="coerce").astype(float)
    mi = pd.to_numeric(s.str[6:8], errors="coerce").astype(float)
    ok &= mo.between(1, 12) & dd.between(1, 31) & hh.between(0, 23) & mi.between(0, 59)
    ref = pd.to_datetime(ref)
    out = pd.Series(pd.NaT, index=code.index, dtype="datetime64[us]")
    for shift in (0, 1, -1):
        y = ref.dt.year + shift
        cand = pd.to_datetime(pd.DataFrame({"year": y, "month": mo, "day": dd, "hour": hh, "minute": mi}).where(ok), errors="coerce")
        lead = hours(cand - ref)
        good = cand.notna() & out.isna()
        if shift == 0:
            good &= lead.between(-60 * 24, 300 * 24)
        elif shift == 1:
            good &= lead.between(-60 * 24, 366 * 24)
        out[good] = cand[good]
    return out


def add(ds: pd.DataFrame, cfg: FeatureCfg) -> pd.DataFrame:
    """Reported-ETA columns of v3.1 (needs eta, eta_set_at, dest_set_at, destination, dest_port, port, naive_h)."""
    ds["eta_lead_h"] = hours(ds.eta - ds.ts)
    ds["eta_valid"] = ds.eta_lead_h.between(cfg.eta_min_h, cfg.eta_max_d * 24)
    ds["dest_ok"] = (ds.dest_port == ds.port).fillna(False).astype(bool)
    ds["dest_kind"] = np.select([ds.dest_ok, ds.dest_port.notna(), ds.destination.isna()], [0, 1, 3], 2)
    ds["eta_age_h"] = hours(ds.ts - ds.eta_set_at)
    ds["dest_age_h"] = hours(ds.ts - ds.dest_set_at)
    ds["eta_on_hour"] = (ds.eta.dt.minute == 0).astype(float).where(ds.eta.notna())
    ds["rep_h"] = ds.eta_lead_h.where(ds.eta_valid & ds.dest_ok).clip(lower=0)
    ds["rep_minus_naive"] = ds.eta_lead_h.where(ds.eta_valid) - ds.naive_h
    return ds
