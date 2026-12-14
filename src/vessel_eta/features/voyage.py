"""Position, motion, leg and time-of-day features (DK v3.1 section 2)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import FeatureCfg
from ..util import KN_TO_KMH, hours

COLUMNS = [
    "dist_km",
    "sog",
    "sog_1h",
    "sog_3h",
    "sog_12h",
    "sog_max_3h",
    "closing_kmh",
    "hdg_off",
    "stopped",
    "stop_h",
    "status",
    "naive_h",
    "naive3_h",
    "leg_age_h",
    "prev_port",
    "hour",
    "dow",
]


def naive_hours(dist_km: pd.Series, sog: pd.Series, min_kn: float = 3.0) -> pd.Series:
    """Distance ÷ speed in hours, where the ship makes at least `min_kn` (else null)."""
    return pd.Series(np.where(sog >= min_kn, dist_km / (sog.clip(lower=0.1) * KN_TO_KMH), np.nan), index=dist_km.index)


def add(ds: pd.DataFrame, cfg: FeatureCfg, seeds: pd.DataFrame) -> pd.DataFrame:
    """Adds motion, leg and time columns. Needs the slot columns, dist_km, brg, leg_start, prev_port (rows sorted by id, ts)."""
    ds["hdg_off"] = ((ds.cog - ds.brg + 180) % 360 - 180).abs()
    g = ds.groupby("id", sort=False)
    lag = max(1, round(60 / cfg.slot_min))
    d1h, t1h = g.dist_km.shift(lag), g.ts.shift(lag)
    dt1 = hours(ds.ts - t1h)
    ds["closing_kmh"] = ((d1h - ds.dist_km) / dt1).where(dt1.between(0.75, 1.5)).clip(-60, 60)  # only over a real ~1 h gap
    ds["stop_h"] = np.where(ds.stopped, hours(ds.ts - ds.stop_from), 0.0)
    ds["naive_h"] = naive_hours(ds.dist_km, ds.sog)
    ds["naive3_h"] = naive_hours(ds.dist_km, ds.sog_3h)
    ds["leg_age_h"] = hours(ds.ts - ds.leg_start)
    t = ds.ts
    if cfg.local_solar_time:  # US notebook: hour of day at the port's longitude
        plon = ds.port.map(seeds.set_index("port").plon).astype(float)
        t = ds.ts + pd.to_timedelta(plon / 15, unit="h")
    ds["hour"] = t.dt.hour
    ds["dow"] = t.dt.day_of_week
    return ds
