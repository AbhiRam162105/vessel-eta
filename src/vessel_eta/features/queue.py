"""Port traffic and queue features (DK v3.1 sections 2 and 7).

* now, from the slot table: ships waiting outside the port, ships stopped in it, this ship's place in the queue and how long its
  current wait has lasted (gaps up to 1 h are the same wait);
* recent history, from arrivals and calls already known at the moment (features/_history.py): arrivals in the last 24 h / 7 days,
  the mean wait and share waiting, the port's recent reported-ETA error, departures and berthings in the last few hours,
  and the typical wait of ships that waited.
"""

from __future__ import annotations

from dataclasses import dataclass

import duckdb
import numpy as np
import pandas as pd

from ..config import FeatureCfg
from ..util import to_us
from ._history import past

NOW = ["q_wait_now", "q_berth_now", "q_ahead", "wait_ep_h"]
HISTORY = [
    "port_arr_24h",
    "port_arr_7d",
    "port_wait_7d",
    "port_share_wait_7d",
    "port_waiter_wait_7d",
    "wait_ratio",
    "port_dep_3h",
    "port_dep_6h",
    "port_berth_6h",
]


@dataclass
class History:
    """Events known to the features: `arrivals` (port, mmsi, t, wait_h, waited, rep_bias) and `calls` (port, dep_t, berth_t).

    `t` is when an arrival became known (its target time plus `history_delay_min`). `calls` are all port calls, also those
    not used as arrivals, with the time the departure and the berthing became known.
    """

    arrivals: pd.DataFrame
    calls: pd.DataFrame


def add_now(con: duckdb.DuckDBPyConnection, ds: pd.DataFrame, cfg: FeatureCfg) -> pd.DataFrame:
    """q_wait_now, q_berth_now (table `traffic`) and q_ahead, wait_ep_h (table `wq`) from `s15` and `seeds`."""
    ring = cfg.wait_ring_km
    traffic = con.sql(f"""SELECT k.port, s.slot,
          count(DISTINCT s.mmsi) FILTER (WHERE s.in_port IS NULL AND hav_km(s.lat, s.lon, k.plat, k.plon) <= {ring}) AS q_wait_now,
          count(DISTINCT s.mmsi) FILTER (WHERE s.in_port = k.port) AS q_berth_now
        FROM s15 s JOIN seeds k ON hav_km(s.lat, s.lon, k.plat, k.plon) <= {ring} + k.r
        WHERE s.stopped GROUP BY ALL""").df()
    traffic["slot"] = to_us(traffic.slot)
    ds = ds.merge(traffic, on=["port", "slot"], how="left")
    ds[["q_wait_now", "q_berth_now"]] = ds[["q_wait_now", "q_berth_now"]].fillna(0)
    wq = con.sql(f"""
        WITH w AS (SELECT k.port, s.mmsi, s.slot FROM s15 s JOIN seeds k ON hav_km(s.lat, s.lon, k.plat, k.plon) <= {ring}
                   WHERE s.stopped AND s.in_port IS NULL),
        e AS (SELECT *, coalesce(slot - lag(slot) OVER (PARTITION BY port, mmsi ORDER BY slot) > INTERVAL 1 HOUR, true)::INT AS new_ep
              FROM w),
        f AS (SELECT *, sum(new_ep) OVER (PARTITION BY port, mmsi ORDER BY slot) AS ep FROM e),
        g AS (SELECT *, min(slot) OVER (PARTITION BY port, mmsi, ep) AS wait_from FROM f)
        SELECT port, mmsi, slot, wait_from, (rank() OVER (PARTITION BY port, slot ORDER BY wait_from) - 1)::INT AS q_ahead FROM g""").df()
    for c in ("slot", "wait_from"):
        wq[c] = to_us(wq[c])
    ds = ds.merge(wq, on=["port", "mmsi", "slot"], how="left")
    ds["wait_ep_h"] = (ds.slot - ds.wait_from).dt.total_seconds().div(3600).fillna(0)
    ds["q_ahead"] = ds.q_ahead.fillna(ds.q_wait_now)  # not waiting: every ship waiting now is ahead of it
    return ds.drop(columns=["wait_from"])


def add_history(ds: pd.DataFrame, hist: History) -> pd.DataFrame:
    """Port history features from events known before each moment."""
    a, c = hist.arrivals, hist.calls
    T, P = ds.ts.to_numpy(), ds.port.astype(str).to_numpy()
    ap, at = a.port.to_numpy(), a.t.to_numpy()
    ds["port_wait_7d"], ds["port_arr_7d"] = past(P, T, ap, at, a.wait_h.to_numpy(), 168)
    ds["port_share_wait_7d"], _ = past(P, T, ap, at, a.waited.to_numpy(), 168)
    _, ds["port_arr_24h"] = past(P, T, ap, at, np.ones(len(a)), 24)
    ds["port_rep_bias_7d"], _ = past(P, T, ap, at, a.rep_bias.to_numpy(), 168)
    ds["port_waiter_wait_7d"], _ = past(P, T, ap, at, a.wait_h.where(a.waited == 1).to_numpy(), 168)
    ds["wait_ratio"] = ds.wait_ep_h / ds.port_waiter_wait_7d.clip(lower=1)
    one = np.ones(len(c))
    _, ds["port_dep_3h"] = past(P, T, c.port.to_numpy(), c.dep_t.to_numpy(), one, 3)
    _, ds["port_dep_6h"] = past(P, T, c.port.to_numpy(), c.dep_t.to_numpy(), one, 6)
    _, ds["port_berth_6h"] = past(P, T, c.port.to_numpy(), c.berth_t.to_numpy(), one, 6)
    return ds
