"""Prediction moments: one row per arrival per 15-minute slot of its voyage leg.

DK v3.1: every ship's positions are cut into 15-minute slots and the first position in each slot is kept (table `s15`),
with rolling speeds and the times the ETA / destination last changed. An arrival's moments are its ship's slots from
`win_start` (the end of the previous call, or 72 h before arrival) until it enters the port; the target is
hours from the position to arrival. A slot without a position gives no moment (coverage gaps are skipped, not filled).
"""

from __future__ import annotations

import duckdb
import pandas as pd

from .config import Config
from .util import hours, to_us

S15_TIME_COLS = ["ts", "slot", "eta", "eta_set_at", "dest_set_at", "stop_from"]


def build_slots(con: duckdb.DuckDBPyConnection, cfg: Config, src: str = "p") -> None:
    """Create table `s15` from positions view `src`, `port_cells` and `dest_df` (DK cell 4, renamed to the common schema)."""
    slot, stop_kn = cfg.features.slot_min, cfg.labels.stop_kn
    con.execute(f"""CREATE OR REPLACE TABLE s15 AS
    WITH a AS (
      SELECT p.mmsi, time_bucket(INTERVAL {slot} MINUTE, p.ts) AS slot, p.ts, p.lat, p.lon, p.sog, p.cog,
             p.nav_status AS status, p.length, p.width, p.draught AS draft, p.ship_type AS vessel_type, p.destination,
             p.eta_reported AS eta, p.h3_6, pc.port AS in_port, d.port AS dest_port
      FROM {src} p LEFT JOIN port_cells pc ON pc.cell = p.h3_7 LEFT JOIN dest_df d ON d.destination = p.destination
      QUALIFY row_number() OVER (PARTITION BY p.mmsi, time_bucket(INTERVAL {slot} MINUTE, p.ts) ORDER BY p.ts) = 1),
    b AS (
      SELECT *, coalesce(sog < {stop_kn}, false) AS stopped,
             (eta IS DISTINCT FROM lag(eta) OVER w) AS eta_chg, (destination IS DISTINCT FROM lag(destination) OVER w) AS dest_chg,
             coalesce(lag(sog < {stop_kn}) OVER w, false) AS prev_stopped,
             avg(sog) OVER (PARTITION BY mmsi ORDER BY slot RANGE BETWEEN INTERVAL 1 HOUR PRECEDING AND CURRENT ROW) AS sog_1h,
             avg(sog) OVER (PARTITION BY mmsi ORDER BY slot RANGE BETWEEN INTERVAL 3 HOUR PRECEDING AND CURRENT ROW) AS sog_3h,
             avg(sog) OVER (PARTITION BY mmsi ORDER BY slot RANGE BETWEEN INTERVAL 12 HOUR PRECEDING AND CURRENT ROW) AS sog_12h,
             max(sog) OVER (PARTITION BY mmsi ORDER BY slot RANGE BETWEEN INTERVAL 3 HOUR PRECEDING AND CURRENT ROW) AS sog_max_3h,
             max(draft) OVER (PARTITION BY mmsi ORDER BY slot ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS draft_max_sofar
      FROM a WINDOW w AS (PARTITION BY mmsi ORDER BY slot))
    SELECT *,
      max(CASE WHEN eta_chg THEN slot END) OVER u AS eta_set_at,
      max(CASE WHEN dest_chg THEN slot END) OVER u AS dest_set_at,
      max(CASE WHEN stopped AND NOT prev_stopped THEN slot END) OVER u AS stop_from,
      sum(eta_chg::INT) OVER (PARTITION BY mmsi ORDER BY slot RANGE BETWEEN INTERVAL 24 HOUR PRECEDING AND CURRENT ROW) AS eta_chg_24h
    FROM b WINDOW u AS (PARTITION BY mmsi ORDER BY slot ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)""")


def moments_for(con: duckdb.DuckDBPyConnection, spec: pd.DataFrame) -> pd.DataFrame:
    """Slots of each arrival's window: `spec` has id, mmsi, port, win_start, v_start, target (and seeds in table `seeds`).

    Rows: slots with win_start ≤ ts < v_start; adds distance and bearing to the port centre and y = hours to target.
    """
    con.register("arr_spec", spec[["id", "mmsi", "port", "win_start", "v_start", "target"]])
    ds = con.sql("""SELECT a.id, a.port, a.target AS arrived, s.*, hav_km(s.lat, s.lon, k.plat, k.plon) AS dist_km,
                  degrees(atan2(sin(radians(k.plon - s.lon)) * cos(radians(k.plat)),
                                cos(radians(s.lat)) * sin(radians(k.plat))
                                - sin(radians(s.lat)) * cos(radians(k.plat)) * cos(radians(k.plon - s.lon)))) AS brg
           FROM arr_spec a JOIN s15 s ON s.mmsi = a.mmsi AND s.ts >= a.win_start AND s.ts < a.v_start
           JOIN seeds k ON k.port = a.port ORDER BY a.id, s.slot""").df()
    con.unregister("arr_spec")
    for c in S15_TIME_COLS + ["arrived"]:
        ds[c] = to_us(ds[c])
    ds["y"] = hours(ds.arrived - ds.ts)
    return ds[ds.y > 0].reset_index(drop=True)
