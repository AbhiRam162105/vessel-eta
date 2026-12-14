"""H3 sea-lane graph (US notebook, ais_residual_eta_colab.ipynb step 1), built from training-period pings only.

* nodes: res-6 cells that at least `min_lane_vessels` ships crossed at ≥ `lane_kn`, plus the res-6 parents of every port cell;
  each node's speed is the median SOG there (SOG ≥ 1), default `default_kn`, clipped to 3–25 kn;
* edges: node pairs up to `link_ring` rings apart, weighted by km and by hours at the two nodes' mean speed;
* one Dijkstra search per port, outward from its cells, gives each node's distance and time to the port;
* a position off the graph snaps in a straight line to the nearest node that reaches the port.

The graph's outputs are model inputs (sea_km, sea_h_cells, snap_km, detour, …). With `rule_distance: sealane` the rule's
distance ÷ speed also uses the sea-lane distance.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import duckdb
import numpy as np
import pandas as pd
from h3.api import basic_int as h3i
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from . import baselines
from .config import FeatureCfg, SealaneCfg
from .features.voyage import naive_hours
from .util import KN_TO_KMH, hav_km

LOG = logging.getLogger(__name__)
COLUMNS = ["snap_km", "sea_km", "sea_h_cells", "zone_km", "detour", "slow_factor", "v_ship", "speed_ratio", "sea_eta_h", "progress_3h"]


def _xyz(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    la, lo = np.radians(lat), np.radians(lon)
    return np.c_[np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)]


def _chord_km(d: np.ndarray) -> np.ndarray:
    return 2 * 6371 * np.arcsin(np.clip(d / 2, 0, 1))


@dataclass
class SeaLanes:
    """A built graph: per-port distance / time maps, lookup trees and ships' cruising speeds."""

    ports: list[str]
    node_cells: np.ndarray
    f_km: np.ndarray
    f_h: np.ndarray
    zone_nodes: dict[str, np.ndarray]
    ship_speed: pd.Series
    fallback_kn: float

    def __post_init__(self) -> None:
        ll = np.array([h3i.cell_to_latlng(int(c)) for c in self.node_cells]).reshape(-1, 2)
        xyz = _xyz(ll[:, 0], ll[:, 1])
        self._kd = {}
        for j, p in enumerate(self.ports):
            ok = np.where(np.isfinite(self.f_km[:, j]))[0]
            self._kd[p] = (ok, cKDTree(xyz[ok]) if len(ok) else None)
        self._zt = {p: cKDTree(xyz[self.zone_nodes[p]]) for p in self.ports if len(self.zone_nodes[p])}
        self._pj = {p: j for j, p in enumerate(self.ports)}

    def lookup(self, port: str, cells6: np.ndarray) -> pd.DataFrame:
        """Snap distance, sea-lane km and hours to `port`, and straight km to its nearest zone cell, for res-6 cells."""
        c = np.asarray(cells6, dtype=np.uint64)
        out = pd.DataFrame({"h3_6": c, "snap_km": np.nan, "sea_km": np.nan, "sea_h_cells": np.nan, "zone_km": np.nan})
        ids, tree = self._kd.get(port, (None, None))
        if tree is None or not len(c):
            return out
        ll = np.array([h3i.cell_to_latlng(int(x)) for x in c]).reshape(-1, 2)
        xyz = _xyz(ll[:, 0], ll[:, 1])
        d, k = tree.query(xyz)
        node, j = ids[k], self._pj[port]
        dz, _ = self._zt[port].query(xyz)
        out["snap_km"], out["sea_km"], out["sea_h_cells"], out["zone_km"] = (
            _chord_km(d),
            self.f_km[node, j],
            self.f_h[node, j],
            _chord_km(dz),
        )
        return out


def build(
    con: duckdb.DuckDBPyConnection, cells: pd.DataFrame, cfg: SealaneCfg, before: pd.Timestamp, after: pd.Timestamp | None = None
) -> SeaLanes:
    """Graph from pings in view `p` with after ≤ ts < before (the fold's training period)."""
    w = f"ts < TIMESTAMP '{before}'" + (f" AND ts >= TIMESTAMP '{after}'" if after is not None else "")
    lane = con.sql(f"""SELECT h3_6 AS cell, count(DISTINCT mmsi) FILTER (WHERE sog >= {cfg.lane_kn}) AS move_vessels,
                              median(sog) FILTER (WHERE sog >= 1) AS med_sog FROM p WHERE {w} GROUP BY 1""").df()
    lane["cell"] = lane.cell.astype("uint64")
    ship_speed = con.sql(f"""SELECT mmsi, median(sog) AS v_ship, any_value(ship_type) AS ship_type FROM p
                             WHERE {w} AND sog >= {cfg.cruise_kn} GROUP BY 1 HAVING count(*) >= {cfg.min_cruise_pings}""").df()
    lane_ok = lane[lane.move_vessels >= cfg.min_lane_vessels].set_index("cell")
    ports = sorted(cells.port.unique())
    zone6 = {p: {h3i.cell_to_parent(int(c), cfg.res) for c in cells.cell[cells.port == p]} for p in ports}
    node_cells = np.array(sorted(set(lane_ok.index.tolist()) | set().union(*zone6.values())), dtype=np.uint64)
    idx = {int(c): i for i, c in enumerate(node_cells)}
    ll = np.array([h3i.cell_to_latlng(int(c)) for c in node_cells]).reshape(-1, 2)
    node_kn = lane_ok.med_sog.reindex(node_cells).fillna(cfg.default_kn).clip(3, 25).to_numpy()
    ii, jj = [], []
    for c, i in idx.items():
        for n in h3i.grid_disk(c, cfg.link_ring):
            j = idx.get(n)
            if j is not None and j > i:
                ii.append(i)
                jj.append(j)
    ii_a, jj_a = np.array(ii, dtype=int), np.array(jj, dtype=int)
    km = hav_km(ll[ii_a, 0], ll[ii_a, 1], ll[jj_a, 0], ll[jj_a, 1])
    hrs = km / (0.5 * (node_kn[ii_a] + node_kn[jj_a]) * KN_TO_KMH)
    n = len(node_cells)
    g_km, g_h = csr_matrix((km, (ii_a, jj_a)), shape=(n, n)), csr_matrix((hrs, (ii_a, jj_a)), shape=(n, n))
    src = {p: np.array([idx[int(c)] for c in zone6[p]], dtype=int) for p in ports}
    f_km = np.full((n, len(ports)), np.inf, np.float32)
    f_h = f_km.copy()
    for j, p in enumerate(ports):
        f_km[:, j] = dijkstra(g_km, directed=False, indices=src[p], min_only=True)
        f_h[:, j] = dijkstra(g_h, directed=False, indices=src[p], min_only=True)
    sp = ship_speed.set_index("mmsi").v_ship
    LOG.info("sea lanes: %d nodes, %d edges; cruising speed known for %d ships", n, len(ii_a), len(sp))
    return SeaLanes(ports, node_cells, f_km, f_h, src, sp, float(sp.median()) if len(sp) else 12.0)


def add(ds: pd.DataFrame, sl: SeaLanes, slot_min: int = 15) -> pd.DataFrame:
    """Sea-lane columns for moments (needs port, h3_6, mmsi, sog_1h, sog_3h, ts, id; rows sorted by id, ts)."""
    pairs = ds[["port", "h3_6"]].drop_duplicates()
    look = (
        pd.concat([sl.lookup(p, g.h3_6.to_numpy()).assign(port=p) for p, g in pairs.groupby("port", observed=True)])
        if len(pairs)
        else pd.DataFrame(columns=["h3_6", "snap_km", "sea_km", "sea_h_cells", "zone_km", "port"])
    )
    look["h3_6"] = look.h3_6.astype("uint64")
    out = ds.drop(columns=[c for c in COLUMNS if c in ds]).assign(port=ds.port.astype(str))
    out = out.merge(look, on=["port", "h3_6"], how="left")
    out["port"] = out.port.astype(ds.port.dtype)
    out["v_ship"] = out.mmsi.map(sl.ship_speed).fillna(sl.fallback_kn)
    kmh = out.v_ship * KN_TO_KMH
    out["detour"] = (out.sea_km + out.snap_km) / out.zone_km.clip(lower=1)
    out["slow_factor"] = np.where(out.sea_km > 5, out.sea_h_cells / (out.sea_km / (14 * KN_TO_KMH)), np.nan)
    out["speed_ratio"] = out.sog_1h / out.v_ship
    out["sea_eta_h"] = out.snap_km / kmh + out.sea_h_cells
    steps = int(180 / slot_min)
    g = out.groupby("id", sort=False)
    back = g.sea_km.shift(steps) + g.snap_km.shift(steps)
    ok3 = ((out.ts - g.ts.shift(steps)).dt.total_seconds() / 3600).round(3) == 3
    out["progress_3h"] = ((back - out.sea_km - out.snap_km) / 3).where(ok3)
    return out


def apply_rule_distance(ds: pd.DataFrame, fcfg: FeatureCfg) -> pd.DataFrame:
    """Rule with the sea-lane distance (snap + sea km) in place of the straight line, where the graph reaches the port."""
    dist = (ds.snap_km + ds.sea_km).where(np.isfinite(ds.sea_km), ds.dist_km)
    ds["naive_h"] = naive_hours(dist, ds.sog)
    ds["naive3_h"] = naive_hours(dist, ds.sog_3h)
    tmp = ds.assign(dist_km=dist)
    ds["base_rule"], ds["base_src"] = baselines.add(tmp, fcfg)[["base_rule", "base_src"]].T.to_numpy()
    return ds
