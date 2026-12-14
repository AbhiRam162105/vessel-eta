"""Sea-lane graph: built from training-period pings, routes around the A–B detour, snaps far positions."""

from __future__ import annotations

import h3.api.basic_int as h3i
import numpy as np
import pandas as pd
import pytest

from vessel_eta import features, labels, sealanes
from vessel_eta import synthetic as S
from vessel_eta.config import Config, SealaneCfg
from vessel_eta.util import connect, hav_km, pings_view, scalar


@pytest.fixture(scope="module")
def graph(featured: Config) -> sealanes.SeaLanes:
    con = connect(1)
    pings_view(con, featured.pings_dir)
    cells = pd.read_parquet(labels.paths(featured).ports)
    sl = sealanes.build(con, cells, SealaneCfg(enabled=True, min_lane_vessels=2), pd.Timestamp("2026-09-06"))
    con.close()
    return sl


def test_only_training_pings(featured: Config) -> None:
    con = connect(1)
    pings_view(con, featured.pings_dir)
    cells = pd.read_parquet(labels.paths(featured).ports)
    early = sealanes.build(con, cells, SealaneCfg(min_lane_vessels=1), pd.Timestamp("2026-09-01 06:00"))
    late = sealanes.build(con, cells, SealaneCfg(min_lane_vessels=1), pd.Timestamp("2026-09-08"))
    n_before = scalar(con, "SELECT count(DISTINCT mmsi) FROM p WHERE ts < TIMESTAMP '2026-09-01 06:00' AND sog >= 5")
    con.close()
    assert len(early.node_cells) < len(late.node_cells)
    assert len(early.ship_speed) <= n_before


def test_detour_via_waypoint(graph: sealanes.SeaLanes) -> None:
    a = h3i.cell_to_parent(h3i.latlng_to_cell(*S.PORTS["A"], 7), 6)
    look = graph.lookup("B", np.array([a], dtype=np.uint64)).iloc[0]
    straight = hav_km(*S.PORTS["A"], *S.PORTS["B"])
    assert np.isfinite(look.sea_km)
    assert look.sea_km > 1.05 * (straight - 10)  # the lane bends south through the waypoint
    assert look.snap_km < 5


def test_far_position_snaps(graph: sealanes.SeaLanes) -> None:
    far = h3i.cell_to_parent(h3i.latlng_to_cell(56.9, 10.2, 7), 6)
    look = graph.lookup("C", np.array([far], dtype=np.uint64)).iloc[0]
    assert look.snap_km > 20 and np.isfinite(look.sea_km)


def test_add_columns(graph: sealanes.SeaLanes, featured: Config) -> None:
    ds = pd.read_parquet(features.paths(featured).moments).sort_values(["id", "ts"]).head(500)
    out = sealanes.add(ds, graph, 15)
    assert len(out) == len(ds) and set(sealanes.COLUMNS) <= set(out.columns)
    assert out.sea_km.notna().mean() > 0.9 and (out.v_ship > 0).all()
    sea = out.snap_km + out.sea_km
    far = out.dist_km > 20
    assert (sea[far] >= out.dist_km[far] - 12).all()  # lanes end at the port's res-6 zone cells, up to ~10 km from its centre
    ruled = sealanes.apply_rule_distance(out.copy(), featured.features)
    moving = (out.sog >= 3) & np.isfinite(out.sea_km)
    assert np.allclose(ruled.naive_h[moving], sea[moving] / (out.sog[moving] * 1.852))
