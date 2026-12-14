"""Port definitions: load a ports YAML file and resolve it into H3 res-7 cells with a zone.

* Every port has a centre and radius: its circle's cells are the port (DK rule: a cell belongs to the port whose centre is
  nearest, if its centre lies within radius_km).
* Files with `learn_anchorage` (NOAA) also claim nearby cells where ships waited during a build period, as in the US
  pipeline's build_ports.py; those cells are the port's `anchorage` zone and the circle is its `berth` zone.
  Without it, every cell has zone `port` (the berth / anchor split then comes from the stops themselves, see labels.py).
* `edits` (NOAA v2) extend a port's search radius, split a port off another, trim cells in a box and merge ports.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import h3
import numpy as np
import pandas as pd
import yaml
from h3.api import basic_int as h3i

from .util import hav_km

LOG = logging.getLogger(__name__)


@dataclass
class Port:
    name: str
    lat: float
    lon: float
    radius_km: float
    aliases: list[str] = field(default_factory=list)
    search_km: float | None = None

    @property
    def search(self) -> float:
        return self.search_km if self.search_km is not None else max(50.0, 3 * self.radius_km)


@dataclass
class PortSpec:
    ports: list[Port]
    res: int = 7
    learn: dict[str, Any] | None = None
    edits: dict[str, Any] | None = None

    @property
    def names(self) -> list[str]:
        return [p.name for p in self.ports]

    @property
    def aliases(self) -> dict[str, list[str]]:
        return {p.name: p.aliases for p in self.ports}


def load(path: str | Path) -> PortSpec:
    """Read a ports YAML file."""
    raw = yaml.safe_load(Path(path).read_text())
    ports = [
        Port(
            name=str(p["name"]),
            lat=float(p["centre"][0]),
            lon=float(p["centre"][1]),
            radius_km=float(p["radius_km"]),
            aliases=[str(a) for a in p.get("aliases", [])],
            search_km=p.get("search_km"),
        )
        for p in raw["ports"]
    ]
    names = [p.name for p in ports]
    if len(set(names)) != len(names):
        raise ValueError(f"{path}: duplicate port names")
    return PortSpec(ports, int(raw.get("resolution", 7)), raw.get("learn_anchorage"), raw.get("edits"))


def circle_cells(ports: list[Port], res: int = 7) -> pd.DataFrame:
    """Cells whose centre is within each port's radius; overlaps go to the nearest centre."""
    edge = h3.average_hexagon_edge_length(res, "km")
    rows = []
    for p in ports:
        c0 = h3i.latlng_to_cell(p.lat, p.lon, res)
        k = max(int(math.ceil(p.radius_km / 2.0)) + 1, int(math.ceil(p.radius_km / (math.sqrt(3) * edge))) + 1)
        for c in h3i.grid_disk(c0, k):
            la, lo = h3i.cell_to_latlng(c)
            d = float(hav_km(la, lo, p.lat, p.lon))
            if d <= p.radius_km:
                rows.append((c, p.name, d))
    df = pd.DataFrame(rows, columns=["cell", "port", "d"]).sort_values("d", kind="stable").drop_duplicates("cell")
    return df[["cell", "port"]].astype({"cell": "uint64"}).reset_index(drop=True)


def _wait_cells(stats: pd.DataFrame, learn: dict[str, Any]) -> pd.DataFrame:
    w = stats[(stats.wait_vessels >= learn["min_wait_vessels"]) & (stats.wait_share >= learn["min_wait_share"])]
    return w.reset_index(drop=True)


def learn_anchorages(spec: PortSpec, stats: pd.DataFrame, taken: dict[int, tuple[str, str]]) -> int:
    """US build_sets(): waiting cells go to the nearest port within its search radius, closest first, grown by dilate_k."""
    assert spec.learn is not None
    wait = _wait_cells(stats, spec.learn)
    if not len(wait):
        return 0
    dist = np.stack([hav_km(wait.lat.to_numpy(), wait.lon.to_numpy(), p.lat, p.lon) for p in spec.ports])
    near = dist.argmin(0)
    dn = dist[near, np.arange(len(wait))]
    ok = dn < np.array([spec.ports[i].search for i in near])
    n = 0
    for j in np.argsort(dn, kind="stable"):
        if not ok[j]:
            continue
        for c in h3i.grid_disk(int(wait.cell.iloc[j]), int(spec.learn.get("dilate_k", 1))):
            if c not in taken:
                taken[c] = (spec.ports[near[j]].name, "anchorage")
                n += 1
    return n


def apply_edits(spec: PortSpec, cells: dict[int, tuple[str, str]], stats: pd.DataFrame | None) -> tuple[list[Port], list[str]]:
    """US v2 edits, in order: extend search radius, split, trim, merge. Returns the final port list and a log."""
    ed = spec.edits or {}
    seeds = {p.name: p for p in spec.ports}
    log = []
    if ed.get("extend_search_km") and stats is not None and spec.learn:
        wait = _wait_cells(stats, spec.learn)
        for name, km in ed["extend_search_km"].items():
            s = seeds[name]
            d = hav_km(wait.lat.to_numpy(), wait.lon.to_numpy(), s.lat, s.lon)
            others = [o for o in seeds.values() if o.name != name]
            d_other = np.min([hav_km(wait.lat.to_numpy(), wait.lon.to_numpy(), o.lat, o.lon) for o in others], axis=0)
            new = 0
            for c in wait.cell[(d < km) & (d <= d_other)].astype("uint64"):
                for nb in h3i.grid_disk(int(c), int(spec.learn.get("dilate_k", 1))):
                    if nb not in cells:
                        cells[nb] = (name, "anchorage")
                        new += 1
            log.append(f"{name}: +{new} anchorage cells within {km} km")
    for sp in ed.get("split", []):
        moved = 0
        for c, (port, _zone) in list(cells.items()):
            if port == sp["from"]:
                la, lo = h3i.cell_to_latlng(c)
                if min(float(hav_km(la, lo, a, b)) for a, b in sp["points"]) < sp["km"]:
                    cells[c] = (sp["name"], "berth")
                    moved += 1
        seeds[sp["name"]] = Port(sp["name"], sp["points"][0][0], sp["points"][0][1], float(sp["km"]))
        log.append(f"{sp['name']}: {moved} cells taken from {sp['from']}")
    for port, boxes in (ed.get("trim") or {}).items():
        gone = 0
        for c, (p, _z) in list(cells.items()):
            if p != port:
                continue
            la, lo = h3i.cell_to_latlng(c)
            if any(
                b.get("lat_min", -90) <= la <= b.get("lat_max", 90) and b.get("lon_min", -180) <= lo <= b.get("lon_max", 180) for b in boxes
            ):
                del cells[c]
                gone += 1
        log.append(f"{port}: {gone} cells trimmed")
    for new, members in (ed.get("merge") or {}).items():
        for c, (p, z) in list(cells.items()):
            if p in members:
                cells[c] = (new, z)
        first = seeds[members[0]]
        seeds[new] = Port(new, first.lat, first.lon, first.radius_km, sum((seeds[m].aliases for m in members if m in seeds), []))
        for m in members:
            seeds.pop(m, None)
        log.append(f"{new} = {' + '.join(members)}")
    return list(seeds.values()), log


def resolve(spec: PortSpec, stats: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Final cells (cell, port, zone) and seeds (port, plat, plon, r) for a spec.

    `stats` (cell, lat, lon, wait_vessels, wait_share) is needed only for specs with learn_anchorage.
    """
    circ = circle_cells(spec.ports, spec.res)
    learned = spec.learn is not None
    zone = "berth" if learned else "port"
    cells: dict[int, tuple[str, str]] = {int(c): (p, zone) for c, p in zip(circ.cell, circ.port, strict=True)}
    log = []
    if learned:
        if stats is None:
            raise ValueError("this ports file learns anchorage zones: set ports.build_start / build_end in the config")
        n = learn_anchorages(spec, stats, cells)
        log.append(f"{n} anchorage cells learned")
    ports, elog = apply_edits(spec, cells, stats)
    log += elog
    out = pd.DataFrame([(c, p, z) for c, (p, z) in cells.items()], columns=["cell", "port", "zone"]).astype({"cell": "uint64"})
    seeds = pd.DataFrame([(p.name, p.lat, p.lon, p.radius_km) for p in ports], columns=["port", "plat", "plon", "r"])
    return out.sort_values(["port", "cell"]).reset_index(drop=True), seeds, log


def lookup(cells: pd.DataFrame, h3_7: pd.Series) -> pd.DataFrame:
    """Port and zone of each res-7 cell (null outside every port)."""
    m = cells.set_index("cell")
    idx = pd.Index(h3_7.astype("uint64"))
    return pd.DataFrame({"port": m.port.reindex(idx).to_numpy(), "zone": m.zone.reindex(idx).to_numpy()}, index=h3_7.index)
