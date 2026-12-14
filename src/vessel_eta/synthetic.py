"""Synthetic AIS world for tests and a no-download demo (`vessel-eta synthetic`).

A few ships sail between three ports; written as DMA daily zips (and NOAA files).

Ports A (56.00, 10.50), B (56.00, 11.50), C (56.40, 11.00), radius 3 km. A↔B sails via a waypoint to the south.
Ships dwell at a berth (status 5, SOG 0), sail at 10–14 kn, and on about a third of calls wait at an anchorage 8 km out
(status 1, SOG 0.1) before going in. Destination and ETA are sent at departure; the ETA ignores the wait.
Special ships:
* 219000002: its first ETA of every voyage is 5 h late, corrected halfway;
* 219000007: a shuttle between A and C with 1 h dwells (≥ 2 calls a day);
* 219000006: on its first voyage, anchors 40 min inside C's circle while its destination says B (a transit stop);
* 219000013: on its second voyage, anchors 4 h inside the destination port's circle before berthing (arrived ≠ arrived_berth);
* 219000090: a passenger ship (filtered out by ship type); 219000091: class B (filtered out).
Junk rows: a bad MMSI, a 0/0 position, SOG 102.3, an exact duplicate and a single-position spike.
`truth` lists each simulated berth arrival (the first moment the ship stopped at the berth).
"""

from __future__ import annotations

import io
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

PORTS = {"A": (56.00, 10.50), "B": (56.00, 11.50), "C": (56.40, 11.00)}
ALIASES = {"A": ["ALPHA", "DKAAA"], "B": ["BRAVO", "DKBBB"], "C": ["CHARLIE", "DKCCC"]}
DEST_TEXT = {"A": "ALPHA", "B": "DK BBB", "C": "CHARLIE"}
WAYPOINT_AB = (55.85, 11.0)
START = pd.Timestamp("2026-09-01")
DMA_COLS = [
    "# Timestamp",
    "Type of mobile",
    "MMSI",
    "Latitude",
    "Longitude",
    "Navigational status",
    "ROT",
    "SOG",
    "COG",
    "Heading",
    "IMO",
    "Callsign",
    "Name",
    "Ship type",
    "Cargo type",
    "Width",
    "Length",
    "Type of position fixing device",
    "Draught",
    "Destination",
    "ETA",
    "Data source type",
    "A",
    "B",
    "C",
    "D",
]
NAV = {0: "Under way using engine", 1: "At anchor", 5: "Moored"}


def ports_yaml() -> str:
    lines = ["resolution: 7", "ports:"]
    for p, (la, lo) in PORTS.items():
        lines.append(f"  - {{name: {p}, centre: [{la}, {lo}], radius_km: 3, aliases: [{', '.join(ALIASES[p])}]}}")
    return "\n".join(lines) + "\n"


def km_between(a: tuple[float, float], b: tuple[float, float]) -> float:
    la1, lo1, la2, lo2 = map(np.radians, (*a, *b))
    h = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    return float(2 * 6371 * np.arcsin(np.sqrt(h)))


def toward(a: tuple[float, float], b: tuple[float, float], km: float) -> tuple[float, float]:
    """Point `km` from b back toward a."""
    f = km / km_between(a, b)
    return (b[0] + (a[0] - b[0]) * f, b[1] + (a[1] - b[1]) * f)


@dataclass
class Ship:
    mmsi: int
    kn: float
    route: list[str]
    dwell_h: tuple[float, float] = (8.0, 14.0)
    ship_type: str = "Cargo"
    mobile: str = "Class A"
    length: float = 150.0
    late_eta: bool = False
    transit_first: bool = False
    gap: bool = False
    anchor_inside: bool = False


def default_ships() -> list[Ship]:
    return [
        Ship(219000001, 12.0, ["A", "B", "C"]),
        Ship(219000002, 11.0, ["B", "A", "C"], late_eta=True),
        Ship(219000003, 13.0, ["C", "A", "B"], ship_type="Tanker", length=180),
        Ship(219000004, 10.0, ["A", "C", "B"]),
        Ship(219000005, 14.0, ["B", "C", "A"], gap=True),
        Ship(219000006, 12.0, ["A", "B", "C"], transit_first=True),
        Ship(219000007, 12.0, ["A", "C"], dwell_h=(1.0, 1.0), length=90),
        Ship(219000008, 11.0, ["C", "B", "A"]),
        Ship(219000009, 12.5, ["B", "A"]),
        Ship(219000010, 10.5, ["C", "A"]),
        Ship(219000011, 13.5, ["A", "B"]),
        Ship(219000012, 11.5, ["B", "C"]),
        Ship(219000090, 15.0, ["A", "B"], ship_type="Passenger"),
        Ship(219000091, 9.0, ["C", "B"], mobile="Class B"),
        Ship(219000013, 12.0, ["A", "C"], anchor_inside=True),
    ]


def _path(a: str, b: str) -> list[tuple[float, float]]:
    pa, pb = PORTS[a], PORTS[b]
    return [pa, WAYPOINT_AB, pb] if {a, b} == {"A", "B"} else [pa, pb]


def _sail(t0: pd.Timestamp, pts: list[tuple[float, float]], kn: float, step: pd.Timedelta) -> tuple[list, pd.Timestamp]:
    """Positions along a polyline at `kn` (slowing to 5 kn for the last 4 km); returns rows and the end time."""
    rows, t = [], t0
    total = sum(km_between(pts[i], pts[i + 1]) for i in range(len(pts) - 1))
    done = 0.0
    for i in range(len(pts) - 1):
        a, b = pts[i], pts[i + 1]
        seg = km_between(a, b)
        cog = (np.degrees(np.arctan2((b[1] - a[1]) * np.cos(np.radians(a[0])), b[0] - a[0])) + 360) % 360
        x = 0.0
        while x < seg:
            v = kn if total - (done + x) > 4 else 5.0
            f = x / seg
            rows.append((t, a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, v, cog, 0))
            x += v * 1.852 * step.total_seconds() / 3600
            t += step
        done += seg
    return rows, t


def _stay(
    t0: pd.Timestamp, hours: float, at: tuple[float, float], status: int, sog: float, step: pd.Timedelta, rng: np.random.Generator
) -> tuple[list, pd.Timestamp]:
    rows, t = [], t0
    end = t0 + pd.Timedelta(hours=hours)
    while t < end:
        rows.append((t, at[0] + rng.normal(0, 2e-5), at[1] + rng.normal(0, 2e-5), sog, float(rng.uniform(0, 360)), status))
        t += step
    return rows, t


def simulate(days: int = 8, step_min: int = 2, seed: int = 0, ships: list[Ship] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """All position rows (DMA columns) and the true berth arrivals."""
    rng = np.random.default_rng(seed)
    step = pd.Timedelta(minutes=step_min)
    end = START + pd.Timedelta(days=days)
    out, truth = [], []
    for s in ships or default_ships():
        here = s.route[0]
        t = START + pd.Timedelta(minutes=float(rng.uniform(0, 300)))
        berth = (PORTS[here][0] + rng.normal(0, 0.003), PORTS[here][1] + rng.normal(0, 0.003))
        k, voyage = 0, 0
        dest, eta = DEST_TEXT[here], pd.NaT
        while t < end:
            rows, t = _stay(t, float(rng.uniform(*s.dwell_h)), berth, 5, 0.0, step, rng)
            out += [(*r, dest, eta, s) for r in rows]
            k = (k + 1) % len(s.route)
            nxt = s.route[k]
            pts = _path(here, nxt)
            berth_n = (PORTS[nxt][0] + rng.normal(0, 0.003), PORTS[nxt][1] + rng.normal(0, 0.003))
            pts = [berth, *pts[1:-1], berth_n]
            wait = s.dwell_h[0] > 2 and rng.uniform() < 0.35
            anch = toward(pts[-2], PORTS[nxt], 8.0)
            sail_h = sum(km_between(pts[i], pts[i + 1]) for i in range(len(pts) - 1)) / (s.kn * 1.852)
            dest = DEST_TEXT[nxt]
            true_eta = (t + pd.Timedelta(hours=sail_h)).ceil("h")
            eta = true_eta + pd.Timedelta(hours=5) if s.late_eta else true_eta
            if s.transit_first and voyage == 0:  # anchor inside C on the way to B
                dest = DEST_TEXT["B"]
                eta = (t + pd.Timedelta(hours=sail_h + 2)).ceil("h")
                rows, t = _sail(t, [berth, PORTS["C"]], s.kn, step)
                out += [(*r, dest, eta, s) for r in rows]
                rows, t = _stay(t, 0.7, (PORTS["C"][0] + 0.005, PORTS["C"][1]), 1, 0.1, step, rng)
                out += [(*r, dest, eta, s) for r in rows]
                pts = [PORTS["C"], PORTS["B"]][:-1] + [berth_n]
                nxt = "B"
                anch = toward(PORTS["C"], PORTS["B"], 8.0)
                k = s.route.index("B")
            inside = s.anchor_inside and voyage == 1  # anchors 2 km from the centre, inside the port circle, for 4 h
            if inside:
                wait, anch = True, toward(pts[-2], PORTS[nxt], 2.0)
            leg = [*pts[:-1], anch] if wait else pts
            rows, t_sail = _sail(t, leg, s.kn, step)
            half = t + (t_sail - t) / 2
            for r in rows:
                e = true_eta if (s.late_eta and r[0] >= half) else eta
                if s.gap and voyage == 1 and t + pd.Timedelta(hours=1) <= r[0] < t + pd.Timedelta(hours=2.5):
                    continue  # a coverage hole mid-voyage
                out.append((*r, dest, e, s))
            t = t_sail
            if s.late_eta:
                eta = true_eta
            first_stop = t
            if wait:
                rows, t = _stay(t, 4.0 if inside else float(rng.uniform(2, 6)), anch, 1, 0.1, step, rng)
                out += [(*r, dest, eta, s) for r in rows]
                rows, t = _sail(t, [anch, berth_n], s.kn, step)
                out += [(*r, dest, eta, s) for r in rows]
            truth.append({"mmsi": s.mmsi, "port": nxt, "arrived": t, "waited": wait, "anchored_inside": inside, "first_stop": first_stop})
            here, berth, voyage = nxt, berth_n, voyage + 1
    df = pd.DataFrame(out, columns=["ts", "lat", "lon", "sog", "cog", "status", "destination", "eta", "ship"])
    df = df[df.ts < end]
    df["ts"] = df.ts + pd.to_timedelta(rng.integers(0, 50, len(df)), unit="s")
    rows = pd.DataFrame(
        {
            "# Timestamp": df.ts.dt.strftime("%d/%m/%Y %H:%M:%S"),
            "Type of mobile": [s.mobile for s in df.ship],
            "MMSI": [str(s.mmsi) for s in df.ship],
            "Latitude": df.lat.round(6),
            "Longitude": df.lon.round(6),
            "Navigational status": df.status.map(NAV),
            "ROT": "",
            "SOG": df.sog.round(1),
            "COG": df.cog.round(1),
            "Heading": df.cog.round(0),
            "IMO": [f"IMO{s.mmsi % 10000000}" for s in df.ship],
            "Callsign": "OXYZ",
            "Name": [f"SHIP {s.mmsi % 1000}" for s in df.ship],
            "Ship type": [s.ship_type for s in df.ship],
            "Cargo type": "",
            "Width": 25,
            "Length": [s.length for s in df.ship],
            "Type of position fixing device": "GPS",
            "Draught": 8.5,
            "Destination": df.destination,
            "ETA": pd.to_datetime(df.eta).dt.strftime("%d/%m/%Y %H:%M:%S").fillna(""),
            "Data source type": "AIS",
            "A": 100,
            "B": 50,
            "C": 12,
            "D": 13,
        }
    )
    rows = _junk(rows, rng).sort_values("# Timestamp", key=lambda c: pd.to_datetime(c, format="%d/%m/%Y %H:%M:%S"), kind="stable")
    return rows.reset_index(drop=True), pd.DataFrame(truth)


def _junk(rows: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    base = rows[rows.MMSI == "219000001"].iloc[100]
    j = []
    r = base.copy()
    r["MMSI"] = "12345"
    j.append(r)
    r = base.copy()
    r["Latitude"], r["Longitude"] = 0.0, 0.0
    j.append(r)
    r = base.copy()
    r["SOG"] = 102.3
    r["# Timestamp"] = (pd.to_datetime(base["# Timestamp"], format="%d/%m/%Y %H:%M:%S") + pd.Timedelta(seconds=55)).strftime(
        "%d/%m/%Y %H:%M:%S"
    )
    j.append(r)
    j.append(base.copy())  # exact duplicate
    sp = rows[rows.MMSI == "219000003"].iloc[300].copy()  # spike: one position 50 km away
    sp["Latitude"] = float(sp["Latitude"]) + 0.45
    sp["# Timestamp"] = (pd.to_datetime(sp["# Timestamp"], format="%d/%m/%Y %H:%M:%S") + pd.Timedelta(seconds=65)).strftime(
        "%d/%m/%Y %H:%M:%S"
    )
    j.append(sp)
    return pd.concat([rows, pd.DataFrame(j)], ignore_index=True)


def write_dma(rows: pd.DataFrame, folder: Path) -> list[Path]:
    """One aisdk-YYYY-MM-DD.zip per day, DMA's CSV layout."""
    folder.mkdir(parents=True, exist_ok=True)
    day = pd.to_datetime(rows["# Timestamp"], format="%d/%m/%Y %H:%M:%S").dt.strftime("%Y-%m-%d")
    paths = []
    for d, g in rows.groupby(day):
        buf = io.StringIO()
        g[DMA_COLS].to_csv(buf, index=False)
        p = folder / f"aisdk-{d}.zip"
        with zipfile.ZipFile(p, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr(f"aisdk-{d}.csv", buf.getvalue())
        paths.append(p)
    return paths


def noaa_frame(rows: pd.DataFrame, layout: str = "2023") -> pd.DataFrame:
    """The same positions in NOAA's layout ("2023": CamelCase with sentinels; "2025": snake case, ISO times, swapped lat/lon order)."""
    ts = pd.to_datetime(rows["# Timestamp"], format="%d/%m/%Y %H:%M:%S")
    code = rows["Ship type"].map({"Cargo": 70, "Tanker": 80, "Passenger": 60}).fillna(0).astype(int)
    status = rows["Navigational status"].map({v: k for k, v in NAV.items()}).fillna(15).astype(int)
    d = pd.DataFrame(
        {
            "MMSI": rows.MMSI,
            "BaseDateTime": ts.dt.strftime("%Y-%m-%dT%H:%M:%S"),
            "LAT": rows.Latitude,
            "LON": rows.Longitude,
            "SOG": rows.SOG,
            "COG": rows.COG,
            "Heading": 511,
            "VesselName": rows.Name,
            "IMO": rows.IMO,
            "CallSign": rows.Callsign,
            "VesselType": code,
            "Status": status,
            "Length": rows.Length,
            "Width": rows.Width,
            "Draft": rows.Draught,
            "Cargo": 70,
            "TransceiverClass": rows["Type of mobile"].str.replace("Class ", ""),
        }
    )
    if layout == "2025":
        d = d.rename(
            columns={
                "MMSI": "mmsi",
                "BaseDateTime": "base_date_time",
                "LAT": "latitude",
                "LON": "longitude",
                "SOG": "sog",
                "COG": "cog",
                "Heading": "heading",
                "VesselName": "vessel_name",
                "IMO": "imo",
                "CallSign": "call_sign",
                "VesselType": "vessel_type",
                "Status": "status",
                "Length": "length",
                "Width": "width",
                "Draft": "draft",
                "Cargo": "cargo",
                "TransceiverClass": "transceiver",
            }
        )
        d["heading"] = np.nan
        d = d[
            [
                "mmsi",
                "base_date_time",
                "longitude",
                "latitude",
                *[c for c in d.columns if c not in ("mmsi", "base_date_time", "longitude", "latitude")],
            ]
        ]
    return d


def write_config(root: Path, name: str = "synthetic", days: int = 8, extra: str = "") -> Path:
    """Ports file and a small-model run config for a synthetic world under `root`; returns the config path."""
    (root / "ports.yaml").write_text(ports_yaml())
    end = (START + pd.Timedelta(days=days - 1)).strftime("%Y-%m-%d")
    text = f"""# synthetic world (vessel-eta synthetic): small models so a run takes seconds
run_name: {name}
data_dir: {root / "data"}
runs_dir: {root / "runs"}
duckdb_memory_gb: 1
source: {{name: dma, start: "{START:%Y-%m-%d}", end: "{end}"}}
ports: {{file: {root / "ports.yaml"}, drop: [], no_cut: []}}
model:
  rounds: 200
  early_stop: 20
  device: cpu
  nthread: 2
  min_cal: 20
  xgb: {{eta: 0.1, max_depth: 4, min_child_weight: 5, subsample: 0.8, colsample_bytree: 0.8, lambda: 1.0, max_bin: 64}}
{extra}"""
    p = root / f"{name}.yaml"
    p.write_text(text)
    return p


def make(root: Path, days: int = 8, seed: int = 0) -> Path:
    """Write a synthetic world's raw DMA files and its config under `root`; returns the config path."""
    rows, _ = simulate(days=days, seed=seed)
    write_dma(rows, root / "data" / "raw" / "dma")
    return write_config(root, days=days)
