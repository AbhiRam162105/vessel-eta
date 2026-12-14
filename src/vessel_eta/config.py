"""Load and validate a run's YAML config into typed dataclasses.

Every value has a default taken from the Danish v3.1 notebook, so a config file only lists what differs.
Unknown keys are an error, so a typo cannot silently fall back to a default.
"""

from __future__ import annotations

import dataclasses as dc
import types
import typing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml


@dataclass
class SourceCfg:
    """Where the raw files come from and which days to use."""

    name: Literal["dma", "noaa"] = "dma"
    start: str = "2026-09-01"
    end: str = "2026-11-30"
    base_url: str = "http://aisdata.ais.dk.s3.eu-central-1.amazonaws.com"  # DMA: S3 bucket; NOAA: unused
    url_template: str = ""  # NOAA: e.g. https://coast.noaa.gov/htdata/CMSP/AISDataHandler/{y}/AIS_{y}_{m}_{d}.zip
    est_file_mb: float = 600.0  # used when the server does not say how big a file is
    confirm_above_gb: float = 5.0  # downloads bigger than this need --yes
    retries: int = 3
    timeout_s: int = 120


@dataclass
class CleanCfg:
    """Row filters and fixes applied by `ingest` (ingest/clean.py)."""

    keep_ship_types: list[int] = field(default_factory=lambda: [70, 80])  # AIS ship-type codes kept (DMA: Cargo = 70, Tanker = 80)
    class_a_only: bool = True
    mmsi_digits: int = 9
    thin_sec: int | None = 60  # keep one position per ship per this many seconds (None: keep all)
    carry_forward: bool = True  # fill draught / destination / ETA forward within a day (DMA sends them in separate messages)
    drop_spikes: bool = True  # drop single positions whose implied speed in and out is above jump_kn
    jump_kn: float = 60.0
    min_length_m: float | None = None


@dataclass
class PortsCfg:
    """Port definitions file and which ports to leave out."""

    file: str = "ports/dma_ports.yaml"
    drop: list[str] = field(default_factory=lambda: ["Kiel"])  # never used as an arrival (Kiel: mostly canal lock waits)
    no_cut: list[str] = field(default_factory=lambda: ["Kiel"])  # a call here does not start a new voyage leg
    build_start: str | None = None  # period used to learn anchorage zones (ports files with learn_anchorage)
    build_end: str | None = None


@dataclass
class BerthCfg:
    """Stop classification into berth / anchor / unclear (from ais_dma_arrival_check_colab.ipynb)."""

    status_share: float = 0.5  # a stop is moored / at anchor when this share of its positions report status 5 / 1
    res: int = 9  # resolution of the learned berth map
    min_ships: int = 2  # a cell is a berth when at least this many ships moored there …
    max_anchor: float = 0.2  # … and at most this share of the stops there were at anchor
    ring: int = 1  # rings added around each berth cell


@dataclass
class LabelCfg:
    """Visits, arrivals and voyage legs (labels.py)."""

    start: str | None = None  # label only arrivals from this day (NOAA: after the anchorage build period)
    stop_kn: float = 0.5
    stop_min: int = 20
    visit_gap_h: float = 2.0  # a gap longer than this inside a port starts a new visit
    approach_gap_h: float = 6.0  # the approach counts as seen if the ship was seen outside within this before entering
    use_loiter: bool = False  # US option: loitering also counts as a stop
    loiter_win_min: int = 90
    loiter_max_kn: float = 4.0
    loiter_min_span_h: float = 2.0
    loiter_max_eff: float = 0.3
    same_port_merge_h: float | None = None  # US option: merge visits to the same port closer than this
    min_sea_h: float | None = None  # US option: drop arrivals less than this after the previous call at another port
    min_length_m: float | None = None  # US option: drop arrivals of ships shorter than this (or without a length)
    drop_transit_stops: bool = True  # a stop that never reaches a berth, while Destination names another of our ports, is not a call
    shuttle_calls_per_day: float = 2.0
    exclude_shuttles: bool = True
    shuttle_scope: Literal["all", "train"] = "train"  # v3.1 used "all" (also counts test-period calls)
    target: Literal["arrived", "arrived_berth"] = "arrived"
    berth: BerthCfg = field(default_factory=BerthCfg)


@dataclass
class FeatureCfg:
    """Prediction moments and features."""

    approach_h: float = 72.0
    slot_min: int = 15
    wait_ring_km: float = 30.0  # stopped within this distance of the port, outside its cells = waiting outside
    wait_min_h: float = 1.0  # wait label: at least this much waiting still ahead
    eta_min_h: float = -1.0  # reported ETA valid if between 1 h before …
    eta_max_d: float = 30.0  # … and 30 days after the report
    naive_near_h: float = 3.0  # rule: trust distance ÷ speed when it says less than this
    fallback_kn: float = 10.0  # rule: speed used when nothing else is known
    reported_eta: Literal["auto", "on", "off"] = "auto"  # auto: on when the source has ETA values
    local_solar_time: bool = False  # hour / weekday in local solar time (US) instead of UTC (DK)
    history_delay_min: int = 20  # an arrival enters port history this long after its stop began (v3.1: 0)
    departure_event: Literal["leave", "v_end_plus_30"] = "leave"  # when a departure is known (v3.1: last position in port + 30 min)


@dataclass
class SealaneCfg:
    """H3 sea-lane graph (US model), rebuilt for each fold from training-period pings."""

    enabled: bool = False
    res: int = 6
    min_lane_vessels: int = 3  # a cell joins the graph if this many ships sailed through it at ≥ lane_kn
    lane_kn: float = 3.0
    link_ring: int = 2  # link cells up to this many rings apart
    cruise_kn: float = 5.0  # positions at or above this speed count towards a ship's cruising speed
    min_cruise_pings: int = 30
    default_kn: float = 6.0  # lane speed where a cell has no data
    rule_distance: Literal["straight", "sealane"] = "straight"  # distance used by the rule's distance ÷ speed


@dataclass
class SplitCfg:
    """Rolling-origin split by arrival time."""

    n_folds: int = 3
    test_frac: float = 0.45
    val_frac: float = 0.15


@dataclass
class ModelCfg:
    """XGBoost settings, option selection, handover gate and intervals."""

    xgb: dict[str, Any] = field(
        default_factory=lambda: {
            "eta": 0.03,
            "max_depth": 8,
            "min_child_weight": 5,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "lambda": 1.0,
            "max_bin": 256,
        }
    )
    rounds: int = 4000
    early_stop: int = 200
    seed: int = 7
    device: Literal["auto", "cpu", "cuda"] = "auto"
    nthread: int | None = None
    select_by: Literal["relative", "band"] = "relative"
    rel_floor_h: float = 0.25
    near_gate: bool = False
    gate_hs: list[float] = field(default_factory=lambda: [4.0, 6.0, 8.0])
    gate_pw: list[float] = field(default_factory=lambda: [0.2, 0.4])
    min_cal: int = 50
    wait_calibrate: bool = False  # isotonic calibration of P(wait) on validation
    interval_contains_point: bool = True  # widen the 80% range to include the prediction (v3.1: false)


@dataclass
class EvalCfg:
    bins: list[float] = field(default_factory=lambda: [0, 3, 6, 12, 24, 36, 48, 72])
    reference: str | None = None  # JSON of reference numbers to compare with (configs/reference/dma_v31.json)


@dataclass
class Config:
    """One run's settings."""

    run_name: str = "run"
    data_dir: str = "data"
    raw_folder: str | None = None  # raw files from here instead of <data_dir>/raw/<source> (to share one download between configs)
    runs_dir: str = "runs"
    duckdb_memory_gb: float = 4.0
    source: SourceCfg = field(default_factory=SourceCfg)
    clean: CleanCfg = field(default_factory=CleanCfg)
    ports: PortsCfg = field(default_factory=PortsCfg)
    labels: LabelCfg = field(default_factory=LabelCfg)
    features: FeatureCfg = field(default_factory=FeatureCfg)
    sealanes: SealaneCfg = field(default_factory=SealaneCfg)
    split: SplitCfg = field(default_factory=SplitCfg)
    model: ModelCfg = field(default_factory=ModelCfg)
    evaluate: EvalCfg = field(default_factory=EvalCfg)

    # ---- derived paths ----
    @property
    def source_dir(self) -> Path:
        return Path(self.data_dir) / self.source.name

    @property
    def raw_dir(self) -> Path:
        return Path(self.raw_folder) if self.raw_folder else Path(self.data_dir) / "raw" / self.source.name

    @property
    def pings_dir(self) -> Path:
        return self.source_dir / "pings"

    @property
    def labels_dir(self) -> Path:
        return self.source_dir / "labels"

    @property
    def features_dir(self) -> Path:
        return self.source_dir / "features"


def _build(cls: type, data: dict[str, Any] | None, where: str) -> Any:
    data = data or {}
    if not isinstance(data, dict):
        raise ValueError(f"{where}: expected a mapping, got {type(data).__name__}")
    hints = typing.get_type_hints(cls)
    names = {f.name for f in dc.fields(cls)}
    unknown = set(data) - names
    if unknown:
        raise ValueError(f"{where}: unknown key(s) {sorted(unknown)}; allowed: {sorted(names)}")
    kw = {}
    for k, v in data.items():
        t = hints[k]
        if dc.is_dataclass(t):
            kw[k] = _build(t, v, f"{where}.{k}")
        else:
            _check(t, v, f"{where}.{k}")
            kw[k] = v
    return cls(**kw)


def _check(t: Any, v: Any, where: str) -> None:
    """Light type check: literals, None, numbers, strings, lists and dicts."""
    origin = typing.get_origin(t)
    if origin is Literal:
        if v not in typing.get_args(t):
            raise ValueError(f"{where}: {v!r} is not one of {typing.get_args(t)}")
        return
    if origin in (typing.Union, types.UnionType):
        errs = []
        for a in typing.get_args(t):
            try:
                _check(a, v, where)
                return
            except ValueError as e:
                errs.append(str(e))
        raise ValueError(f"{where}: {v!r} does not fit {t}")
    if t is type(None):
        if v is not None:
            raise ValueError(f"{where}: expected null")
        return
    if t is float:
        if not isinstance(v, int | float) or isinstance(v, bool):
            raise ValueError(f"{where}: expected a number, got {v!r}")
        return
    if t is int:
        if not isinstance(v, int) or isinstance(v, bool):
            raise ValueError(f"{where}: expected an integer, got {v!r}")
        return
    if t is str:
        if not isinstance(v, str):
            raise ValueError(f"{where}: expected text, got {v!r}")
        return
    if t is bool:
        if not isinstance(v, bool):
            raise ValueError(f"{where}: expected true/false, got {v!r}")
        return
    if origin is list:
        if not isinstance(v, list):
            raise ValueError(f"{where}: expected a list, got {v!r}")
        (a,) = typing.get_args(t)
        for i, x in enumerate(v):
            _check(a, x, f"{where}[{i}]")
        return
    if origin is dict and not isinstance(v, dict):
        raise ValueError(f"{where}: expected a mapping, got {v!r}")


def load_config(path: str | Path) -> Config:
    """Read a YAML config file into a validated `Config`."""
    raw = yaml.safe_load(Path(path).read_text()) or {}
    cfg = _build(Config, raw, Path(path).name)
    if cfg.source.start > cfg.source.end:
        raise ValueError("source.start is after source.end")
    if not 0 < cfg.split.test_frac < 1 or not 0 < cfg.split.val_frac < 1:
        raise ValueError("split fractions must be between 0 and 1")
    return cfg


def config_to_dict(cfg: Config) -> dict[str, Any]:
    """Plain-dict form of a config, for writing next to a run's outputs."""
    return dc.asdict(cfg)
