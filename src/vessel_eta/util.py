"""Small shared helpers: logging, DuckDB connection, distances, run metadata."""

from __future__ import annotations

import json
import logging
import os
import platform
import subprocess
import sys
from importlib import metadata
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

LOG = logging.getLogger("vessel_eta")
KN_TO_KMH = 1.852


def setup_logging(level: str = "INFO") -> None:
    """Log to stderr with timestamps; called once by the CLI."""
    logging.basicConfig(level=level, format="%(asctime)s %(levelname)s %(name)s: %(message)s", datefmt="%H:%M:%S", stream=sys.stderr)


def hav_km(la1: Any, lo1: Any, la2: Any, lo2: Any) -> Any:
    """Great-circle distance in km (numpy, broadcasts)."""
    la1, lo1, la2, lo2 = map(np.radians, (la1, lo1, la2, lo2))
    a = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    return 2 * 6371 * np.arcsin(np.sqrt(a))


def connect(memory_gb: float = 4.0, temp_dir: Path | None = None) -> duckdb.DuckDBPyConnection:
    """In-memory DuckDB with a memory limit, a spill folder and the `hav_km` macro."""
    con = duckdb.connect()
    con.execute(f"SET memory_limit='{memory_gb}GB'")
    con.execute("SET preserve_insertion_order=false")
    if temp_dir is not None:
        temp_dir.mkdir(parents=True, exist_ok=True)
        con.execute(f"SET temp_directory='{temp_dir}'")
    con.execute("""CREATE OR REPLACE MACRO hav_km(a, b, c, d) AS
      2 * 6371 * asin(sqrt(sin(radians(c - a) / 2) ^ 2 + cos(radians(a)) * cos(radians(c)) * sin(radians(d - b) / 2) ^ 2))""")
    return con


def scalar(con: duckdb.DuckDBPyConnection, sql: str) -> Any:
    """First value of a query's single-row result (reads the whole result, as DuckDB 2 requires)."""
    return con.execute(sql).fetchall()[0][0]


def pings_view(con: duckdb.DuckDBPyConnection, pings_dir: Path, name: str = "p", where: str | None = None) -> int:
    """Create view `name` over the ingested day partitions; returns the number of day files."""
    files = sorted(pings_dir.glob("date=*/part.parquet"))
    if not files:
        raise FileNotFoundError(f"no ingested days under {pings_dir}: run `vessel-eta ingest` first")
    w = f" WHERE {where}" if where else ""
    con.execute(
        f"CREATE OR REPLACE VIEW {name} AS SELECT * FROM read_parquet('{pings_dir}/date=*/part.parquet', hive_partitioning=true){w}"
    )
    return len(files)


def hours(td: pd.Series) -> pd.Series:
    """Timedelta series → float hours."""
    return td.dt.total_seconds() / 3600


def to_us(s: pd.Series) -> pd.Series:
    """Datetime series as timezone-naive microseconds (UTC by convention)."""
    s = pd.to_datetime(s)
    if getattr(s.dt, "tz", None) is not None:
        s = s.dt.tz_convert("UTC").dt.tz_localize(None)
    return s.astype("datetime64[us]")


def git_info(path: Path | None = None) -> dict[str, Any]:
    """Commit and dirty flag of the repo this package runs from (or `path`)."""
    cwd = path or Path(__file__).resolve().parents[2]
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=cwd, capture_output=True, text=True, check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain"], cwd=cwd, capture_output=True, text=True).stdout.strip())
        return {"commit": sha, "dirty": dirty}
    except (subprocess.CalledProcessError, FileNotFoundError):
        return {"commit": None, "dirty": None}


def env_info() -> dict[str, Any]:
    """Python, platform and versions of the packages that change results."""
    pk = {}
    for p in ["vessel-eta", "pandas", "numpy", "pyarrow", "duckdb", "h3", "xgboost", "scikit-learn", "scipy"]:
        try:
            pk[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            pk[p] = None
    return {"python": sys.version.split()[0], "platform": platform.platform(), "packages": pk, **git_info()}


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, default=str))


def gpu_available() -> bool:
    try:
        return subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).returncode == 0
    except FileNotFoundError:
        return False


def resolve_device(device: str) -> str:
    if device == "auto":
        return "cuda" if gpu_available() and os.environ.get("VESSEL_ETA_GPU", "1") == "1" else "cpu"
    return device
