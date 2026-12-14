"""Ingest stage: raw daily files → cleaned common-schema Parquet, one partition per day."""

from __future__ import annotations

import logging
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.parquet as pq

from ..config import Config
from . import dma, noaa
from .schema import to_table

LOG = logging.getLogger(__name__)
ADAPTERS = {"dma": dma, "noaa": noaa}


def raw_files(cfg: Config) -> dict[str, Path]:
    """Day → raw file for the configured period (whatever `download` left in the raw folder)."""
    ad = ADAPTERS[cfg.source.name]
    out = {}
    for p in sorted(cfg.raw_dir.glob("*")):
        if p.suffix in (".part", ".tmp") or not p.is_file():
            continue
        day = ad.day_of(p)
        if day and cfg.source.start <= day <= cfg.source.end:
            out.setdefault(day, p)
    return out


def ingest_day(source: str, day: str, src: Path, cfg_clean: Any, out_dir: Path, tmp: Path) -> dict[str, Any]:
    """Clean one day file and write `out_dir/date=<day>/part.parquet`."""
    t0 = time.time()
    df, st = ADAPTERS[source].ingest_file(src, cfg_clean, tmp / day)
    out = out_dir / f"date={day}" / "part.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(to_table(df), out.with_suffix(".tmp"), compression="zstd")
    out.with_suffix(".tmp").rename(out)
    return {"date": day, "status": "ok", "file": src.name, "secs": round(time.time() - t0, 1), **st}


def run(cfg: Config, workers: int = 1, force: bool = False) -> pd.DataFrame:
    """Ingest every raw day in the config's period that is not done yet; returns the manifest rows written."""
    files = raw_files(cfg)
    days = pd.date_range(cfg.source.start, cfg.source.end).strftime("%Y-%m-%d")
    missing = [d for d in days if d not in files]
    if missing:
        LOG.warning(
            "%d day(s) have no raw file (run `download` first?): %s",
            len(missing),
            ", ".join(missing[:10]) + (" …" if len(missing) > 10 else ""),
        )
    out_dir = cfg.pings_dir
    todo = {d: p for d, p in files.items() if force or not (out_dir / f"date={d}" / "part.parquet").exists()}
    LOG.info("%d raw day(s) found, %d to ingest into %s", len(files), len(todo), out_dir)
    rows = []
    tmp = cfg.source_dir / "_tmp"
    if workers <= 1:
        for d, p in todo.items():
            rows.append(_safe(cfg.source.name, d, p, cfg.clean, out_dir, tmp))
            _log_row(rows[-1], len(rows), len(todo))
    else:
        with ProcessPoolExecutor(workers) as ex:
            futs = {ex.submit(_safe, cfg.source.name, d, p, cfg.clean, out_dir, tmp): d for d, p in todo.items()}
            for f in as_completed(futs):
                rows.append(f.result())
                _log_row(rows[-1], len(rows), len(todo))
    man = pd.DataFrame(rows)
    if len(man):
        mpath = cfg.source_dir / "ingest_manifest.csv"
        old = pd.read_csv(mpath) if mpath.exists() else pd.DataFrame()
        pd.concat([old, man]).drop_duplicates("date", keep="last").sort_values("date").to_csv(mpath, index=False)
    return man


def _safe(source: str, day: str, src: Path, cfg_clean: Any, out_dir: Path, tmp: Path) -> dict[str, Any]:
    try:
        return ingest_day(source, day, src, cfg_clean, out_dir, tmp)
    except Exception as e:  # noqa: BLE001 - one bad day must not stop the rest
        return {"date": day, "status": "failed", "file": src.name, "error": f"{type(e).__name__}: {e}"[:300]}


def _log_row(r: dict[str, Any], k: int, n: int) -> None:
    if r["status"] == "ok":
        LOG.info(
            "[%d/%d] %s: %s rows kept of %s, %s ships, %.0f s",
            k,
            n,
            r["date"],
            f"{r.get('rows_kept', 0):,}",
            f"{r.get('rows_total', 0):,}",
            r.get("vessels"),
            r["secs"],
        )
    else:
        LOG.error("[%d/%d] %s failed: %s", k, n, r["date"], r.get("error"))
