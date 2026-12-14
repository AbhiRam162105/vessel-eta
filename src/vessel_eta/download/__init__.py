"""Download stage: fetch raw daily files into the raw folder, resumable."""

from __future__ import annotations

import csv
import logging
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import requests

from ..config import SourceCfg
from . import dma, noaa
from ._http import fetch

LOG = logging.getLogger(__name__)


class NeedsConfirmation(Exception):
    """Raised when a download is bigger than `confirm_above_gb` and --yes was not given."""

    def __init__(self, n_files: int, gb: float, free_gb: float):
        self.n_files, self.gb, self.free_gb = n_files, gb, free_gb
        super().__init__(f"{n_files} file(s), about {gb:.1f} GB to download ({free_gb:.0f} GB free); rerun with --yes to continue")


@dataclass
class Result:
    downloaded: int
    skipped: int
    missing: int
    failed: int
    log: Path


def _session() -> requests.Session:
    s = requests.Session()
    s.headers["User-Agent"] = "vessel-eta downloader (python-requests)"
    return s


def run(src: SourceCfg, start: str, end: str, out: Path, yes: bool = False, session: requests.Session | None = None) -> Result:
    """Download every day in [start, end] not already in `out`; log missing days and carry on."""
    s = session or _session()
    days = list(pd.date_range(start, end).strftime("%Y-%m-%d"))
    out.mkdir(parents=True, exist_ok=True)
    if src.name == "dma":
        items = [(i, dma.filename(i.day)) for i in dma.plan(s, src.base_url, days, src.timeout_s)]
    else:
        items = [(i, noaa.filename(i.url) if i.url else f"{i.day}.missing") for i in noaa.plan(s, src.url_template, days)]
    have = {
        (out / name) for i, name in items if i.url and (out / name).exists() and (i.size is None or (out / name).stat().st_size == i.size)
    }
    todo = [(i, n) for i, n in items if i.url and (out / n) not in have]
    est = sum((i.size if i.size else src.est_file_mb * 1e6) for i, _ in todo) / 1e9
    free = shutil.disk_usage(out).free / 1e9
    LOG.info(
        "%d day(s): %d already here, %d to download (about %.1f GB; %.0f GB free), %d without a file",
        len(days),
        len(have),
        len(todo),
        est,
        free,
        sum(1 for i, _ in items if not i.url),
    )
    if todo and est > src.confirm_above_gb and not yes:
        raise NeedsConfirmation(len(todo), est, free)
    if est > free:
        raise OSError(f"not enough disk: need about {est:.1f} GB, {free:.0f} GB free in {out}")

    log_path = out / "download_log.csv"
    new = not log_path.exists()
    n_ok = n_fail = 0
    with open(log_path, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["time", "day", "file", "status", "bytes", "note"])
        if new:
            w.writeheader()
        now = lambda: time.strftime("%Y-%m-%d %H:%M:%S")  # noqa: E731
        for i, _name in items:
            if not i.url:
                w.writerow({"time": now(), "day": i.day, "file": "", "status": "missing", "bytes": "", "note": i.note})
                LOG.warning("%s: %s", i.day, i.note)
        for k, (i, name) in enumerate(todo, 1):
            t0 = time.time()
            try:
                n = fetch(s, i.url, out / name, i.size, src.retries, src.timeout_s)
                n_ok += 1
                w.writerow({"time": now(), "day": i.day, "file": name, "status": "ok", "bytes": n, "note": i.note})
                LOG.info("[%d/%d] %s %.0f MB in %.0f s", k, len(todo), name, n / 1e6, time.time() - t0)
            except Exception as e:  # noqa: BLE001 - log and carry on with the other days
                n_fail += 1
                w.writerow({"time": now(), "day": i.day, "file": name, "status": "failed", "bytes": "", "note": str(e)[:300]})
                LOG.error("[%d/%d] %s failed: %s", k, len(todo), name, e)
            fh.flush()
    return Result(n_ok, len(have), sum(1 for i, _ in items if not i.url), n_fail, log_path)
