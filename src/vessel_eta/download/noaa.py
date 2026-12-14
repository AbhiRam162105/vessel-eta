"""Plan downloads from NOAA Marine Cadastre (AISDataHandler).

The URL template is in the config (`source.url_template`, with {y}, {m}, {d}); the US pipeline used
https://coast.noaa.gov/htdata/CMSP/AISDataHandler/{y}/AIS_{y}_{m}_{d}.zip for 2023. Sizes come from a HEAD request;
if the server does not answer one, `source.est_file_mb` is used for the disk estimate and no size check is made.
Not re-checked for 2025 when this was written (the index refused automated reads): if 2025 files moved or changed
extension, change the template; the reader accepts .zip, .csv, .csv.gz, .csv.zst and .parquet.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import PurePosixPath
from urllib.parse import urlparse

import requests

from ._http import head_size


@dataclass
class Item:
    day: str
    url: str | None
    size: int | None
    note: str = ""


def url_for(template: str, day: str) -> str:
    y, m, d = day.split("-")
    return template.format(y=y, m=m, d=d)


def plan(session: requests.Session, template: str, days: list[str], timeout: int = 30) -> list[Item]:
    if not template:
        raise ValueError("source.url_template is empty in the config")
    items = []
    for d in days:
        url = url_for(template, d)
        size = head_size(session, url, timeout)
        if size == -1:
            items.append(Item(d, None, None, f"404 at {url}"))
        else:
            items.append(Item(d, url, size, "" if size else "size unknown (no Content-Length)"))
    return items


def filename(url: str) -> str:
    return PurePosixPath(urlparse(url).path).name
