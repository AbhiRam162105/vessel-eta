"""Plan downloads from the Danish Maritime Authority's AIS bucket.

The bucket (base_url in the config) is a public S3 bucket listed with S3's XML API. Checked December 2026:
* the current year's days are at the top level: `aisdk-YYYY-MM-DD.zip` (about 0.55–0.65 GB each);
* earlier years are under `YYYY/`: daily files from March 2024, monthly `YYYY/aisdk-YYYY-MM.zip` (15–20 GB) before that.
Monthly files are not handled: those days are logged as missing.
The listing's Size is used to check each download (its ETag is a multipart hash, not an MD5 of the file).
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass

import requests

NS = "{http://s3.amazonaws.com/doc/2006-03-01/}"


@dataclass
class Item:
    day: str
    url: str | None
    size: int | None
    note: str = ""


def list_keys(session: requests.Session, base_url: str, prefix: str, timeout: int = 60) -> dict[str, int]:
    """Key → size for every object under `prefix` (follows S3 pagination)."""
    out: dict[str, int] = {}
    marker = ""
    while True:
        r = session.get(f"{base_url}/", params={"prefix": prefix, "marker": marker}, timeout=timeout)
        r.raise_for_status()
        root = ET.fromstring(r.content)
        keys = []
        for c in root.iter(f"{NS}Contents"):
            k = c.findtext(f"{NS}Key")
            out[k] = int(c.findtext(f"{NS}Size") or 0)
            keys.append(k)
        if (root.findtext(f"{NS}IsTruncated") or "false").lower() != "true" or not keys:
            return out
        marker = root.findtext(f"{NS}NextMarker") or keys[-1]


def plan(session: requests.Session, base_url: str, days: list[str], timeout: int = 60) -> list[Item]:
    """For each day: the URL and size of its daily file, or why there is none."""
    years = sorted({d[:4] for d in days})
    keys: dict[str, int] = {}
    for prefix in ["aisdk-"] + [f"{y}/aisdk-{y}" for y in years]:
        keys.update(list_keys(session, base_url, prefix, timeout))
    items = []
    for d in days:
        y = d[:4]
        for k in (f"aisdk-{d}.zip", f"{y}/aisdk-{d}.zip"):
            if k in keys:
                items.append(Item(d, f"{base_url}/{k}", keys[k]))
                break
        else:
            monthly = f"{y}/aisdk-{d[:7]}.zip"
            note = (
                f"only in monthly file {monthly} ({keys[monthly] / 1e9:.1f} GB), not handled"
                if monthly in keys
                else "no file in the bucket"
            )
            items.append(Item(d, None, None, note))
    return items


def filename(day: str) -> str:
    return f"aisdk-{day}.zip"


def is_day(name: str) -> bool:
    return bool(re.fullmatch(r"aisdk-\d{4}-\d{2}-\d{2}\.zip", name))
