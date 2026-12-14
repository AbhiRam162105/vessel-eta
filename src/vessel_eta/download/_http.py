"""HTTP download with retries, a .part file and a size check."""

from __future__ import annotations

import logging
import time
from pathlib import Path

import requests

LOG = logging.getLogger(__name__)
CHUNK = 1 << 22


class SizeMismatch(IOError):
    pass


def fetch(session: requests.Session, url: str, dest: Path, expected_size: int | None, retries: int = 3, timeout: int = 120) -> int:
    """Download `url` to `dest` (via dest.part); retry on failure; fail if the size differs from `expected_size`."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    last: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            with session.get(url, stream=True, timeout=timeout) as r:
                if r.status_code == 404:
                    raise FileNotFoundError(url)
                r.raise_for_status()
                n = 0
                with open(part, "wb") as fh:
                    for chunk in r.iter_content(CHUNK):
                        fh.write(chunk)
                        n += len(chunk)
            if expected_size is not None and n != expected_size:
                raise SizeMismatch(f"{url}: got {n:,} bytes, expected {expected_size:,}")
            part.rename(dest)
            return n
        except FileNotFoundError:
            part.unlink(missing_ok=True)
            raise
        except (requests.RequestException, SizeMismatch, OSError) as e:
            last = e
            part.unlink(missing_ok=True)
            LOG.warning("attempt %d/%d failed for %s: %s", attempt, retries, url, e)
            if attempt < retries:
                time.sleep(min(60, 5 * 2 ** (attempt - 1)))
    raise RuntimeError(f"gave up on {url} after {retries} attempts: {last}")


def head_size(session: requests.Session, url: str, timeout: int = 30) -> int | None:
    """Content-Length from a HEAD request, or None (unknown / missing)."""
    try:
        r = session.head(url, timeout=timeout, allow_redirects=True)
        if r.status_code == 404:
            return -1
        r.raise_for_status()
        v = r.headers.get("Content-Length")
        return int(v) if v else None
    except requests.RequestException:
        return None
