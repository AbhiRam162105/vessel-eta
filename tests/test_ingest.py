"""Ingest: DMA and NOAA adapters map to one clean schema; config and download guards."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import requests

from vessel_eta import download
from vessel_eta import synthetic as S
from vessel_eta.config import CleanCfg, Config, SourceCfg, load_config
from vessel_eta.features.reported_eta import parse_mmddhhmm
from vessel_eta.ingest import dma, noaa
from vessel_eta.ingest.schema import validate


def test_dma_day_is_clean(raw_root: Path, world) -> None:
    src = sorted((raw_root / "data" / "raw" / "dma").glob("aisdk-*.zip"))[0]
    df, st = dma.ingest_file(src, CleanCfg(), raw_root / "_t")
    assert validate(df) == []
    assert set(df.mmsi) <= {s.mmsi for s in S.default_ships()} - {219000090, 219000091}  # passenger and class B gone
    assert 12345 not in set(df.mmsi) and not ((df.lat == 0) & (df.lon == 0)).any()
    assert not (df.sog >= 102.2).any()
    assert not df.duplicated(["mmsi", "ts"]).any()
    assert df.eta_reported.notna().any() and df.destination.notna().any()
    assert not df.assign(b=df.ts.dt.floor("60s")).duplicated(["mmsi", "b"]).any()  # thinned to one per minute
    assert st["bad_mmsi"] >= 1 and st["duplicates"] + st.get("spikes", 0) >= 0
    assert df.h3_7.notna().all() and df.h3_6.notna().all()


def test_spike_removed(ingested: Config) -> None:
    p = pd.read_parquet(ingested.pings_dir)
    s = p[p.mmsi == 219000003].sort_values("ts")
    jump = (s.lat.diff().abs() > 0.3).sum()
    assert jump == 0


@pytest.mark.parametrize("layout", ["2023", "2025"])
def test_noaa_layouts(tmp_path: Path, world, layout: str) -> None:
    rows = world.rows[pd.to_datetime(world.rows["# Timestamp"], format="%d/%m/%Y %H:%M:%S").dt.day == 1]
    d = S.noaa_frame(rows, layout)
    cfg = CleanCfg(keep_ship_types=[70, 80], thin_sec=None, carry_forward=False)
    if layout == "2023":
        p = tmp_path / "AIS_2026_09_01.zip"
        with zipfile.ZipFile(p, "w") as z:
            buf = io.StringIO()
            d.to_csv(buf, index=False)
            z.writestr("AIS_2026_09_01.csv", buf.getvalue())
    else:
        p = tmp_path / "ais-2026-09-01.parquet"
        d.to_parquet(p, index=False)
    out, st = noaa.ingest_file(p, cfg)
    assert noaa.day_of(p) == "2026-09-01"
    assert validate(out) == []
    assert out.heading.isna().all()  # 511 / missing → null
    assert out.destination.isna().all() and out.eta_reported.isna().all()
    assert 219000090 not in set(out.mmsi) and 219000091 not in set(out.mmsi)
    assert out.lat.between(55, 57).all() and out.lon.between(10, 12).all()


def test_noaa_layouts_agree(tmp_path: Path, world) -> None:
    rows = world.rows.iloc[:3000]
    cfg = CleanCfg(thin_sec=None, carry_forward=False)
    outs = []
    for layout in ("2023", "2025"):
        p = tmp_path / f"AIS_2026_09_01_{layout}.parquet"
        S.noaa_frame(rows, layout).to_parquet(p, index=False)
        outs.append(noaa.ingest_file(p, cfg)[0].sort_values(["mmsi", "ts"]).reset_index(drop=True))
    pd.testing.assert_frame_equal(outs[0][["mmsi", "ts", "lat", "lon"]], outs[1][["mmsi", "ts", "lat", "lon"]])


def test_noaa_missing_columns(tmp_path: Path) -> None:
    p = tmp_path / "x.csv"
    pd.DataFrame({"foo": [1], "bar": [2]}).to_csv(p, index=False)
    with pytest.raises(ValueError, match="ALIASES"):
        noaa.read_raw(p)


def test_mmddhhmm_year_rollover() -> None:
    ref = pd.Series(pd.to_datetime(["2026-12-30 10:00", "2026-06-01 00:00", "2026-01-02 00:00", "2026-06-01 00:00"]))
    code = pd.Series(["01021200", "06051830", "12300000", "00002460"])
    out = parse_mmddhhmm(code, ref)
    assert out[0] == pd.Timestamp("2027-01-02 12:00")
    assert out[1] == pd.Timestamp("2026-06-05 18:30")
    assert out[2] == pd.Timestamp("2025-12-30 00:00")
    assert pd.isna(out[3])


def test_config_rejects_unknown_keys(tmp_path: Path) -> None:
    p = tmp_path / "c.yaml"
    p.write_text("modle: {rounds: 5}\n")
    with pytest.raises(ValueError, match="unknown key"):
        load_config(p)
    p.write_text("labels: {target: berth}\n")
    with pytest.raises(ValueError, match="not one of"):
        load_config(p)


class _Resp:
    def __init__(self, content: bytes = b"", status: int = 200, headers: dict | None = None):
        self.content, self.status_code, self.headers = content, status, headers or {}

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError(str(self.status_code))

    def iter_content(self, n: int):
        yield self.content

    def __enter__(self):
        return self

    def __exit__(self, *a) -> None:
        return None


class FakeBucket:
    """Answers S3 listings for two daily keys, serves their bytes; anything else is 404."""

    def __init__(self, files: dict[str, bytes]):
        self.files, self.gets = files, []

    def get(self, url: str, params: dict | None = None, stream: bool = False, timeout: int = 0) -> _Resp:
        if params is not None:
            keys = [k for k in self.files if k.startswith(params["prefix"])]
            body = "".join(f"<Contents><Key>{k}</Key><Size>{len(self.files[k])}</Size></Contents>" for k in keys)
            xml = f'<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/"><IsTruncated>false</IsTruncated>{body}</ListBucketResult>'
            return _Resp(xml.encode())
        self.gets.append(url)
        key = url.split("/", 3)[-1]
        return _Resp(self.files[key]) if key in self.files else _Resp(status=404)


def test_download_skips_existing_and_logs_missing(tmp_path: Path) -> None:
    files = {"aisdk-2026-09-01.zip": b"x" * 10, "aisdk-2026-09-02.zip": b"y" * 20}
    s = FakeBucket(files)
    src = SourceCfg(name="dma", base_url="http://bucket")
    res = download.run(src, "2026-09-01", "2026-09-03", tmp_path, session=s)  # type: ignore[arg-type]
    assert (res.downloaded, res.missing, res.failed) == (2, 1, 0)
    assert (tmp_path / "aisdk-2026-09-02.zip").read_bytes() == b"y" * 20
    log = pd.read_csv(tmp_path / "download_log.csv")
    assert set(log.status) == {"ok", "missing"}
    s.gets.clear()
    res = download.run(src, "2026-09-01", "2026-09-03", tmp_path, session=s)  # type: ignore[arg-type]
    assert res.skipped == 2 and res.downloaded == 0 and not s.gets


def test_download_needs_yes_when_large(tmp_path: Path) -> None:
    s = FakeBucket({"aisdk-2026-09-01.zip": b"x" * 10})
    src = SourceCfg(name="dma", base_url="http://bucket", confirm_above_gb=0.0)
    with pytest.raises(download.NeedsConfirmation):
        download.run(src, "2026-09-01", "2026-09-01", tmp_path, session=s)  # type: ignore[arg-type]
    assert download.run(src, "2026-09-01", "2026-09-01", tmp_path, yes=True, session=s).downloaded == 1  # type: ignore[arg-type]


def test_ingest_manifest(ingested: Config) -> None:
    man = pd.read_csv(ingested.source_dir / "ingest_manifest.csv")
    assert len(man) == 8 and (man.status == "ok").all()
    assert np.isclose(man.rows_kept.sum(), len(pd.read_parquet(ingested.pings_dir)))
