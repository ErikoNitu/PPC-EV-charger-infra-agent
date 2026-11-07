"""D6: residential population per H3 cell from GHSL GHS-POP R2023A (JRC, 2020 epoch, WGS84 3 arcsec).

Source: Global Human Settlement Layer, GHS-POP R2023A, epoch 2020, GLOBE, EPSG:4326, 3 arc-second (about 100 m).
Official page: https://human-settlement.emergency.copernicus.eu/ghs_pop2023.php
Bucket (managed by JRC, listed in the AWS Open Data registry): https://registry.opendata.aws/ghs-pop/
Licence: CC BY 4.0. Attribution: "GHSL gridded population estimates (GHS-POP), JRC / Copernicus EMS,
accessed 2026-11-07, https://registry.opendata.aws/ghs-pop". Records: data/manifest.yaml.

Output (`--out DIR/ghsl_population.parquet`): h3_id, city, population (persons per H3 cell, sum of the
pixels whose centre falls in the cell). Only `population` is owned by this fetcher; the other `cells`
columns come from D5 and the grid/charger sources and are merged by h3_id.

Reading the raster needs `rasterio` (imported lazily; `pip install -e ".[geo]"`). Tests do not need it:
they run on a synthetic pixel fixture and never touch the network.

By default (`--remote`, kept as an explicit flag) `main` reads only the city window of the bucket GeoTIFF over HTTP range requests (the file is internally
tiled, 512x512 blocks) instead of downloading all 12 GB. The global file's sha256 cannot be checked that way,
so the output is compared with the result of the full, checksum-verified run recorded in data/manifest.yaml
(VERIFIED_OUTPUTS); a mismatch is reported, not hidden.
"""
from __future__ import annotations

import argparse
import hashlib
import math
import shutil
import urllib.request
from pathlib import Path
from typing import Callable, Iterable

import h3
import pandas as pd
import yaml

SOURCE_URL = ("https://jrc-ghsl.s3.amazonaws.com/ghs-pop/r2023a/4326/3asec/2020/"
              "GHS_POP_E2020_GLOBE_R2023A_4326_3ss_V1_0.tif")
RASTER_NAME = "GHS_POP_E2020_GLOBE_R2023A_4326_3ss_V1_0.tif"
EXPECTED_SIZE = 12_047_498_632
EXPECTED_SHA256 = "e4420c488de9483bc93498f5718367d71a9f85f72c8f94f33f495252cecd2561"
USER_AGENT = "gridsight-hackathon/0.1 (data-fetch workflow)"
OUT_NAME = "ghsl_population.parquet"
# Output of the full, checksum-verified run (data/manifest.yaml, ghsl_population_ghs_pop_r2023a.run)
VERIFIED_OUTPUTS = {("bucharest", (44.33, 25.97, 44.55, 26.23), 8): (687, 2076164)}

Downloader = Callable[[str, Path], None]


def _download(url: str, dest: Path) -> None:
    """Stream the file to dest. HTTPS only, fixed JRC bucket URL from SOURCE_URL."""
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=300) as r, open(dest, "wb") as f:  # noqa: S310 (fixed https URL)
        shutil.copyfileobj(r, f, length=16 * 1024 * 1024)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(16 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_raster(path: Path, *, url: str = SOURCE_URL, sha256: str = EXPECTED_SHA256,
                  download: Downloader = _download) -> Path:
    """Return path to the raster, downloading it once. A file whose sha256 matches is reused."""
    if sha256 == "TBD":
        raise RuntimeError("EXPECTED_SHA256 is not set; the raster cannot be verified")
    if path.exists() and sha256_file(path) == sha256:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    download(url, tmp)
    got = sha256_file(tmp)
    if got != sha256:
        tmp.unlink(missing_ok=True)
        raise ValueError(f"sha256 mismatch for {url}: expected {sha256}, got {got}")
    tmp.replace(path)
    return path


def cells_for_bbox(bbox, res: int) -> set[str]:
    s, w, n, e = bbox
    return set(h3.polygon_to_cells(h3.LatLngPoly([(s, w), (s, e), (n, e), (n, w)]), res))


def read_window(raster: Path, bbox) -> tuple[list[float], list[float], list[float]]:
    """Pixel-centre lat, lon and population for the raster window covering bbox (rasterio)."""
    import numpy as np
    import rasterio
    from rasterio.windows import from_bounds

    s, w, n, e = bbox
    with rasterio.open(raster) as src:
        win = from_bounds(w, s, e, n, transform=src.transform).round_offsets().round_lengths()
        arr = src.read(1, window=win, masked=False).astype("float64")
        tr = src.window_transform(win)
        nodata = src.nodata
    rr, cc = np.mgrid[0:arr.shape[0], 0:arr.shape[1]]
    xs = tr.c + tr.a * (cc + 0.5) + tr.b * (rr + 0.5)
    ys = tr.f + tr.d * (cc + 0.5) + tr.e * (rr + 0.5)
    vals = arr.ravel()
    if nodata is not None:
        vals = np.where(vals == nodata, np.nan, vals)
    return ys.ravel().tolist(), xs.ravel().tolist(), vals.tolist()


def aggregate(city: str, bbox, res: int, lats: Iterable[float], lons: Iterable[float],
              pop: Iterable[float]) -> pd.DataFrame:
    """Sum pixel population into H3 cells. One row per cell touched by the bbox, zero where empty.

    Pixels outside bbox and pixels with nodata (NaN, negative) are dropped. Population is never
    rescaled, so the total of the output equals the total of the valid pixels inside the bbox.
    """
    s, w, n, e = bbox
    totals: dict[str, float] = {}
    for lat, lon, v in zip(lats, lons, pop):
        if not (s <= lat <= n and w <= lon <= e):
            continue
        if v is None or not math.isfinite(v) or v <= 0:
            continue
        cell = h3.latlng_to_cell(lat, lon, res)
        totals[cell] = totals.get(cell, 0.0) + v
    cells = sorted(cells_for_bbox(bbox, res) | set(totals))
    return pd.DataFrame({"h3_id": cells, "city": city,
                         "population": [float(totals.get(c, 0.0)) for c in cells]})


def fetch(city: str, bbox, res: int, raster: Path, sha256: str = EXPECTED_SHA256,
          download: Downloader = _download) -> pd.DataFrame:
    """Ensure the raster is present and verified, then aggregate its window over bbox."""
    path = ensure_raster(raster, sha256=sha256, download=download)
    lats, lons, pop = read_window(path, bbox)
    return aggregate(city, bbox, res, lats, lons, pop)


def fetch_remote(city: str, bbox, res: int, url: str = SOURCE_URL) -> pd.DataFrame:
    """Aggregate the bbox window read remotely (GDAL /vsicurl/ range requests); no full download."""
    lats, lons, pop = read_window(f"/vsicurl/{url}", bbox)
    return aggregate(city, bbox, res, lats, lons, pop)


def verify_against_full_run(df: pd.DataFrame, city: str, bbox, res: int) -> str:
    """Compare row count and total population with the recorded full run; returns a status line."""
    ref = VERIFIED_OUTPUTS.get((city, tuple(float(x) for x in bbox), int(res)))
    if ref is None:
        return "no recorded full run for this city/bbox/resolution; output not cross-checked"
    rows, total = len(df), round(float(df.population.sum()))
    if (rows, total) != ref:
        raise ValueError(f"remote read gives {rows} rows / {total} people; the verified full run gave {ref}")
    return f"matches the verified full run ({rows} rows, {total} people)"


def check_contract(df: pd.DataFrame) -> pd.DataFrame:
    """Validate against the `cells` contract; columns owned by other fetchers get neutral placeholders."""
    from gridsight.contracts.schemas import validate
    full = df.assign(poi_retail=0.0, poi_office=0.0, poi_restaurant=0.0, poi_parking=0.0,
                     road_density=0.0, dist_main_road_m=0.0, existing_chargers=0,
                     existing_power_kw=0.0, label_kwh=float("nan"))
    validate("cells", full)
    return df


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--config", default="configs/default.yaml", type=Path)
    ap.add_argument("--raster", default=Path("data/raw/ghsl") / RASTER_NAME, type=Path)
    ap.add_argument("--remote", action="store_true", default=True,
                    help="read only the city window over HTTP (default; no 12 GB download)")
    ap.add_argument("--download", dest="remote", action="store_false",
                    help="download and sha256-verify the full 12 GB raster first")
    a = ap.parse_args(argv)
    cfg = yaml.safe_load(a.config.read_text())
    if a.remote:
        df = check_contract(fetch_remote(cfg["city"], cfg["bbox"], cfg["h3_resolution"]))
        print("population_ghsl (remote):", verify_against_full_run(df, cfg["city"], cfg["bbox"], cfg["h3_resolution"]))
    else:
        df = check_contract(fetch(cfg["city"], cfg["bbox"], cfg["h3_resolution"], a.raster))
    a.out.mkdir(parents=True, exist_ok=True)
    target = a.out / OUT_NAME
    df.to_parquet(target, index=False)
    print(f"population_ghsl: {len(df)} rows, total population {df.population.sum():.0f}, "
          f"sha256 {sha256_file(target)}")


if __name__ == "__main__":
    main()
