"""
Sprint 3 shared helpers: the layers a GIS analyst would build in QGIS, done in code so they
are repeatable for every palika.

  intake flow     catchment above each intake -> monsoon rainfall over it -> design flow Q
  flood zone      low ground next to rivers (HAND) + water seen by satellite since 1984 (JRC)
  command area    cropland a canal can reach by gravity -> irrigable hectares


"""
import csv
import gzip
import math
import os
import shutil
import sys
import urllib.request

import numpy as np
import rasterio
from rasterio.warp import reproject, Resampling
from rasterio.windows import from_bounds
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)                      # the prototype/ folder
sys.path.insert(0, os.path.join(ROOT, "sprint2"))
from s2_common import (CELL, MUTM84, PALIKAS, UTM, _grid_bounds_ll, make_grid,  # noqa: E402
                       mp, save_layer, warp_dem, warp_landcover)

# ---- settings: each is a design decision to justify in Chapter 3 -----------------------
DATA = os.path.join(ROOT, "data", "sprint3")
OUT = os.path.join(ROOT, "outputs", "sprint3")
SCHEMES = os.path.join(ROOT, "outputs", "sprint1", "gorkha_schemes.gpkg")
GORKHA_LL = (84.35, 27.75, 85.25, 28.80)  # lon/lat box around the district, with a margin
BUFFER_M = 3000.0                         # same buffer as sprint 1, so every scheme is inside

# intake flow
Q_SPEC_REF = 5.0          # l/s per km2 dry-season flow at the district's median rainfall.
                          # Still an ASSUMPTION: replace it with a gauged value (DHM station)
                          # or with the manual's method (flow_coefficients.csv)
DESIGN_SHARE = 0.85       # AEPC: design flow is at most 85% of the 11-month flow
SLOPE = 1 / 150           # canal gradient used in sprint 1

# flood zone
HAND_FLOOD_M = 5.0        # cells less than 5 m above the nearest stream count as flood-prone.
                          # Test 3 and 10 m too and report how the results change
JRC_BIG_RIVER = 50        # % of months water was seen: a river big enough to see from space

# command area
COMMAND_DIST_M = 500.0    # how far from the canal a field can be served by small channels
COMMAND_MAX_DROP_M = 150  # fields more than this far below the canal are left out
COMMAND_MAX_SLOPE = 35.0  # degrees: steeper ground is not farmed even on terraces
DUTY_LS_PER_HA = 1.5      # l/s per hectare irrigation demand. ASSUMPTION [check the manual]

CHIRPS_URL = ("https://data.chc.ucsb.edu/products/CHIRPS-2.0/global_monthly/tifs/"
              "chirps-v2.0.{y}.{m:02d}.tif.gz")
CHIRPS_YEARS = range(2001, 2021)          # 20 monsoons
MONSOON = (6, 7, 8, 9)                    # June to September
JRC_URL = ("https://storage.googleapis.com/global-surface-water/downloads2021/occurrence/"
           "occurrence_80E_30Nv1_4_2021.tif")
RAIN_TIF = os.path.join(DATA, "rain_monsoon_mm.tif")
JRC_TIF = os.path.join(DATA, "jrc_occurrence.tif")
LANDSLIDES = os.path.join(DATA, "landslides.gpkg")       # optional, see README
COEFFS = os.path.join(HERE, "flow_coefficients.csv")


# ---- downloads --------------------------------------------------------------------------
def clip_to_file(src_path, dst_path, bounds_ll=GORKHA_LL):
    """Save just the Gorkha window of a big geographic raster (works on URLs via /vsicurl/)."""
    with rasterio.open(src_path) as src:
        win = from_bounds(*bounds_ll, transform=src.transform).round_offsets().round_lengths()
        data = src.read(1, window=win)
        prof = src.profile | dict(width=data.shape[1], height=data.shape[0],
                                  transform=src.window_transform(win), compress="deflate",
                                  tiled=False)
        prof.pop("blockxsize", None), prof.pop("blockysize", None)
    tmp = os.path.join(os.path.dirname(dst_path), "_tmp_" + os.path.basename(dst_path))
    with rasterio.open(tmp, "w", **prof) as dst:
        dst.write(data, 1)
    os.replace(tmp, dst_path)


def download_chirps():
    """Mean June-September rainfall (mm) for 2001-2020 from CHIRPS v2.0 monthly (5 km).
    80 files of about 15 MB each; each is clipped to Gorkha and then deleted."""
    total, prof = None, None
    tmpdir = os.path.join(DATA, "_chirps")
    os.makedirs(tmpdir, exist_ok=True)
    for y in CHIRPS_YEARS:
        for m in MONSOON:
            gz = os.path.join(tmpdir, f"{y}{m:02d}.tif.gz")
            tif = gz[:-3]
            print(f"  CHIRPS {y}-{m:02d}")
            urllib.request.urlretrieve(CHIRPS_URL.format(y=y, m=m), gz + ".part")
            os.replace(gz + ".part", gz)
            with gzip.open(gz) as fin, open(tif, "wb") as fout:
                shutil.copyfileobj(fin, fout)
            with rasterio.open(tif) as src:
                win = from_bounds(*GORKHA_LL, transform=src.transform).round_offsets().round_lengths()
                a = src.read(1, window=win).astype(np.float64)
                a[a < 0] = np.nan                       # CHIRPS marks no data as -9999
                if prof is None:
                    prof = src.profile | dict(width=a.shape[1], height=a.shape[0],
                                              transform=src.window_transform(win),
                                              dtype="float32", nodata=np.nan, compress="deflate")
            total = a if total is None else total + a
            os.remove(gz), os.remove(tif)
    with rasterio.open(RAIN_TIF, "w", **prof) as dst:
        dst.write((total / len(CHIRPS_YEARS)).astype(np.float32), 1)
    shutil.rmtree(tmpdir)


# ---- one grid per palika ------------------------------------------------------------------
def warp_to_grid(path, transform, shape, resampling=Resampling.bilinear):
    """Put a raster from data/sprint3 onto the palika's 30 m UTM grid (NaN if it is missing)."""
    out = np.full(shape, np.nan, np.float32)
    if not os.path.exists(path):
        return out
    with rasterio.open(path) as src:
        reproject(rasterio.band(src, 1), out, dst_transform=transform, dst_crs=UTM,
                  dst_nodata=np.nan, resampling=resampling)
    return out


def d8_receivers(filled, cell=CELL):
    """D8 as in sprint 2's d8_fast, but also returns each cell's receiver (flat index, -1 at
    outlets). The receivers let us walk upstream to delineate a catchment."""
    rows, cols = filled.shape
    pad = np.pad(filled, 1, constant_values=np.inf)
    drops = np.stack([(filled - pad[1 + dr:1 + dr + rows, 1 + dc:1 + dc + cols])
                      / (cell * math.hypot(dr, dc)) for dr, dc in mp.NEIGHBOURS])
    k = drops.argmax(0)
    has = drops.max(0) > 0
    r, c = np.indices(filled.shape)
    dr = np.array([d[0] for d in mp.NEIGHBOURS])[k]
    dc = np.array([d[1] for d in mp.NEIGHBOURS])[k]
    receiver = np.where(has, (r + dr) * cols + (c + dc), -1).ravel()
    acc = [1.0] * filled.size
    rl = receiver.tolist()
    for idx in np.argsort(-filled, axis=None).tolist():      # highest cell first
        if rl[idx] >= 0:
            acc[rl[idx]] += acc[idx]
    area = (np.array(acc) * cell * cell / 1e6).reshape(filled.shape)
    return receiver, area


class Catchments:
    """Upstream look-up: for any cell, every cell that drains through it.
    (QGIS equivalent: GRASS r.water.outlet.)"""

    def __init__(self, receiver):
        self.order = np.argsort(receiver, kind="stable")
        self.start = np.searchsorted(receiver[self.order], np.arange(receiver.size))
        self.end = np.searchsorted(receiver[self.order], np.arange(receiver.size), side="right")

    def cells(self, outlet):
        out, stack = [outlet], [outlet]
        while stack:
            i = stack.pop()
            donors = self.order[self.start[i]:self.end[i]]
            out.extend(donors.tolist())
            stack.extend(donors.tolist())
        return np.array(out)


def palika_layers(poly_utm):
    """Every raster sprint 3 needs for one palika, on one 30 m grid."""
    xmin, ymin, xmax, ymax = poly_utm.total_bounds
    transform, shape = make_grid(xmin - BUFFER_M, ymin - BUFFER_M, xmax + BUFFER_M, ymax + BUFFER_M)
    dem = warp_dem(transform, shape).astype(np.float64)
    filled = mp.fill_depressions(dem)
    receiver, area = d8_receivers(filled)
    streams = area >= 1.0
    level, _ = mp.nearest_river_level(dem, streams, radius_cells=20, cell=CELL)
    hand = np.clip(np.where(np.isfinite(level), dem - level, 1000.0), -50, 1000)
    jrc = warp_to_grid(JRC_TIF, transform, shape, Resampling.max)
    flood = (hand < HAND_FLOOD_M) | (np.nan_to_num(jrc) > 0)
    _, slope_deg, _ = mp.slope_cost(dem, CELL)
    return dict(transform=transform, shape=shape, dem=dem, receiver=receiver, area=area,
                streams=streams, hand=hand, jrc=jrc, flood=flood, slope=slope_deg,
                rain=warp_to_grid(RAIN_TIF, transform, shape),
                crop=warp_landcover(transform, shape)["lc_crop"])


# ---- intake flow ----------------------------------------------------------------------------
def load_coefficients():
    """flow_coefficients.csv holds the regional formula from the AEPC design manual
    (Q = C * A^a * MWI^b, A = catchment km2, MWI = monsoon rainfall mm). Until you fill it in
    from the manual, the rainfall-scaled specific discharge below is used instead."""
    if not os.path.exists(COEFFS):
        return None
    with open(COEFFS) as fh:
        for row in csv.DictReader(fh):
            if row["target"] == "11-month flow" and all(row[k].strip() for k in ("C", "a", "b")):
                return {k: float(row[k]) for k in ("C", "a", "b")}
    return None


def design_flow_ls(area_km2, rain_mm, rain_ref_mm, coeffs):
    """Design flow in l/s and the method used, so every number in the results says where it
    came from."""
    if coeffs and np.isfinite(rain_mm):
        q11 = coeffs["C"] * area_km2 ** coeffs["a"] * rain_mm ** coeffs["b"] * 1000.0
        return DESIGN_SHARE * q11, "manual formula"
    if np.isfinite(rain_mm) and np.isfinite(rain_ref_mm):
        return DESIGN_SHARE * Q_SPEC_REF * area_km2 * rain_mm / rain_ref_mm, "rainfall-scaled"
    return DESIGN_SHARE * Q_SPEC_REF * area_km2, "placeholder (no rainfall data)"


# ---- command area ---------------------------------------------------------------------------
def command_area(L, path_rc, water_level):
    """Cells a gravity canal can irrigate: near the canal, below its water level, not too far
    below, not too steep, not flood-prone, not a stream. Returns a boolean mask.
    (QGIS equivalent: Buffer + Raster calculator.)"""
    canal = np.zeros(L["shape"], bool)
    W = np.full(L["shape"], np.nan)
    for (r, c), w in zip(path_rc, water_level):
        canal[r, c], W[r, c] = True, w
    dist, idx = ndimage.distance_transform_edt(~canal, return_indices=True)
    W_near = W[idx[0], idx[1]]
    below = L["dem"] < W_near - 1.0
    return ((dist * CELL <= COMMAND_DIST_M) & below & (L["dem"] > W_near - COMMAND_MAX_DROP_M)
            & (L["slope"] <= COMMAND_MAX_SLOPE) & ~L["flood"] & ~L["streams"] & ~canal)
