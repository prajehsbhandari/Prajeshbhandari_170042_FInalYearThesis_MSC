"""
Sprint 2 shared helpers: settings, downloads, putting rasters on one UTM grid, and the
terrain and land-cover features the Random Forest learns from.

change it; you must be able to explain every function. Declare AI assistance as your college
requires.
"""
import math
import os
import shutil
import sys
import tempfile
import urllib.request

import numpy as np
import rasterio
from rasterio.features import rasterize
from rasterio.transform import from_origin
from rasterio.warp import reproject, transform_bounds, Resampling
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)                      # the prototype/ folder
sys.path.insert(0, ROOT)
import mhp_proto as mp                            # noqa: E402  (sprint 1 library)

# ---- settings: each is a design decision to justify in Chapter 3 -----------------------
DATA = os.path.join(ROOT, "data")
OUT = os.path.join(ROOT, "outputs", "sprint2")
REGION = (83.5, 27.6, 86.0, 29.0)        # lon/lat box: Gorkha plus neighbouring hill districts
UTM = "EPSG:32645"                       # UTM 45N, metres
CELL = 30.0                              # metres, the Copernicus GLO-30 resolution
OVERTURE_RELEASE = "2026-09-23.1"        # Overture Maps release (OSM-derived water features)
CLUSTER_BUFFER = 2000.0                  # m around canals when cutting feature windows
NEG_PER_POS = 3                          # background cells sampled per canal cell
NEG_MIN_DIST = 90.0                      # m: background cells must be this far from any canal
SEED = 42

# Nepal MUTM 84E on Everest 1830 + datum shift (see ../load_local_levels.py)
MUTM84 = ("+proj=tmerc +lat_0=0 +lon_0=84 +k=0.9999 +x_0=500000 +y_0=0 "
          "+a=6377276.345 +rf=300.8017 +towgs84=293.17,726.18,245.36,0,0,0,0 +units=m +no_defs")
PALIKAS = os.path.join(os.path.dirname(ROOT), "data", "local_level", "local_level.shp")

FEATURES = ["slope_deg", "eastness", "northness", "curvature", "tpi_150", "tpi_510",
            "roughness", "relief_1km", "log_area_km2", "twi", "dist_stream_m", "hand_m",
            "lc_crop", "lc_tree", "lc_grass_shrub", "lc_built", "lc_bare"]
# Absolute elevation is left out on purpose: it would let the model memorise *where* the
# mapped canals are instead of learning *what terrain* canals are built on.

WORLDCOVER = {"lc_tree": [10], "lc_grass_shrub": [20, 30], "lc_crop": [40],
              "lc_built": [50], "lc_bare": [60]}


# ---- downloads ----------------------------------------------------------------------------
def _download(url, path):
    if os.path.exists(path):
        return path
    os.makedirs(os.path.dirname(path), exist_ok=True)
    print(f"  downloading {url}")
    urllib.request.urlretrieve(url, path + ".part")   # no half-written files if it fails
    os.replace(path + ".part", path)
    return path


def dem_tiles(bounds_ll):
    """Copernicus GLO-30 1x1 degree tiles (public AWS bucket) covering lon/lat bounds."""
    w, s, e, n = bounds_ll
    paths = []
    for lat in range(math.floor(s), math.ceil(n)):
        for lon in range(math.floor(w), math.ceil(e)):
            name = f"Copernicus_DSM_COG_10_N{lat:02d}_00_E{lon:03d}_00_DEM"
            paths.append(_download(f"https://copernicus-dem-30m.s3.amazonaws.com/{name}/{name}.tif",
                                   os.path.join(DATA, f"cop30_N{lat:02d}_E{lon:03d}.tif")))
    return paths


def worldcover_tiles(bounds_ll):
    """ESA WorldCover 2021 (10 m land cover) 3x3 degree tiles covering lon/lat bounds."""
    w, s, e, n = bounds_ll
    paths = []
    for lat in range(3 * math.floor(s / 3), math.ceil(n), 3):
        for lon in range(3 * math.floor(w / 3), math.ceil(e), 3):
            name = f"ESA_WorldCover_10m_2021_v200_N{lat:02d}E{lon:03d}_Map.tif"
            paths.append(_download(
                f"https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/{name}",
                os.path.join(DATA, "worldcover", name)))
    return paths


def save_layer(gdf, path):
    """Write GeoPackage via a temp folder (synced folders can't host SQLite directly)."""
    tmp = os.path.join(tempfile.gettempdir(), os.path.basename(path))
    if os.path.exists(tmp):
        os.remove(tmp)
    gdf.to_file(tmp, driver="GPKG")
    shutil.copy(tmp, path)


# ---- one UTM grid for everything ------------------------------------------------------------
def make_grid(xmin, ymin, xmax, ymax):
    """Snap UTM bounds to the 30 m lattice so every window lines up with every other."""
    xmin, ymin = math.floor(xmin / CELL) * CELL, math.floor(ymin / CELL) * CELL
    xmax, ymax = math.ceil(xmax / CELL) * CELL, math.ceil(ymax / CELL) * CELL
    shape = (int((ymax - ymin) / CELL), int((xmax - xmin) / CELL))
    return from_origin(xmin, ymax, CELL, CELL), shape


def _grid_bounds_ll(transform, shape, margin=0.01):
    xmin, ymax = transform.c, transform.f
    xmax, ymin = xmin + shape[1] * CELL, ymax - shape[0] * CELL
    w, s, e, n = transform_bounds(UTM, "EPSG:4326", xmin, ymin, xmax, ymax)
    return w - margin, s - margin, e + margin, n + margin


def warp_dem(transform, shape):
    """Mosaic + reproject the DEM tiles onto the grid (bilinear)."""
    out = np.full(shape, np.nan, np.float32)
    for p in dem_tiles(_grid_bounds_ll(transform, shape)):
        tmp = np.full(shape, np.nan, np.float32)
        with rasterio.open(p) as src:
            reproject(rasterio.band(src, 1), tmp, dst_transform=transform, dst_crs=UTM,
                      dst_nodata=np.nan, resampling=Resampling.bilinear)
        out = np.where(np.isnan(out), tmp, out)
    if np.isnan(out).any():                       # gaps (should be rare): nearest valid value
        idx = ndimage.distance_transform_edt(np.isnan(out), return_distances=False,
                                             return_indices=True)
        out = out[tuple(idx)]
    return out


def warp_landcover(transform, shape):
    """Fraction of each 30 m cell covered by each land-cover group (from 10 m pixels)."""
    w, s, e, n = _grid_bounds_ll(transform, shape)
    fracs = {k: np.full(shape, np.nan, np.float32) for k in WORLDCOVER}
    for p in worldcover_tiles((w, s, e, n)):
        with rasterio.open(p) as src:
            win = rasterio.windows.from_bounds(w, s, e, n, src.transform).round_offsets().round_lengths()
            win = win.intersection(rasterio.windows.Window(0, 0, src.width, src.height))
            if win.width < 1 or win.height < 1:
                continue
            cls = src.read(1, window=win)
            src_tr = src.window_transform(win)
            for k, codes in WORLDCOVER.items():
                tmp = np.full(shape, np.nan, np.float32)
                reproject(np.isin(cls, codes).astype(np.float32), tmp, src_transform=src_tr,
                          src_crs=src.crs, dst_transform=transform, dst_crs=UTM,
                          dst_nodata=np.nan, resampling=Resampling.average)
                fracs[k] = np.where(np.isnan(fracs[k]), tmp, fracs[k])
    return {k: np.nan_to_num(v, nan=0.0) for k, v in fracs.items()}


# ---- hydrology and terrain features ---------------------------------------------------------
def d8_fast(filled, cell=CELL, weight=None):
    """Vectorised D8 (same result as mp.d8_flow, much faster). Returns catchment area in km2.
    weight (optional, same shape, 0..1): count only part of each cell, e.g. weight = dem < 3000
    gives the catchment area below 3000 m that the Hydest flood method needs (sprint 5)."""
    rows, cols = filled.shape
    pad = np.pad(filled, 1, constant_values=np.inf)
    drops = np.stack([(filled - pad[1 + dr:1 + dr + rows, 1 + dc:1 + dc + cols])
                      / (cell * math.hypot(dr, dc)) for dr, dc in mp.NEIGHBOURS])
    k = drops.argmax(0)
    has = drops.max(0) > 0
    r, c = np.indices(filled.shape)
    dr = np.array([d[0] for d in mp.NEIGHBOURS])[k]
    dc = np.array([d[1] for d in mp.NEIGHBOURS])[k]
    receiver = np.where(has, (r + dr) * cols + (c + dc), -1).ravel().tolist()
    acc = [1.0] * filled.size if weight is None else np.asarray(weight, dtype=float).ravel().tolist()
    for idx in np.argsort(-filled, axis=None).tolist():      # highest cell first
        rcv = receiver[idx]
        if rcv >= 0:
            acc[rcv] += acc[idx]
    return (np.array(acc) * cell * cell / 1e6).reshape(filled.shape)


def terrain_features(dem):
    """Every terrain feature in FEATURES, as arrays the size of the DEM."""
    f = {}
    gy, gx = np.gradient(dem, CELL)
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))
    aspect = np.arctan2(-gx, gy)                  # direction the slope faces (rows run south)
    f["slope_deg"] = slope
    f["eastness"], f["northness"] = np.sin(aspect), np.cos(aspect)
    gyy, _ = np.gradient(gy, CELL)
    _, gxx = np.gradient(gx, CELL)
    f["curvature"] = -(gxx + gyy) * 100           # + = convex ridge, - = concave hollow
    f["tpi_150"] = dem - ndimage.uniform_filter(dem, 5)
    f["tpi_510"] = dem - ndimage.uniform_filter(dem, 17)
    m, m2 = ndimage.uniform_filter(dem, 3), ndimage.uniform_filter(dem * dem, 3)
    f["roughness"] = np.sqrt(np.maximum(m2 - m * m, 0))
    f["relief_1km"] = ndimage.maximum_filter(dem, 33) - ndimage.minimum_filter(dem, 33)

    filled = mp.fill_depressions(dem)
    area = d8_fast(filled)
    streams = area >= 1.0
    f["log_area_km2"] = np.log10(area)
    f["twi"] = np.log(area * 1e6 / CELL / np.tan(np.radians(np.maximum(slope, 0.5))))
    f["dist_stream_m"] = ndimage.distance_transform_edt(~streams) * CELL
    level, _ = mp.nearest_river_level(dem, streams, radius_cells=20, cell=CELL)
    f["hand_m"] = np.clip(np.where(np.isfinite(level), dem - level, 1000.0), -50, 1000)
    return f, filled, area, streams


def cluster_window(bounds_utm, buffer=CLUSTER_BUFFER):
    """Everything sprint 2 needs for one window: grid, DEM, features, streams."""
    xmin, ymin, xmax, ymax = bounds_utm
    transform, shape = make_grid(xmin - buffer, ymin - buffer, xmax + buffer, ymax + buffer)
    dem = warp_dem(transform, shape).astype(np.float64)
    feats, filled, area, streams = terrain_features(dem)
    feats.update(warp_landcover(transform, shape))
    return dict(transform=transform, shape=shape, dem=dem, feats=feats, area=area,
                streams=streams)


def feature_matrix(win, rows=None, cols=None):
    """Stack features into a (n_cells, n_features) matrix, for all cells or selected ones."""
    if rows is None:
        return np.column_stack([win["feats"][k].ravel() for k in FEATURES]).astype(np.float32)
    return np.column_stack([win["feats"][k][rows, cols] for k in FEATURES]).astype(np.float32)


def burn_lines(geoms, transform, shape):
    """Raster mask of the cells a set of lines passes through."""
    if len(geoms) == 0:
        return np.zeros(shape, bool)
    return rasterize([(g, 1) for g in geoms], out_shape=shape, transform=transform,
                     all_touched=True, dtype="uint8").astype(bool)


def clusters_of(gdf_utm, buffer=CLUSTER_BUFFER):
    """Group canals whose buffered boxes overlap (union-find). Clusters are >= 2*buffer apart,
    which makes them natural blocks for spatial cross-validation."""
    b = gdf_utm.geometry.bounds.values
    n = len(b)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i in range(n):
        for j in range(i + 1, n):
            if (b[i, 0] - buffer <= b[j, 2] + buffer and b[j, 0] - buffer <= b[i, 2] + buffer and
                    b[i, 1] - buffer <= b[j, 3] + buffer and b[j, 1] - buffer <= b[i, 3] + buffer):
                parent[find(i)] = find(j)
    roots = [find(i) for i in range(n)]
    ids = {r: k for k, r in enumerate(sorted(set(roots)))}
    return np.array([ids[r] for r in roots])
