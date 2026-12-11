"""
Sprint 1: screen every Gorkha palika for gravity-fed micro-hydro schemes (baseline cost).

Written by Claude (AI) as a research assistant. Run it, read it, change it; you must be able
to explain every step in your viva. Declare AI assistance as your college requires.

What it does, per palika:
  1. download the Copernicus GLO-30 tiles it needs (once) and mosaic them
  2. clip palika + buffer, reproject to UTM 45N at 30 m
  3. fill pits -> D8 flow -> streams
  4. pick candidate intakes on micro-hydro-sized streams INSIDE the palika
  5. gravity-constrained routing from each intake (mhp_proto.gravity_route)
  6. best forebay -> head -> power
  7. save schemes as GIS layers (open them in QGIS) + a CSV + a map

Usage:
  python screen_palikas.py                 # all 11 Gorkha palikas
  python screen_palikas.py Siranchok Ajirkot

ASSUMPTION TO REPLACE: Q_SPEC (dry-season specific discharge) is a placeholder.
The baseline cost (slope_cost) is what Sprint 2's Random Forest will replace.
"""
import math
import os
import shutil
import sys
import tempfile
import time
import urllib.request

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import geometry_mask
from rasterio.merge import merge
from rasterio.transform import xy
from rasterio.warp import calculate_default_transform, reproject, Resampling
from scipy import ndimage
from shapely.geometry import LineString, Point

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import mhp_proto as mp

# ---- settings (each one is a design decision you justify in Chapter 3) -----------------
SHP = "../data/local_level/local_level.shp"
DATA = "data"
OUT = "outputs/sprint1"
UTM = "EPSG:32645"
CELL = 30.0
SLOPE = 1 / 150            # canal gradient
Q_SPEC = 5.0               # l/s per km2 dry-season flow: PLACEHOLDER (!)
AREA_RANGE = (5.0, 60.0)   # km2 catchment at the intake: micro-hydro sized
N_INTAKES = 30             # candidates per palika
MIN_SPACING = 20           # cells (600 m) between candidate intakes
MAX_CANAL = 3000.0         # m
MIN_CANAL = 300.0          # m: shorter "schemes" just use the river's own drop, not a canal
MICRO_MAX_KW = 100.0       # AEPC: above this it is mini-hydro, outside our scope
BUFFER_M = 3000.0          # canals may leave the palika a little

# Nepal MUTM 84E, Everest 1830 + datum shift (see load_local_levels.py). Without the shift
# the boundaries land ~227 m off.
MUTM84 = ("+proj=tmerc +lat_0=0 +lon_0=84 +k=0.9999 +x_0=500000 +y_0=0 "
          "+a=6377276.345 +rf=300.8017 +towgs84=293.17,726.18,245.36,0,0,0,0 +units=m +no_defs")
TILE_URL = ("https://copernicus-dem-30m.s3.amazonaws.com/{n}/{n}.tif")


def tile_name(lat, lon):
    return f"Copernicus_DSM_COG_10_N{lat:02d}_00_E{lon:03d}_00_DEM"


def get_tiles(bounds):
    """Download (once) every 1x1 degree Copernicus tile the bounds touch."""
    w, s, e, n = bounds
    paths = []
    for lat in range(math.floor(s), math.floor(n) + 1):
        for lon in range(math.floor(w), math.floor(e) + 1):
            path = os.path.join(DATA, f"cop30_N{lat:02d}_E{lon:03d}.tif")
            if not os.path.exists(path):
                url = TILE_URL.format(n=tile_name(lat, lon))
                print(f"  downloading {url}")
                urllib.request.urlretrieve(url, path + ".part")   # no half files if it fails
                os.replace(path + ".part", path)
            paths.append(path)
    return paths


def load_dem(bounds):
    """Mosaic the tiles, crop to bounds, reproject to UTM metres."""
    srcs = [rasterio.open(p) for p in get_tiles(bounds)]
    data, src_transform = merge(srcs, bounds=bounds)
    src_crs = srcs[0].crs
    for s in srcs:
        s.close()
    data = data[0]
    h, w = data.shape
    transform, width, height = calculate_default_transform(
        src_crs, UTM, w, h, *bounds, resolution=CELL)
    dem = np.full((height, width), np.nan, np.float32)
    reproject(data, dem, src_transform=src_transform, src_crs=src_crs, dst_nodata=np.nan,
              dst_transform=transform, dst_crs=UTM, resampling=Resampling.bilinear)
    # The UTM rectangle is slightly bigger than the lon/lat box, so its corners have no data.
    # Fill them with the NEAREST valid height. (Bug fixed 22 Oct: filling them with the
    # maximum height built a wall round the DEM, pit filling then flooded most of the valley
    # floor into a flat lake, and the streams came out in the wrong places.)
    gap = ~np.isfinite(dem) | (dem <= 0)
    if gap.any():
        idx = ndimage.distance_transform_edt(gap, return_distances=False, return_indices=True)
        dem = dem[tuple(idx)]
    return dem, transform


def pick_intakes(area, inside):
    cand = np.argwhere((area >= AREA_RANGE[0]) & (area <= AREA_RANGE[1]) & inside)
    cand = cand[np.random.default_rng(0).permutation(len(cand))]
    picked = []
    rows, cols = area.shape
    for r, c in cand:
        if 10 < r < rows - 10 and 10 < c < cols - 10 and \
           all(math.hypot(r - pr, c - pc) > MIN_SPACING for pr, pc in picked):
            picked.append((int(r), int(c)))
        if len(picked) == N_INTAKES:
            break
    return picked


def screen(name, poly_utm, poly_ll):
    t0 = time.time()
    w, s, e, n = poly_utm.buffer(BUFFER_M).to_crs(4326).total_bounds
    dem, transform = load_dem((w, s, e, n))
    inside = ~geometry_mask(poly_utm.geometry, dem.shape, transform)

    filled = mp.fill_depressions(dem)
    area = mp.d8_flow(filled, CELL)
    streams = area >= 1.0
    river_level, river_dist = mp.nearest_river_level(dem, streams, radius_cells=6, cell=CELL)
    cost, slope_deg, half_relief = mp.slope_cost(dem, CELL)
    print(f"  grid {dem.shape}, prep {time.time() - t0:.0f}s")

    rows = []
    for (r, c) in pick_intakes(area, inside):
        q = 0.85 * Q_SPEC * area[r, c] / 1000.0          # m3/s, AEPC Qd <= 85% of dry flow
        parent, info = mp.gravity_route(dem, cost, (r, c), cell=CELL, slope=SLOPE,
                                        max_len=MAX_CANAL, half_relief=half_relief)
        info = {k: v for k, v in info.items() if v[1] >= MIN_CANAL}   # forebay >= 300 m away
        sbest, path = mp.best_forebay(info, parent, river_level, river_dist, CELL, q)
        row = dict(palika=name, catch_km2=round(float(area[r, c]), 1), q_ls=round(q * 1000),
                   feasible=bool(path))
        pts = [xy(transform, r, c)]
        if path:
            H = float(info[sbest][2] - river_level[sbest[0], sbest[1]])
            row.update(canal_m=round(info[sbest][1]), head_m=round(H, 1),
                       penstock_m=round(math.hypot(H, max(river_dist[sbest[0], sbest[1]], CELL))),
                       kw=round(mp.power_kw(q, H), 1),
                       size="micro" if mp.power_kw(q, H) <= MICRO_MAX_KW else "mini (out of scope)",
                       mean_slope_deg=round(float(np.mean([slope_deg[p[0], p[1]] for p in path])), 1))
            pts = [xy(transform, p[0], p[1]) for p in path]
        row["geometry"] = LineString(pts) if len(pts) > 1 else Point(pts[0])
        rows.append(row)

    gdf = gpd.GeoDataFrame(rows, crs=UTM)
    ok = gdf[gdf.feasible]
    print(f"  {len(ok)}/{len(gdf)} feasible, best {ok.kw.max() if len(ok) else 0:.0f} kW, "
          f"{time.time() - t0:.0f}s")

    # map: hillshade-ish DEM, palika outline, canals coloured by kW
    ext = (transform.c, transform.c + transform.a * dem.shape[1],
           transform.f + transform.e * dem.shape[0], transform.f)
    fig, ax = plt.subplots(figsize=(9, 9))
    ax.imshow(dem, cmap="terrain", extent=ext)
    poly_utm.boundary.plot(ax=ax, color="k", lw=1.2)
    if len(ok):
        ok.plot(ax=ax, column="kw", cmap="autumn_r", lw=3, legend=True,
                legend_kwds={"label": "estimated kW (placeholder flow)", "shrink": 0.6})
    if (~gdf.feasible).any():
        gdf[~gdf.feasible].plot(ax=ax, color="grey", markersize=8)
    ax.ticklabel_format(style="plain")
    ax.tick_params(axis="x", labelrotation=45)
    ax.set_title(f"{name}: gravity-fed canals at 1:150 (grey = no feasible canal)")
    fig.savefig(f"{OUT}/{name}.png", dpi=120, bbox_inches="tight")
    plt.close(fig)
    return gdf


def main():
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(DATA, exist_ok=True)
    g = gpd.read_file(SHP).set_crs(MUTM84, allow_override=True)
    g = g[g["DISTRICT"].str.upper() == "GORKHA"].to_crs(UTM)
    names = sys.argv[1:] or sorted(g["UNIT_NAME"])
    results = []
    for name in names:
        print(name)
        poly = g[g["UNIT_NAME"] == name]
        if poly.empty:
            print(f"  not found; choose from {sorted(g['UNIT_NAME'])}")
            continue
        results.append(screen(name, poly, poly.to_crs(4326)))

    allg = pd.concat(results, ignore_index=True)
    allg = gpd.GeoDataFrame(allg, crs=UTM)
    # GeoPackage is SQLite; some network/synced folders can't host SQLite, so write to a
    # temp folder first and copy the finished file across.
    tmp = os.path.join(tempfile.gettempdir(), "gorkha_schemes.gpkg")
    if os.path.exists(tmp):
        os.remove(tmp)
    allg.to_file(tmp, layer="schemes", driver="GPKG")
    shutil.copy(tmp, f"{OUT}/gorkha_schemes.gpkg")
    allg.drop(columns="geometry").to_csv(f"{OUT}/gorkha_schemes.csv", index=False)

    summary = allg.groupby("palika").agg(
        candidates=("feasible", "size"), feasible=("feasible", "sum"),
        micro=("size", lambda x: (x == "micro").sum()),
        best_kw=("kw", "max"), median_head_m=("head_m", "median"),
        median_canal_m=("canal_m", "median"))
    print("\n", summary.round(1).to_string())
    summary.round(1).to_csv(f"{OUT}/summary_by_palika.csv")
    print(f"\nsaved {OUT}/gorkha_schemes.gpkg (open in QGIS), CSVs and one map per palika")


if __name__ == "__main__":
    main()
