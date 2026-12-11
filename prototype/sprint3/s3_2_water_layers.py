"""
Sprint 3, step 2: re-score the sprint 1 schemes with the water layers.

For every Gorkha palika:
  1. build the rasters on one 30 m grid: DEM, flow, HAND, flood zone, rainfall, cropland
  2. for each sprint 1 scheme:
       intake flow   delineate the catchment above the intake, average the monsoon rainfall
                     over it, and turn that into a design flow Q (l/s)
       power         recompute kW with that Q and the sprint 1 head
       flood         share of the canal on flood-prone ground; is the powerhouse next to a
                     river big enough to be seen from space (large floods)?
       irrigation    cropland the canal can reach by gravity (hectares), and how much of it
                     the flow can actually water
       landslides    distance from the canal to the nearest mapped landslide (if the file exists)
  3. save GIS layers for QGIS and one GeoTIFF of the rasters per palika

Usage:  python s3_2_water_layers.py                 # all 11 palikas
        python s3_2_water_layers.py Palungtar Gorkha
Output: outputs/sprint3/gorkha_water.gpkg (layers: schemes, catchments, command_areas)
        outputs/sprint3/schemes_water.csv, summary_by_palika.csv
        outputs/sprint3/rasters/<palika>_water.tif
"""
import math
import os
import shutil
import sys
import tempfile
import time

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import shapes
from shapely.geometry import Point, shape
from shapely.ops import unary_union

from s3_common import (CELL, DUTY_LS_PER_HA, JRC_BIG_RIVER, LANDSLIDES, MUTM84, OUT, PALIKAS,
                       RAIN_TIF, SCHEMES, SLOPE, UTM, Catchments, command_area, design_flow_ls,
                       load_coefficients, mp, palika_layers)

MICRO_MAX_KW = 100.0


def to_rc(transform, x, y):
    return int((transform.f - y) // CELL), int((x - transform.c) // CELL)


def snap_intake(L, r, c, catch_km2):
    """Sprint 1 used a slightly different grid, so look 2 cells around for the stream cell
    whose catchment matches the sprint 1 catchment best."""
    best, best_err = (r, c), math.inf
    for dr in range(-2, 3):
        for dc in range(-2, 3):
            rr, cc = r + dr, c + dc
            err = abs(L["area"][rr, cc] - catch_km2)
            if err < best_err:
                best, best_err = (rr, cc), err
    return best


def mask_polygon(mask, transform):
    polys = [shape(g) for g, v in shapes(mask.astype(np.uint8), mask=mask, transform=transform)
             if v == 1]
    return unary_union(polys) if polys else None


def rain_reference():
    """Median monsoon rainfall over the Gorkha window: Q_SPEC_REF applies at this rainfall."""
    if not os.path.exists(RAIN_TIF):
        return np.nan
    with rasterio.open(RAIN_TIF) as src:
        return float(np.nanmedian(src.read(1)))


def save_rasters(L, name):
    os.makedirs(os.path.join(OUT, "rasters"), exist_ok=True)
    bands = {"dem_m": L["dem"], "hand_m": L["hand"], "flood_zone": L["flood"],
             "jrc_water_pct": L["jrc"], "rain_monsoon_mm": L["rain"], "lc_crop": L["crop"],
             "log_area_km2": np.log10(L["area"])}
    path = os.path.join(OUT, "rasters", f"{name.replace(' ', '_')}_water.tif")
    tmp = os.path.join(tempfile.gettempdir(), os.path.basename(path))
    with rasterio.open(tmp, "w", driver="GTiff", height=L["shape"][0], width=L["shape"][1],
                       count=len(bands), dtype="float32", crs=UTM, transform=L["transform"],
                       compress="deflate", nodata=np.nan) as dst:
        for i, (b, arr) in enumerate(bands.items(), 1):
            dst.write(np.asarray(arr, np.float32), i)
            dst.set_band_description(i, b)
    shutil.move(tmp, path)


def score_palika(name, poly, schemes, coeffs, rain_ref, slides):
    t0 = time.time()
    L = palika_layers(poly)
    tr = L["transform"]
    cat = Catchments(L["receiver"])
    print(f"  grid {L['shape']}, layers {time.time() - t0:.0f}s")

    rows, catch_geoms, cmd_geoms = [], [], []
    for sid, s in schemes.iterrows():
        coords = list(s.geometry.coords)
        r, c = snap_intake(L, *to_rc(tr, *coords[0]), s.catch_km2)
        idx = cat.cells(r * L["shape"][1] + c)
        rr, cc = np.unravel_index(idx, L["shape"])
        area = len(idx) * CELL * CELL / 1e6
        rain = float(np.nanmean(L["rain"][rr, cc])) if np.isfinite(L["rain"][rr, cc]).any() else np.nan
        q_ls, method = design_flow_ls(area, rain, rain_ref, coeffs)
        cmask = np.zeros(L["shape"], bool)
        cmask[rr, cc] = True
        catch_geoms.append(dict(scheme_id=sid, palika=name, area_km2=round(area, 1),
                                geometry=mask_polygon(cmask, tr)))
        row = dict(scheme_id=sid, palika=name, feasible=bool(s.feasible),
                   catch_km2_s1=s.catch_km2, catch_km2=round(area, 1),
                   rain_monsoon_mm=round(rain) if np.isfinite(rain) else np.nan,
                   q_ls_s1=s.q_ls, q_ls=round(q_ls), flow_method=method)

        if s.feasible:
            path = [to_rc(tr, x, y) for x, y in coords]
            d = np.concatenate([[0], np.cumsum(np.hypot(np.diff(np.array(coords)[:, 0]),
                                                        np.diff(np.array(coords)[:, 1])))])
            W = L["dem"][path[0]] - 1.0 - SLOPE * d
            kw = mp.power_kw(q_ls / 1000, s.head_m)

            # flood: skip the first 3 cells, which sit next to the stream by design
            on_flood = [L["flood"][p] for p in path[3:]]
            fr, fc = path[-1]
            win = (slice(max(fr - 6, 0), fr + 7), slice(max(fc - 6, 0), fc + 7))
            river = np.where(L["streams"][win], L["dem"][win], np.inf)
            pr, pc = np.unravel_index(np.argmin(river), river.shape)
            pr, pc = pr + win[0].start, pc + win[1].start          # powerhouse cell
            jrc_ph = np.nanmax(L["jrc"][max(pr - 3, 0):pr + 4, max(pc - 3, 0):pc + 4])

            cmd = command_area(L, path, W)
            reach_ha = float(L["crop"][cmd].sum() * CELL * CELL / 1e4)
            water_ha = q_ls / DUTY_LS_PER_HA
            if cmd.any():
                cmd_geoms.append(dict(scheme_id=sid, palika=name, crop_ha=round(reach_ha, 1),
                                      geometry=mask_polygon(cmd, tr)))
            row.update(canal_m=s.canal_m, head_m=s.head_m, kw_s1=s.kw, kw=round(kw, 1),
                       size="micro" if kw <= MICRO_MAX_KW else "mini (out of scope)",
                       canal_flood_share=round(float(np.mean(on_flood)), 2) if on_flood else 0.0,
                       forebay_hand_m=round(float(L["hand"][fr, fc]), 1),
                       powerhouse_big_river=bool(np.nan_to_num(jrc_ph) >= JRC_BIG_RIVER),
                       crop_reachable_ha=round(reach_ha, 1),
                       irrigable_ha=round(min(reach_ha, water_ha), 1))
            if slides is not None:
                row["landslide_dist_m"] = round(float(slides.distance(s.geometry).min()))
        row["geometry"] = s.geometry
        rows.append(row)
    save_rasters(L, name)
    print(f"  {len(rows)} schemes, {time.time() - t0:.0f}s")
    return rows, catch_geoms, cmd_geoms


def main():
    os.makedirs(OUT, exist_ok=True)
    g = gpd.read_file(PALIKAS).set_crs(MUTM84, allow_override=True)
    g = g[g["DISTRICT"].str.upper() == "GORKHA"].to_crs(UTM)
    schemes = gpd.read_file(SCHEMES).to_crs(UTM)
    coeffs, rain_ref = load_coefficients(), rain_reference()
    slides = None
    if os.path.exists(LANDSLIDES):
        slides = unary_union(gpd.read_file(LANDSLIDES).to_crs(UTM).geometry)
    print(f"flow method: {'manual formula' if coeffs else 'rainfall-scaled placeholder'}; "
          f"reference rainfall {rain_ref:.0f} mm; landslides {'yes' if slides else 'not found'}")

    names = sys.argv[1:] or sorted(g["UNIT_NAME"])
    rows, catch, cmd = [], [], []
    for name in names:
        print(name)
        poly = g[g["UNIT_NAME"] == name]
        if poly.empty:
            print(f"  not found; choose from {sorted(g['UNIT_NAME'])}")
            continue
        a, b, c = score_palika(name, poly, schemes[schemes.palika == name], coeffs, rain_ref, slides)
        rows += a; catch += b; cmd += c

    out = gpd.GeoDataFrame(rows, crs=UTM)
    tmp = os.path.join(tempfile.gettempdir(), "gorkha_water.gpkg")
    if os.path.exists(tmp):
        os.remove(tmp)
    out.to_file(tmp, layer="schemes", driver="GPKG")
    gpd.GeoDataFrame(catch, crs=UTM).to_file(tmp, layer="catchments", driver="GPKG")
    if cmd:
        gpd.GeoDataFrame(cmd, crs=UTM).to_file(tmp, layer="command_areas", driver="GPKG")
    shutil.copy(tmp, os.path.join(OUT, "gorkha_water.gpkg"))
    out.drop(columns="geometry").to_csv(os.path.join(OUT, "schemes_water.csv"), index=False)

    ok = out[out.feasible]
    summary = ok.groupby("palika").agg(
        feasible=("scheme_id", "size"), micro=("size", lambda x: (x == "micro").sum()),
        median_q_ls=("q_ls", "median"), best_kw=("kw", "max"), total_kw=("kw", "sum"),
        canal_on_flood_ground=("canal_flood_share", "mean"),
        powerhouse_big_river=("powerhouse_big_river", "sum"),
        crop_reachable_ha=("crop_reachable_ha", "sum"), irrigable_ha=("irrigable_ha", "sum"))
    summary.round(2).to_csv(os.path.join(OUT, "summary_by_palika.csv"))
    print("\n", summary.round(1).to_string())
    print(f"\nsaved {OUT}/gorkha_water.gpkg (open in QGIS), CSVs and rasters/")


if __name__ == "__main__":
    main()
