"""
Sprint 2, step 2: clean the canal data.

Volunteer-mapped OSM waterways are noisy. Each rule below removes one kind of noise, and the
script logs how many canals each rule removed: that table goes straight into Chapter 3.2.

  R1  lines only (a few canals are mapped as areas)
  R2  inside Nepal (uses the palika boundaries, with the Everest datum fix)
  R3  class canal or ditch; 'drain' carries water away, so it is not a supply canal
  R4  names that reveal a drinking-water pipe, not a canal ("well", "house", "tap", ...)
  R5  at least 150 m long (5 DEM cells); shorter lines cannot be seen on a 30 m DEM
  R6  hill terrain: at least 100 m of relief within 1 km. Removes Terai plains and the flat
      Kathmandu valley floor, where canals follow different rules from hill canals
  R7  gravity-plausible: the DEM drop between the two ends is at most 8% of the length.
      Steeper "canals" are usually penstocks or mis-tagged streams


Output: data/canals_clean.parquet, outputs/sprint2/canals_clean.gpkg (open in QGIS),
        outputs/sprint2/cleaning_log.csv
"""
import os
import re

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy import ndimage

from s2_common import (CELL, DATA, MUTM84, OUT, PALIKAS, UTM, make_grid, save_layer,
                       warp_dem)

PIPE_WORDS = re.compile(r"\b(well|house|tap|pipe|drinking|dispensary|school|tank)\b", re.I)
MIN_LEN, MIN_RELIEF, MAX_GRADIENT = 150.0, 100.0, 0.08


def dem_checks(geom):
    """Relief around the canal and the DEM gradient between its two ends."""
    xmin, ymin, xmax, ymax = geom.bounds
    transform, shape = make_grid(xmin - 600, ymin - 600, xmax + 600, ymax + 600)
    dem = ndimage.uniform_filter(warp_dem(transform, shape).astype(np.float64), 3)  # damp noise

    def z(x, y):
        r, c = int((transform.f - y) // CELL), int((x - transform.c) // CELL)
        return dem[r, c]
    near = np.zeros(shape, bool)
    for x, y in [geom.interpolate(t, normalized=True).coords[0] for t in np.linspace(0, 1, 21)]:
        near[int((transform.f - y) // CELL), int((x - transform.c) // CELL)] = True
    near = ndimage.binary_dilation(near, iterations=16)            # ~500 m around the canal
    relief = float(dem[near].max() - dem[near].min())
    (x0, y0), (x1, y1) = geom.coords[0], geom.coords[-1]
    z0, z1 = z(x0, y0), z(x1, y1)
    return relief, abs(z0 - z1) / geom.length, max(z0, z1), min(z0, z1)


def main():
    os.makedirs(OUT, exist_ok=True)
    g = gpd.read_parquet(os.path.join(DATA, "canals_raw.parquet"))
    log = [("raw waterways (canal, ditch, drain)", len(g))]

    def step(name, keep):
        nonlocal g
        g = g[keep].copy()
        log.append((name, len(g)))
        print(f"{name:<55} {len(g):>5}")

    # explode multi-part lines and merge nothing else
    g = g.explode(index_parts=False)
    step("R1 line geometries only", g.geom_type.eq("LineString"))

    nepal = gpd.read_file(PALIKAS).set_crs(MUTM84, allow_override=True).to_crs(4326)
    j = gpd.sjoin(g, nepal[["DISTRICT", "UNIT_NAME", "geometry"]], how="left",
                  predicate="intersects").reset_index().drop_duplicates("index").set_index("index")
    g[["district", "palika"]] = j[["DISTRICT", "UNIT_NAME"]]
    step("R2 inside Nepal", g["district"].notna())

    step("R3 class canal or ditch (drop 'drain')", g["class"].isin(["canal", "ditch"]))
    step("R4 drop names that describe drinking-water pipes",
         ~g["name"].fillna("").str.contains(PIPE_WORDS))

    g = g.to_crs(UTM)
    g["length_m"] = g.length
    step(f"R5 at least {MIN_LEN:.0f} m long", g["length_m"] >= MIN_LEN)

    print("checking terrain for each canal (DEM)...")
    checks = np.array([dem_checks(geom) for geom in g.geometry])
    g["relief_m"], g["dem_gradient"], g["z_high"], g["z_low"] = checks.T
    step(f"R6 hill terrain (relief >= {MIN_RELIEF:.0f} m within ~500 m)",
         g["relief_m"] >= MIN_RELIEF)
    step(f"R7 gravity-plausible (end-to-end DEM gradient <= {MAX_GRADIENT:.0%})",
         g["dem_gradient"] <= MAX_GRADIENT)

    g = g.reset_index(drop=True)
    g["canal_id"] = np.arange(len(g))
    g.to_parquet(os.path.join(DATA, "canals_clean.parquet"))
    save_layer(g.to_crs(4326), os.path.join(OUT, "canals_clean.gpkg"))
    pd.DataFrame(log, columns=["step", "canals_left"]).to_csv(
        os.path.join(OUT, "cleaning_log.csv"), index=False)
    print(f"\nkept {len(g)} canals, {g.length_m.sum() / 1000:.1f} km in total")
    print(g.groupby("district").length_m.agg(["count", "sum"]).round().to_string())


if __name__ == "__main__":
    main()
