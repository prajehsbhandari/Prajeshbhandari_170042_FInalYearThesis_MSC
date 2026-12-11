"""
Sprint 2, step 6: save the layers behind the model as GeoTIFFs you can open in QGIS and read
with the cursor (Identify tool, or the Value Tool plugin).

For one palika it writes a multi-band GeoTIFF:
  band 1 dem_m            elevation
  band 2 slope_deg        slope
  band 3 hand_m           height above nearest stream (the model's top feature)
  band 4 dist_stream_m    distance to stream
  band 5 lc_crop          cropland fraction
  band 6 canal_likelihood p from the final Random Forest (0..1)
  band 7 learned_cost     1 + 4(1 - p), what the router pays per metre
  band 8 slope_cost       sprint 1's hand-made cost, for comparison

Usage:  python s2_6_export_rasters.py Palungtar
Output: outputs/sprint2/rasters_<palika>.tif
"""
import os
import sys

import geopandas as gpd
import joblib
import numpy as np
import rasterio

from s2_common import (CELL, DATA, MUTM84, OUT, PALIKAS, UTM, cluster_window, feature_matrix,
                       mp)

BANDS = ["dem_m", "slope_deg", "hand_m", "dist_stream_m", "lc_crop",
         "canal_likelihood", "learned_cost", "slope_cost"]


def main(name):
    g = gpd.read_file(PALIKAS).set_crs(MUTM84, allow_override=True).to_crs(UTM)
    poly = g[g["UNIT_NAME"] == name]
    if poly.empty:
        sys.exit(f"palika not found: {name}")
    win = cluster_window(poly.total_bounds, buffer=1000)
    model = joblib.load(os.path.join(DATA, "models", "rf_final.joblib"))
    p = model.predict_proba(feature_matrix(win))[:, 1].reshape(win["shape"])
    layers = {"dem_m": win["dem"], "slope_deg": win["feats"]["slope_deg"],
              "hand_m": win["feats"]["hand_m"], "dist_stream_m": win["feats"]["dist_stream_m"],
              "lc_crop": win["feats"]["lc_crop"], "canal_likelihood": p,
              "learned_cost": 1 + 4 * (1 - p), "slope_cost": mp.slope_cost(win["dem"], CELL)[0]}
    path = os.path.join(OUT, f"rasters_{name.replace(' ', '_')}.tif")
    tmp = os.path.join("/tmp" if os.name != "nt" else os.environ.get("TEMP", "."), os.path.basename(path))
    with rasterio.open(tmp, "w", driver="GTiff", height=win["shape"][0], width=win["shape"][1],
                       count=len(BANDS), dtype="float32", crs=UTM, transform=win["transform"],
                       compress="deflate") as dst:
        for i, b in enumerate(BANDS, 1):
            dst.write(layers[b].astype(np.float32), i)
            dst.set_band_description(i, b)
    os.replace(tmp, path) if os.path.dirname(tmp) == os.path.dirname(path) else \
        __import__("shutil").move(tmp, path)
    print(f"saved {path}: {len(BANDS)} bands, {win['shape'][1]} x {win['shape'][0]} cells of 30 m")


if __name__ == "__main__":
    main(" ".join(sys.argv[1:]) or "Palungtar")
