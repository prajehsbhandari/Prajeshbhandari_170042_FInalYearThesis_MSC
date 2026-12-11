"""
Sprint 2 data: download the canals OpenStreetMap has mapped around Gorkha.
Run this ON YOUR LAPTOP (the cloud workspace can't reach OpenStreetMap).

Written by Claude (AI) as a research assistant; declare AI assistance as your college requires.

Why: these real canals (kulos, micro-hydro headraces) are the training and test data for the
Random Forest cost in Sprint 2, and the ground truth for RQ1 ("do predicted routes match real
canals?"). OSM data is (c) OpenStreetMap contributors, ODbL licence: credit it in the thesis.

Usage:
  python fetch_osm_canals.py            -> data/osm_canals_gorkha.gpkg
"""
import json
import os
import urllib.parse
import urllib.request

import geopandas as gpd
from shapely.geometry import LineString

BBOX = (27.75, 84.35, 28.80, 85.25)        # south, west, north, east: Gorkha + margin
OVERPASS = "https://overpass-api.de/api/interpreter"
QUERY = f"""
[out:json][timeout:120];
(
  way["waterway"~"^(canal|ditch)$"]({BBOX[0]},{BBOX[1]},{BBOX[2]},{BBOX[3]});
);
out tags geom;
"""


def to_gdf(osm):
    rows = []
    for el in osm.get("elements", []):
        geom = el.get("geometry") or []
        if el.get("type") != "way" or len(geom) < 2:
            continue
        tags = el.get("tags", {})
        rows.append(dict(osm_id=el["id"], waterway=tags.get("waterway"),
                         name=tags.get("name", ""), usage=tags.get("usage", ""),
                         geometry=LineString([(p["lon"], p["lat"]) for p in geom])))
    return gpd.GeoDataFrame(rows, geometry="geometry", crs=4326)


def main():
    data = urllib.parse.urlencode({"data": QUERY}).encode()
    req = urllib.request.Request(OVERPASS, data=data, headers={"User-Agent": "msc-thesis-gorkha"})
    with urllib.request.urlopen(req, timeout=180) as r:
        osm = json.load(r)
    gdf = to_gdf(osm)
    os.makedirs("data", exist_ok=True)
    gdf.to_file("data/osm_canals_gorkha.gpkg", driver="GPKG")
    utm = gdf.to_crs("EPSG:32645")
    print(f"{len(gdf)} canals, total {utm.length.sum() / 1000:.1f} km")
    print(gdf.waterway.value_counts().to_string())
    print("saved data/osm_canals_gorkha.gpkg. Send it to Claude in the thread.")


if __name__ == "__main__":
    main()
