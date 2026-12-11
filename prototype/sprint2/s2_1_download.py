"""
Sprint 2, step 1: download the data.

  1. Canals: OpenStreetMap waterways (canal, ditch, drain) for central Nepal, read from the
     Overture Maps open dataset on AWS (it republishes OSM, ODbL licence). This works where
     OpenStreetMap's own servers are blocked, and needs no account.
  2. DEM: Copernicus GLO-30 tiles for the whole region (public AWS bucket).
  3. Land cover: ESA WorldCover 2021, 10 m (public AWS bucket).



Usage:  python s2_1_download.py
Output: data/canals_raw.parquet, data/cop30_*.tif, data/worldcover/*.tif
"""
import os

import geopandas as gpd
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.fs as fs
import shapely

from s2_common import DATA, OVERTURE_RELEASE, REGION, dem_tiles, worldcover_tiles


def download_canals():
    proxy = os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy")
    s3 = fs.S3FileSystem(anonymous=True, region="us-west-2",
                         **({"proxy_options": proxy} if proxy else {}))
    water = ds.dataset(f"overturemaps-us-west-2/release/{OVERTURE_RELEASE}/theme=base/type=water/",
                       filesystem=s3, format="parquet")
    bb = lambda k: pc.field("bbox", k)                 # noqa: E731
    w, s, e, n = REGION
    flt = ((bb("xmin") > w) & (bb("xmax") < e) & (bb("ymin") > s) & (bb("ymax") < n)
           & (pc.field("subtype") == "canal"))
    print("reading Overture water features (filters by bounding box, ~10 s)...")
    tab = water.to_table(filter=flt, columns=["id", "class", "names", "geometry", "sources"])
    df = tab.to_pandas()
    df["name"] = df["names"].apply(lambda x: (x or {}).get("primary") or "")
    df["osm_id"] = df["sources"].apply(lambda x: x[0]["record_id"] if x is not None and len(x) else "")
    gdf = gpd.GeoDataFrame(df[["id", "osm_id", "class", "name"]],
                           geometry=shapely.from_wkb(df["geometry"]), crs=4326)
    os.makedirs(DATA, exist_ok=True)
    gdf.to_parquet(os.path.join(DATA, "canals_raw.parquet"))
    print(f"{len(gdf)} waterways tagged canal/ditch/drain:")
    print(gdf["class"].value_counts().to_string())


if __name__ == "__main__":
    download_canals()
    print("DEM tiles:", len(dem_tiles(REGION)))
    print("WorldCover tiles:", len(worldcover_tiles(REGION)))
    print("done")
