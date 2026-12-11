"""
Load Nepal's local-level (palika) boundaries and pull out Gorkha's local units.
Written by Claude as a learning example. Rebuild it in your own code.

What the shapefile is: 774 polygons (gaunpalika/nagarpalika etc.) with PROVINCE, DISTRICT,
UNIT_TYPE and UNIT_NAME columns. It is stored in Nepal's MUTM projection (Transverse Mercator,
central meridian 84 E, Everest 1830 ellipsoid).

Why the CRS needs care: the .prj names the Everest ellipsoid but gives NO datum shift to WGS84.
Your DEM is in WGS84. Without the shift the boundaries land a few hundred metres off.
So we define the CRS ourselves with the published Nepal 1981 -> WGS84 shift (towgs84).
"""
import sys
import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SHP = sys.argv[1] if len(sys.argv) > 1 else "../data/local_level/local_level.shp"

# Nepal MUTM 84 E on Everest 1830 + datum shift (Nepal 1981 -> WGS 84). Verify the
# parameters against EPSG:6207 / transformation EPSG:6208 before citing them.
MUTM84 = ("+proj=tmerc +lat_0=0 +lon_0=84 +k=0.9999 +x_0=500000 +y_0=0 "
          "+a=6377276.345 +rf=300.8017 +towgs84=293.17,726.18,245.36,0,0,0,0 +units=m +no_defs")

g = gpd.read_file(SHP).set_crs(MUTM84, allow_override=True)
naive = gpd.read_file(SHP)                            # what you'd get trusting the .prj alone

gorkha = g[g["DISTRICT"].str.upper() == "GORKHA"].copy()
gorkha_utm = gorkha.to_crs("EPSG:32645")              # same CRS as the prototype's DEM
gorkha_utm["area_km2"] = gorkha_utm.area / 1e6
print(gorkha_utm[["UNIT_NAME", "UNIT_TYPE", "area_km2"]].round(1).to_string(index=False))

# How far off would the boundaries be without the datum shift?
a = gorkha_utm.geometry.centroid.iloc[0]
b = naive[naive["DISTRICT"] == "GORKHA"].to_crs("EPSG:32645").geometry.centroid.iloc[0]
print(f"\nshift if you ignore the datum: {a.distance(b):.0f} m")

# Which palikas does the prototype's study box fall in?
from shapely.geometry import box
study = gpd.GeoSeries([box(84.60, 28.05, 84.75, 28.20)], crs="EPSG:4326").to_crs("EPSG:32645")
hit = gorkha_utm[gorkha_utm.intersects(study.iloc[0])]
print("\nprototype study box overlaps:", ", ".join(hit["UNIT_NAME"]))

gorkha.to_crs("EPSG:4326").to_file("outputs/gorkha_local_levels.gpkg", driver="GPKG")
ax = gorkha_utm.plot(column="UNIT_NAME", cmap="tab20", edgecolor="k", figsize=(8, 8), legend=True,
                     legend_kwds={"loc": "lower left", "fontsize": 7})
study.boundary.plot(ax=ax, color="red", lw=2)
ax.set_title("Gorkha local levels (red box = prototype study area)")
plt.savefig("outputs/gorkha_local_levels.png", dpi=130, bbox_inches="tight")
