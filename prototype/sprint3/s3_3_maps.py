"""
Sprint 3, step 3: one map per palika (an "atlas"), for Chapter 5 and the appendix.

Each map shows: hillshade, flood-prone ground (blue), catchments above the intakes (dashed),
cropland the canals can irrigate (green), and the canals coloured by kW.
For the same maps made in QGIS itself, run qgis_atlas.py inside QGIS (see the README).

Usage:  python s3_3_maps.py
Output: outputs/sprint3/maps/<palika>.png
"""
import os

import geopandas as gpd
import matplotlib
import numpy as np
import rasterio
from matplotlib.colors import LightSource, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from s3_common import MUTM84, OUT, PALIKAS, UTM

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def main():
    os.makedirs(os.path.join(OUT, "maps"), exist_ok=True)
    gpkg = os.path.join(OUT, "gorkha_water.gpkg")
    schemes = gpd.read_file(gpkg, layer="schemes")
    catch = gpd.read_file(gpkg, layer="catchments")
    cmd = gpd.read_file(gpkg, layer="command_areas")
    g = gpd.read_file(PALIKAS).set_crs(MUTM84, allow_override=True)
    g = g[g["DISTRICT"].str.upper() == "GORKHA"].to_crs(UTM)
    vmax = schemes["kw"].max()

    for name in sorted(schemes.palika.unique()):
        with rasterio.open(os.path.join(OUT, "rasters", f"{name.replace(' ', '_')}_water.tif")) as src:
            dem, flood = src.read(1), src.read(3)
            b = src.bounds
        ext = (b.left, b.right, b.bottom, b.top)
        fig, ax = plt.subplots(figsize=(10, 10))
        ax.imshow(LightSource(315, 45).hillshade(dem, dx=30, dy=30), cmap="gray", extent=ext)
        ax.imshow(np.where(flood > 0, 1, np.nan), cmap=ListedColormap(["#2b7bba"]), alpha=0.55,
                  extent=ext, interpolation="nearest")
        catch[catch.palika == name].boundary.plot(ax=ax, color="#555", lw=0.6, ls="--")
        cmd[cmd.palika == name].plot(ax=ax, color="#3a9e3a", alpha=0.8)
        g[g.UNIT_NAME == name].boundary.plot(ax=ax, color="k", lw=1.5)
        s = schemes[(schemes.palika == name) & schemes.feasible]
        s.plot(ax=ax, column="kw", cmap="autumn_r", vmin=0, vmax=vmax, lw=3, legend=True,
               legend_kwds={"label": "kW (flow is still a placeholder unless rainfall was "
                                     "downloaded)", "shrink": 0.6})
        ax.legend(handles=[Patch(color="#2b7bba", alpha=0.55, label="flood-prone (HAND < 5 m or JRC water)"),
                           Patch(color="#3a9e3a", label="cropland the canal can irrigate"),
                           Line2D([], [], color="#555", ls="--", label="catchment above intake"),
                           Line2D([], [], color="k", label="palika boundary")],
                  loc="lower left", fontsize=8, framealpha=0.9)
        ax.set_title(f"{name}: {len(s)} feasible schemes, {s.kw.sum():.0f} kW, "
                     f"{s.irrigable_ha.sum():.0f} ha irrigable")
        ax.set_xticks([]), ax.set_yticks([])
        fig.savefig(os.path.join(OUT, "maps", f"{name}.png"), dpi=110, bbox_inches="tight")
        plt.close(fig)
        print(f"  maps/{name}.png")


if __name__ == "__main__":
    main()
