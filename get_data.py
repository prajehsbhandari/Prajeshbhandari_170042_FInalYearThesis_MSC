"""Downloads the large map files that are not inside the zip (about 450 MB, once).

  6 Copernicus 30 m elevation tiles (27-29 N, 83-86 E: Gorkha and neighbours)  ~250 MB
  2 ESA WorldCover 2021 land-cover tiles                                        ~200 MB

Both come from free public servers (Copernicus DEM on AWS, ESA WorldCover on AWS). Files already
downloaded are skipped, so you can run it again if the internet drops.
Run from the mhp-thesis folder:   python get_data.py
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "prototype"))
sys.path.insert(0, os.path.join(HERE, "prototype", "sprint2"))
from s2_common import dem_tiles, worldcover_tiles  # noqa: E402

GORKHA_AND_NEIGHBOURS = (83.0, 27.0, 86.0, 29.0)   # lon/lat box: west, south, east, north

print("Elevation tiles (Copernicus GLO-30):")
for p in dem_tiles(GORKHA_AND_NEIGHBOURS):
    print(f"  ok {os.path.relpath(p, HERE)}  {os.path.getsize(p) / 1e6:.0f} MB")
print("Land-cover tiles (ESA WorldCover 2021):")
for p in worldcover_tiles((81.0, 27.0, 86.0, 29.0)):
    print(f"  ok {os.path.relpath(p, HERE)}  {os.path.getsize(p) / 1e6:.0f} MB")
print("DATA READY. Now run: python check_setup.py")
