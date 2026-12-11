"""
Sprint 3, step 1: download the water layers, clipped to Gorkha.

  JRC Global Surface Water occurrence (Pekel et al. 2016): % of months since 1984 that
      Landsat saw water in each 30 m cell. Shows the big rivers and their flood channels.
  CHIRPS v2.0 monthly rainfall (Funk et al. 2015): mean June-September rainfall, 2001-2020.
      Wetter catchments give more dry-season flow.
  Landslides (optional): not downloaded here. See the README for the USGS inventory of
      landslides from the 2015 Gorkha earthquake; save it as data/sprint3/landslides.gpkg.

Usage:  python s3_1_download.py
Output: data/sprint3/jrc_occurrence.tif, data/sprint3/rain_monsoon_mm.tif
"""
import os
import shutil

from s3_common import DATA, JRC_TIF, JRC_URL, RAIN_TIF, clip_to_file, download_chirps


def main():
    os.makedirs(DATA, exist_ok=True)
    if not os.path.exists(JRC_TIF):
        print("JRC surface water occurrence (reads only the Gorkha window)")
        clip_to_file("/vsicurl/" + JRC_URL, JRC_TIF)
    print(f"  {JRC_TIF}")

    if not os.path.exists(RAIN_TIF):
        print("CHIRPS monsoon rainfall, 2001-2020 (about 1 GB downloaded, 80 files)")
        try:
            download_chirps()
        except OSError as e:
            shutil.rmtree(os.path.join(DATA, "_chirps"), ignore_errors=True)
            print(f"  could not download CHIRPS ({e}).\n  Steps 2 and 3 still run, but intake "
                  "flow falls back to the placeholder. Try again from another network.")
    if os.path.exists(RAIN_TIF):
        print(f"  {RAIN_TIF}")


if __name__ == "__main__":
    main()
