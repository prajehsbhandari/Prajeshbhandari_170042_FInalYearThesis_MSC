# Sprint 3: water layers (flow, floods, irrigation, maps)

> Code written by Claude (AI) as a research assistant. Run it, read it, change it and be able to explain every step. Declare AI assistance as your college requires.

## What it does

Sprint 3 adds the layers a GIS analyst would build in QGIS, written as code so every palika is treated the same way:

| Step | Script | What it does | Output |
|---|---|---|---|
| 1 Download | `s3_1_download.py` | JRC Global Surface Water occurrence (reads only the Gorkha window) and CHIRPS monsoon rainfall, 2001–2020 | `data/sprint3/jrc_occurrence.tif`, `rain_monsoon_mm.tif` |
| 2 Water layers | `s3_2_water_layers.py` | For each sprint 1 scheme: catchment above the intake, monsoon rainfall over it, design flow Q, kW, flood exposure, irrigable cropland | `outputs/sprint3/gorkha_water.gpkg` (layers `schemes`, `catchments`, `command_areas`), `schemes_water.csv`, `summary_by_palika.csv`, `rasters/<palika>_water.tif` |
| 3 Maps | `s3_3_maps.py` | One map per palika | `outputs/sprint3/maps/<palika>.png` |
| QGIS | `qgis_atlas.py` | Run inside QGIS: loads and styles the layers, builds a print-layout atlas and exports one page per palika | `outputs/sprint3/qgis_atlas/` |

`s3_common.py` holds the settings. Every number in its settings block is a choice to justify in Chapter 3.

## Run order on your laptop

```bash
cd prototype
python screen_palikas.py          # sprint 1 again: a bug in it was fixed on 22 Oct
cd sprint3
python s3_1_download.py           # CHIRPS is about 1 GB the first time
python s3_2_water_layers.py       # about 2 minutes
python s3_3_maps.py
```

Then, in QGIS, open `qgis_atlas.py` in the Python console editor, set `PROTO` at the top to your folder, and run it.

## Read before using the numbers

- **Flow is still a placeholder until you do one of two things.**
  - Download CHIRPS. The rainfall then scales the 5 l/s/km² placeholder catchment by catchment.
  - Better: fill `flow_coefficients.csv` with the regional low-flow formula from the AEPC Design Aids Manual (Chitrakar 2004). The code then uses that formula.
  - The `flow_method` column says which method produced every number.
- **Rainfall couldn't be downloaded here.** I tested the rainfall path with a made-up raster, so the code works, but run step 1 on your own network to get the real data.
- **Command areas are small.** These canals are short hydro headraces (median about 350 m), so they pass little cropland. A canal designed for irrigation would be routed differently.
- **Irrigation and power compete for the same water.** `irrigable_ha` assumes all the flow goes to fields; `kw` assumes all of it goes to the turbine. That conflict is a real water-sharing issue for your ethics chapter.
- **Landslides are optional.** Save the USGS inventory of landslides triggered by the 2015 Gorkha earthquake (Roback et al. 2018, ScienceBase) as `data/sprint3/landslides.gpkg`. Step 2 then adds `landslide_dist_m` for each canal. It couldn't be downloaded here.

## Bug found and fixed in sprint 1 (worth a paragraph in your reflection)

`screen_palikas.py` filled the empty corners of the reprojected DEM with the **highest** elevation in the window. That built a wall round the DEM, pit filling then raised about 70% of the valley floors into a flat lake, and the streams came out in the wrong places. Only 6% of the river cells seen by satellite (JRC) were near a sprint 1 stream, against 90% after the fix.

The fix fills the corners with the nearest real elevation. Because the streams moved, the sprint 1 results changed:
- 295 feasible schemes, down from 314
- lower heads and fewer large schemes

The old tables are kept in `outputs/sprint1_before_fix/` for comparison. Sprint 2 was not affected, because it used a different DEM loader.
