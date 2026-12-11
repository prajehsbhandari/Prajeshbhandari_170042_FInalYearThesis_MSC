# START HERE: run the whole project in VS Code

This folder has the code, the trained model, the small data files and the results so far. The large map files (elevation and land cover, about 450 MB) are not in the zip, because they made it too big to share. **`python get_data.py` downloads them once** (step 5).

> Code written with AI assistance (Claude) as a research assistant. Run it, read it, change it, and be ready to explain it. Declare AI use as your college requires.

**New in this version (19 Nov 2026): Sprint 5, the AEPC design rules.** It covers the MIP design flow, Hydest floods, and canal and penstock checks, all tested against the AEPC manual's worked examples. The path finder now also records the catchment area below 3000 m. See `prototype/sprint5/README.md`, and runs 11 to 13 below.

## 1. Install two programs (once)
- **Python 3.12** from python.org. On Windows, tick **"Add python.exe to PATH"** on the first screen.
- **Visual Studio Code** from code.visualstudio.com. Then go to Extensions (Ctrl+Shift+X) and install **Python** (by Microsoft).

## 2. Unzip
Right-click the zip and choose **Extract All**. Extract it to a short path with no spaces, such as `C:\mhp-thesis` or `~/mhp-thesis`. Avoid OneDrive and synced Desktop folders, because they can lock the map files.
You should see `START_HERE.md`, `get_data.py`, `check_setup.py`, `requirements.txt`, `prototype/`, `data/` and `docs/`.

## 3. Open the folder in VS Code
Choose File → Open Folder… → `mhp-thesis`. If VS Code asks "Do you trust the authors?", choose **Yes**.

## 4. Make a Python environment and install the libraries (once, about 5 minutes)
Open a terminal (Terminal → New Terminal) in the `mhp-thesis` folder.

Windows (PowerShell):
```
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```
If PowerShell says running scripts is disabled, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, answer `Y`, then repeat the activate line.

macOS or Linux:
```
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```
Then press Ctrl+Shift+P, choose **Python: Select Interpreter**, and pick the one marked `.venv`.
If you use Anaconda instead, run `conda env create -f environment.yml` and then `conda activate mhp`.

## 5. Download the map files (once), then check everything is in place
```
python get_data.py
python check_setup.py
```
`get_data.py` downloads 6 elevation tiles and 2 land-cover tiles from free public servers (about 450 MB, roughly 5 to 20 minutes). If the internet drops, run it again: finished files are skipped.
It should end with **ALL READY**. Any line starting with `!!` names what is missing.

## 6. Run things from VS Code (the easy way)
Open Run and Debug (Ctrl+Shift+D), pick a run from the drop-down, and press the green ▶. Re-running a step overwrites its outputs, so copy the folder first if you want to keep the old ones.

| Run | What it does | Time | Results in `prototype/outputs/` |
|---|---|---|---|
| 0 Check setup | Same as step 5 | seconds | – |
| 1 Router test | Proves the canal router works on a fake hillside | seconds | synthetic_test.png |
| 2 Demo: one area of Gorkha | 25 intakes in a 15 × 17 km area | ~30 s | gorkha_routes.png |
| 3 Sprint 1 | Screens all 11 Gorkha palikas | ~15 min | sprint1/ |
| 4 Sprint 2 route test | Rebuilds 94 real canals three ways | ~2 min | sprint2/ |
| 5 Sprint 3 water layers | Catchments, flood zones, irrigable land (also makes `sprint3/rasters/`, left out of the zip) | ~3 min | sprint3/ |
| 6 Sprint 3 maps | One map per palika | ~1 min | sprint3/maps/ |
| 7 Sprint 4 | All the statistics | ~10 min | sprint4/ |
| 8 Path finder, two palikas | A → B → C schemes with a drop of at least 100 m | ~1 min | pathfinder/Ajirkot_Siranchok/ |
| 9 Path finder, my source | Your own source, farthest reach | seconds | pathfinder/sources_.../ |
| 10 Path finder, whole Gorkha | All 11 palikas as one area | 10–20 min | pathfinder/GORKHA/ |
| **11 Sprint 5 test** | Every AEPC formula against the manual's examples | seconds | (prints ALL AEPC CHECKS PASSED) |
| **12 Sprint 5 AEPC checks** | Design flow, floods, canal and penstock for the **newest** path-finder run | seconds | sprint5/<run name>/ |
| **13 Sprint 5 my flow measurement** | One measured flow → monthly flows, design flow and floods (edit the numbers in `.vscode/launch.json`) | seconds | (printed) |

## 7. Or run from the terminal
Activate `.venv` first (step 4), then:
```
cd prototype
python test_synthetic.py
python run_gorkha_demo.py
python screen_palikas.py
cd sprint4 && python run_sprint4.py && cd ..
python pathfinder/find_paths.py --palika Siranchok Ajirkot
python pathfinder/find_paths.py --source 28.1037,84.6930,120 --objective reach
python pathfinder/find_paths.py --help
python sprint5/test_aepc.py
python sprint5/s5_check_schemes.py --region 3
python sprint5/aepc.py --flow 80 --date 03-23 --region 3 --a3000 1.5
```

## 8. Order if you want to rebuild everything
1. Sprint 1: `screen_palikas.py`
2. Sprint 2 (in `sprint2/`): `s2_2_clean.py`, then `s2_3_features.py`, `s2_4_train.py` (10–20 min) and `s2_5_route_test.py`. Skip `s2_1_download.py`, because the data is already included.
3. Sprint 3 (in `sprint3/`): `s3_1_download.py` (optional, needs internet), then `s3_2_water_layers.py` and `s3_3_maps.py`
4. Sprint 4: `run_sprint4.py`
5. Path finder, then Sprint 5: `s5_check_schemes.py` (it checks the newest path-finder run)

## 9. What data is included
| Data | Where | Included? |
|---|---|---|
| Copernicus 30 m elevation, 6 tiles (27–29°N, 83–86°E) | prototype/data/cop30_*.tif | No: `python get_data.py` |
| ESA WorldCover land cover | prototype/data/worldcover/ | No: `python get_data.py` |
| SRTM comparison tiles | prototype/data/sprint4/srtm_tiles/ | Yes |
| Palika boundaries, all of Nepal | data/local_level/ | Yes |
| Mapped canals, training samples, trained model | prototype/data/ | Yes |
| JRC surface water | prototype/data/sprint3/ | Yes |
| Elevation for other parts of Nepal | downloads on first use (~40 MB per tile) | When needed |
| CHIRPS rainfall (optional) | sprint3/s3_1_download.py | No (~1 GB) |

## 10. Read the results
- **CSV:** open in Excel.
- **PNG:** click to open in VS Code.
- **GPKG:** open in QGIS.
- **`docs/`:** code-explained, thesis-figures-explained, thesis-results-pack, literature-to-report-map.
- **README.md:** every folder has one. Right-click it and choose Open Preview.

## 11. If something goes wrong
| Message | Fix |
|---|---|
| python not recognised | Reinstall Python with "Add to PATH" ticked, or use `py` on Windows |
| ModuleNotFoundError | `.venv` is not active or not selected; repeat step 4's activate line and Select Interpreter |
| pip fails on rasterio or geopandas | Use Python 3.11 or 3.12, or the Anaconda route |
| No such file ... local_level.shp | Keep the folder layout as unzipped |
| Permission denied writing a .gpkg | Close QGIS or Excel, or move the folder out of OneDrive |
| Sprint 5 says "no catch3000_km2 column" | That path-finder run is older than sprint 5. Re-run the path finder (run 8) |
| urlopen error or timeout | That step needs internet |
| Very slow or out of memory | Choose fewer palikas |
