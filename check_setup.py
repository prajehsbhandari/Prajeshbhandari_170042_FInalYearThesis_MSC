"""Checks that Python, the libraries and the data are in place. Run: python check_setup.py
Every line starting with !! names something missing."""
import importlib
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
P = os.path.join(HERE, "prototype")
bad = 0


def say(ok, text):
    global bad
    bad += not ok
    print(("ok  " if ok else "!!  ") + text)


v = sys.version_info
say((3, 10) <= v[:2] <= (3, 13), f"Python {v.major}.{v.minor} (3.11 or 3.12 recommended)")
for mod in ["numpy", "scipy", "pandas", "matplotlib", "rasterio", "geopandas", "pyogrio", "pyarrow",
            "shapely", "sklearn", "joblib"]:
    try:
        m = importlib.import_module(mod)
        say(True, f"{mod} {getattr(m, '__version__', '')}")
    except Exception as e:  # noqa: BLE001
        say(False, f"{mod} not installed ({e}); activate .venv and run: pip install -r requirements.txt")

files = {
    "Copernicus elevation tiles": [os.path.join(P, "data", f"cop30_N{a}_E{b:03d}.tif")
                                   for a in (27, 28) for b in (83, 84, 85)],
    "palika boundaries": [os.path.join(HERE, "data", "local_level", "local_level.shp")],
    "ESA WorldCover land cover": [os.path.join(P, "data", "worldcover", f"ESA_WorldCover_10m_2021_v200_N27E{b:03d}_Map.tif") for b in (81, 84)],
    "canal training samples": [os.path.join(P, "data", "samples.parquet")],
    "trained Random Forest": [os.path.join(P, "data", "models", "rf_final.joblib")],
    "SRTM comparison tiles": [os.path.join(P, "data", "sprint4", "srtm_tiles")],
    "JRC surface water": [os.path.join(P, "data", "sprint3", "jrc_occurrence.tif")],
    "sprint 5 AEPC rules": [os.path.join(P, "sprint5", "aepc.py")],
}
for name, paths in files.items():
    missing = [p for p in paths if not os.path.exists(p)]
    hint = "  -> run: python get_data.py" if name in ("Copernicus elevation tiles", "ESA WorldCover land cover") else ""
    say(not missing, name + ("" if not missing else f": missing {missing[0]}{hint}"))

if not bad:
    sys.path.insert(0, os.path.join(P, "sprint5"))
    import aepc
    q11, qd = aepc.design_flow(aepc.mip_monthly(80, 3, 23, 3))
    say(abs(qd - 73.389) < 0.002, f"AEPC manual example reproduced (design flow {qd:.3f} l/s)")
print("ALL READY" if not bad else f"{bad} PROBLEM(S): fix the !! lines above")
