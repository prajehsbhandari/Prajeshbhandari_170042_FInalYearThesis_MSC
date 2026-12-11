# Sprint 2: learning canal costs from real canals

> Code written by Claude (AI) as a research assistant for this project. Run it, read it and change it yourself, and be ready to explain every step. Declare AI assistance as your college requires.

## What it does

Sprint 1 routed canals with a hand-made cost (steeper ground costs more). Sprint 2 replaces that guess with a cost **learned from canals people actually built**, then tests whether it finds routes closer to real canals. That test answers RQ1.

| Step | Script | What it does | Output |
|---|---|---|---|
| 1 Download | `s2_1_download.py` | OSM canals for central Nepal (via the Overture Maps open dataset on AWS), Copernicus DEM tiles, ESA WorldCover land cover | `data/canals_raw.parquet`, DEM and land-cover tiles |
| 2 Clean | `s2_2_clean.py` | 7 logged rules: lines only, inside Nepal, canal/ditch not drain, no drinking-water pipes, ≥150 m, hill terrain, gravity-plausible gradient | `data/canals_clean.parquet`, `outputs/sprint2/cleaning_log.csv`, `canals_clean.gpkg` |
| 3 Features | `s2_3_features.py` | 17 features per 30 m cell (terrain, hydrology, land cover); canal cells vs background cells; canals grouped into clusters ≥4 km apart | `data/samples.parquet` |
| 4 Train | `s2_4_train.py` | Slope-only logistic vs all-feature logistic vs tuned Random Forest, with nested spatial cross-validation; random split for comparison; permutation importance | `outputs/sprint2/model_scores.csv`, `feature_importance.png`, `best_params.json` |
| 5 Route test | `s2_5_route_test.py` | Routes each real canal's start to end with the same gravity rules using straight line, slope cost and learned cost, then scores each route against the real canal | `outputs/sprint2/route_test.csv`, `route_summary.csv`, `route_examples.png` |

`s2_common.py` holds the settings and shared functions. Every setting is a choice to justify in Chapter 3.

## How to run it on your laptop

```bash
conda activate mhp                         # the environment from sprint 1
pip install pyarrow scikit-learn scipy joblib
cd prototype/sprint2
python s2_1_download.py      # ~1 GB of tiles the first time
python s2_2_clean.py         # ~30 s
python s2_3_features.py      # ~30 s
python s2_4_train.py         # ~10-20 min (nested tuning)
python s2_5_route_test.py    # see the run time in the log
```

## Things to say honestly in the thesis

- **The data is small.** After cleaning there are 134 canals (133 km) across 18 districts, and only 15 in Gorkha. That's why the model trains on the region, not on Gorkha alone.
- **OSM is incomplete and biased** towards places volunteers mapped, such as hydropower projects and Pokhara. The model learns "where mapped canals are", which is close to, but not the same as, "where canals can be built".
- **Land cover is partly circular.** Cropland is often there *because* of a canal. That's useful for siting new canals, which should reach farmland, but it means the model is not purely about terrain.
- **The random split flatters the model.** Compare the spatial and random scores: the gap is your evidence that spatial cross-validation was necessary.
