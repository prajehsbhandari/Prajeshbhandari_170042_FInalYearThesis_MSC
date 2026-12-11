"""
Sprint 2, step 3: feature engineering and the training table.

For every group of nearby canals ("cluster") the script cuts a window of terrain around them,
computes 17 features for every 30 m cell, and samples:
  * positives  = cells a cleaned canal passes through (label 1)
  * background = random cells at least 90 m from any mapped canal (label 0), 3 per positive

Features (see s2_common.FEATURES), and why each might matter for where canals get built:
  slope, eastness/northness, curvature, TPI at 150 m and 510 m, roughness, 1 km relief,
  catchment area, wetness index (TWI), distance to stream, height above the nearest stream,
  and land-cover fractions (crop, tree, grass/shrub, built, bare) from ESA WorldCover.

Each cluster is >= 4 km from every other, so "cluster" is used as the group for spatial
cross-validation in step 4: no canal is ever in training and testing at the same time.

Usage:  python s2_3_features.py
Output: data/samples.parquet, outputs/sprint2/clusters.csv
"""
import os
import time

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy import ndimage

from s2_common import (CELL, DATA, FEATURES, NEG_MIN_DIST, NEG_PER_POS, OUT, SEED, UTM,
                       burn_lines, cluster_window, clusters_of, feature_matrix)


def main():
    os.makedirs(OUT, exist_ok=True)
    canals = gpd.read_parquet(os.path.join(DATA, "canals_clean.parquet")).to_crs(UTM)
    every = gpd.read_parquet(os.path.join(DATA, "canals_raw.parquet")).to_crs(UTM)
    canals["cluster"] = clusters_of(canals)
    canals[["canal_id", "cluster"]].to_csv(os.path.join(OUT, "canal_clusters.csv"), index=False)
    rng = np.random.default_rng(SEED)
    rows, info = [], []
    print(f"{len(canals)} canals in {canals.cluster.nunique()} clusters")

    for k, grp in canals.groupby("cluster"):
        t0 = time.time()
        win = cluster_window(grp.total_bounds)
        tr, shape = win["transform"], win["shape"]
        pos = burn_lines(list(grp.geometry), tr, shape)
        any_canal = burn_lines(list(every.geometry.clip(
            [tr.c, tr.f - shape[0] * CELL, tr.c + shape[1] * CELL, tr.f])), tr, shape) | pos
        far = ndimage.distance_transform_edt(~any_canal) * CELL >= NEG_MIN_DIST

        pr, pc = np.nonzero(pos)
        cand = np.flatnonzero(far)
        neg = rng.choice(cand, size=min(len(cand), NEG_PER_POS * len(pr)), replace=False)
        nr, nc = np.unravel_index(neg, shape)
        r = np.concatenate([pr, nr])
        c = np.concatenate([pc, nc])
        df = pd.DataFrame(feature_matrix(win, r, c), columns=FEATURES)
        df["label"] = np.r_[np.ones(len(pr), int), np.zeros(len(nr), int)]
        df["cluster"] = k
        df["x"] = tr.c + (c + 0.5) * CELL
        df["y"] = tr.f - (r + 0.5) * CELL
        rows.append(df)
        info.append(dict(cluster=k, canals=len(grp), km=round(grp.length.sum() / 1000, 1),
                         cells=shape[0] * shape[1], positives=len(pr), seconds=round(time.time() - t0)))
        print(f"  cluster {k:>3}: {len(grp):>3} canals, grid {shape}, {len(pr)} canal cells, "
              f"{time.time() - t0:.0f}s")

    samples = pd.concat(rows, ignore_index=True)
    samples.to_parquet(os.path.join(DATA, "samples.parquet"))
    pd.DataFrame(info).to_csv(os.path.join(OUT, "clusters.csv"), index=False)
    print(f"\n{len(samples)} samples ({samples.label.sum()} canal cells) saved to data/samples.parquet")
    print("\nmean feature value, canal cells vs background:")
    print(samples.groupby("label")[FEATURES].mean().T.round(2).to_string())


if __name__ == "__main__":
    main()
