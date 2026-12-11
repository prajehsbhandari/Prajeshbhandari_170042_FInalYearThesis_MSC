"""
Sprint 2, step 5: the RQ1 test. Do routes built with the learned cost follow real canals more
closely than routes built with the slope-only cost?

For each cleaned canal 300 m to 2.5 km long:
  1. take its higher end as the intake and its lower end as the goal
  2. set the canal gradient from the DEM drop between the ends (clipped to 1:3000 .. 1:20)
  3. route intake -> goal with the SAME gravity rules three ways:
       straight  : a straight line (no terrain at all)
       slope     : sprint 1's hand-made cost, 1 + (slope/30)^2
       learned   : 1 + 4 * (1 - p), p from a Random Forest trained WITHOUT this canal's fold
  4. score each route against the real canal:
       coverage_60m : share of the real canal's length within 60 m of the route (2 cells)
       offset_m     : mean distance from points on the real canal to the route


Usage:  python s2_5_route_test.py
Output: outputs/sprint2/route_test.csv, route_summary.csv, route_examples.png
"""
import json
import os
import time

import geopandas as gpd
import matplotlib
import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.stats import wilcoxon
from shapely.geometry import LineString
from sklearn.ensemble import RandomForestClassifier

from s2_common import (CELL, DATA, FEATURES, OUT, SEED, UTM, cluster_window, feature_matrix,
                       mp)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

MIN_LEN, MAX_LEN, PAD = 300.0, 2500.0, 600.0
_models = {}


def fold_model(fold, samples, params):
    """Random Forest trained on every fold except this one (cached)."""
    if fold not in _models:
        tr = samples[samples["fold"] != fold]
        _models[fold] = RandomForestClassifier(random_state=SEED, n_jobs=-1, **params).fit(
            tr[FEATURES].values, tr["label"].values)
    return _models[fold]


def to_rc(tr, x, y):
    return int((tr.f - y) // CELL), int((x - tr.c) // CELL)


def path_line(path, tr, r0, c0):
    pts = [(tr.c + (c + c0 + 0.5) * CELL, tr.f - (r + r0 + 0.5) * CELL) for r, c, *_ in path]
    return LineString(pts) if len(pts) > 1 else None


def score(real, route):
    if route is None:
        return np.nan, np.nan
    cov = real.intersection(route.buffer(60)).length / real.length
    pts = [real.interpolate(d) for d in np.arange(0, real.length, CELL)]
    return cov, float(np.mean([route.distance(p) for p in pts]))


def main():
    canals = gpd.read_parquet(os.path.join(DATA, "canals_clean.parquet")).to_crs(UTM)
    canals = canals.merge(pd.read_csv(os.path.join(OUT, "canal_clusters.csv")), on="canal_id")
    folds = pd.read_csv(os.path.join(OUT, "cluster_folds.csv")).set_index("cluster")["fold"]
    samples = pd.read_parquet(os.path.join(DATA, "samples.parquet"))
    samples["fold"] = samples["cluster"].map(folds)
    params = json.load(open(os.path.join(OUT, "best_params.json")))
    test = canals[(canals.length >= MIN_LEN) & (canals.length <= MAX_LEN)]
    print(f"route test on {len(test)} canals ({MIN_LEN:.0f} m to {MAX_LEN:.0f} m long)")

    rows, examples = [], []
    for k, grp in test.groupby("cluster"):
        fold = int(folds[k])
        win = cluster_window(canals[canals.cluster == k].total_bounds)
        tr, dem = win["transform"], win["dem"]
        p = fold_model(fold, samples, params).predict_proba(feature_matrix(win))[:, 1]
        costs = {"slope": mp.slope_cost(dem, CELL)[0],
                 "learned": 1 + 4 * (1 - p.reshape(win["shape"]))}
        half_relief = mp.slope_cost(dem, CELL)[2]
        smooth = ndimage.uniform_filter(dem, 3)

        for _, cn in grp.iterrows():
            real = cn.geometry
            xmin, ymin, xmax, ymax = real.bounds
            r0, c0 = to_rc(tr, xmin - PAD, ymax + PAD)
            r1, c1 = to_rc(tr, xmax + PAD, ymin - PAD)
            r0, c0 = max(r0, 0), max(c0, 0)
            sub = (slice(r0, r1 + 1), slice(c0, c1 + 1))
            a, b = [to_rc(tr, *real.coords[i]) for i in (0, -1)]
            if smooth[a] < smooth[b]:
                a, b = b, a                                    # start at the higher end
            drop = smooth[a] - smooth[b]
            S = float(np.clip(drop / (1.15 * real.length), 1 / 3000, 1 / 20))
            start, goal = (a[0] - r0, a[1] - c0), (b[0] - r0, b[1] - c0)
            base = dict(canal_id=cn.canal_id, cluster=k, fold=fold, district=cn.district,
                        palika=cn.palika, length_m=round(real.length), gradient=round(S, 5))

            straight = LineString([real.coords[0], real.coords[-1]])
            cov, off = score(real, straight)
            rows.append({**base, "method": "straight", "feasible": True, "coverage_60m": cov,
                         "offset_m": off, "seconds": 0})
            routes = {}
            for name, cost in costs.items():
                t0 = time.time()
                path, _ = mp.gravity_route(dem[sub], cost[sub], start, cell=CELL, slope=S,
                                           max_len=1.6 * real.length + 300, goal=goal,
                                           half_relief=half_relief[sub])
                routes[name] = path_line(path, tr, r0, c0) if path else None
                cov, off = score(real, routes[name])
                rows.append({**base, "method": name, "feasible": path is not None,
                             "coverage_60m": cov, "offset_m": off,
                             "seconds": round(time.time() - t0, 1)})
            examples.append((cn.canal_id, real, routes, dem, tr))
        print(f"  cluster {k:>3} (fold {fold}): {len(grp)} canals done")

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "route_test.csv"), index=False)

    wide = df.pivot(index="canal_id", columns="method", values="coverage_60m")
    both = wide.dropna(subset=["slope", "learned"])
    summ = df.groupby("method").agg(canals=("canal_id", "size"), feasible=("feasible", "mean"),
                                    median_coverage=("coverage_60m", "median"),
                                    mean_coverage=("coverage_60m", "mean"),
                                    median_offset_m=("offset_m", "median")).round(3)
    summ.to_csv(os.path.join(OUT, "route_summary.csv"))
    print("\n", summ.to_string())
    if len(both) >= 6:
        stat = wilcoxon(both["learned"], both["slope"])
        print(f"\npaired, {len(both)} canals feasible both ways: learned beats slope on "
              f"{(both.learned > both.slope).mean():.0%}, ties {(both.learned == both.slope).mean():.0%}; "
              f"mean coverage {both.learned.mean():.2f} vs {both.slope.mean():.2f}; "
              f"Wilcoxon p = {stat.pvalue:.3f}")

    # six examples where the two costs disagree most
    diff = (wide["learned"].fillna(0) - wide["slope"].fillna(0)).abs().sort_values(ascending=False)
    pick = [e for e in examples if e[0] in set(diff.index[:6])]
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    for ax, (cid, real, routes, dem, tr) in zip(axes.ravel(), pick):
        xmin, ymin, xmax, ymax = real.buffer(400).bounds
        ext = (tr.c, tr.c + dem.shape[1] * CELL, tr.f - dem.shape[0] * CELL, tr.f)
        ax.imshow(dem, cmap="terrain", extent=ext)
        ax.contour(dem, levels=np.arange(0, 6000, 20), colors="k", linewidths=0.2,
                   extent=ext, origin="upper")
        ax.plot(*real.xy, "k-", lw=4, label="real canal (OSM)")
        for name, col in [("slope", "tab:blue"), ("learned", "tab:red")]:
            if routes[name] is not None:
                ax.plot(*routes[name].xy, color=col, lw=2, label=f"{name} cost")
        ax.set_xlim(xmin, xmax); ax.set_ylim(ymin, ymax)
        ax.set_title(f"canal {cid}"); ax.set_xticks([]); ax.set_yticks([])
    axes.ravel()[0].legend(loc="lower left", fontsize=8)
    fig.suptitle("Real canals (black) vs gravity routes: slope cost (blue), learned cost (red)")
    fig.savefig(os.path.join(OUT, "route_examples.png"), dpi=120, bbox_inches="tight")
    print("saved outputs/sprint2/route_test.csv, route_summary.csv, route_examples.png")


if __name__ == "__main__":
    main()
