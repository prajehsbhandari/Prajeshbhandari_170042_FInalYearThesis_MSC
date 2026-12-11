"""
Sprint 4, step 1: does the feature engineering hold up statistically?

Sprint 2 engineered 17 features from the DEM and land cover. This step asks four questions a
marker will ask, each answered with a table or figure for Chapter 5.4:

  1. Which features differ between canal cells and background cells, and by how much?
     Effect size (Cliff's delta) + Mann-Whitney U with Benjamini-Hochberg correction, AND a
     cluster-level test (one value per cluster), because 22,000 cells from 36 places are not
     22,000 independent observations.
  2. Do some features say the same thing twice?  Spearman correlation + VIF.
  3. Which KIND of feature carries the signal?  Ablation: drop one feature group at a time and
     re-score the Random Forest under spatial cross-validation.
  4. When does engineering a feature matter?  The same raw vs engineered features in a
     logistic regression (sensitive to scale and shape) and a Random Forest (only uses order).
     Aspect in degrees is circular (359 and 1 are neighbours), so it becomes eastness/northness;
     catchment area is heavily skewed, so it becomes log10(area).
Plus partial-dependence curves: HOW the top features change the canal probability.

Usage:  python s4_1_features.py          (about 3 minutes)
Output: outputs/sprint4/feature_tests.csv, feature_vif.csv, feature_correlation.png,
        feature_ablation.csv, feature_encoding.csv, partial_dependence.png
"""
import os

import matplotlib
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import PartialDependenceDisplay
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from s4_common import (FEATURES, GROUPS, OUT, OUTER, S2, SEED, bh_qvalues, best_rf_params,
                       cliffs_delta, delta_label, load_samples, save_csv, vif)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

CORR_PRUNE = 0.8          # |Spearman rho| above this: keep only one feature of the pair


def spatial_cv(make_model, X, y, groups):
    """Mean ROC-AUC and average precision over the same 5 grouped folds as sprint 2."""
    auc, ap = [], []
    for tr, te in GroupKFold(n_splits=OUTER, shuffle=True, random_state=SEED).split(X, y, groups):
        m = make_model().fit(X[tr], y[tr])
        p = m.predict_proba(X[te])[:, 1]
        auc.append(roc_auc_score(y[te], p))
        ap.append(average_precision_score(y[te], p))
    return np.mean(auc), np.std(auc), np.mean(ap), np.std(ap)


def rf():
    return RandomForestClassifier(**best_rf_params(), random_state=SEED, n_jobs=-1)


def logit():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))


def univariate(s):
    """Question 1: per-feature difference, cell level and cluster level."""
    pos, neg = s[s.label == 1], s[s.label == 0]
    rows = []
    for f in FEATURES:
        d = cliffs_delta(pos[f], neg[f])
        p_cell = stats.mannwhitneyu(pos[f], neg[f]).pvalue
        # cluster level: in each cluster, canal median minus background median, then test
        # whether those 36 differences are centred on zero (Wilcoxon signed-rank)
        per = s.groupby(["cluster", "label"])[f].median().unstack().dropna()
        diff = per[1] - per[0]
        p_clu = stats.wilcoxon(diff).pvalue if (diff != 0).any() else 1.0
        rows.append(dict(feature=f, canal_median=pos[f].median(), background_median=neg[f].median(),
                         cliffs_delta=d, magnitude=delta_label(d), p_cell=p_cell,
                         clusters=len(diff), clusters_same_sign=float((np.sign(diff) == np.sign(d)).mean()),
                         p_cluster=p_clu))
    t = pd.DataFrame(rows)
    t["q_cell"] = bh_qvalues(t.p_cell)
    t["q_cluster"] = bh_qvalues(t.p_cluster)
    t["significant_cluster_level"] = t.q_cluster < 0.05
    return t.sort_values("cliffs_delta", key=np.abs, ascending=False)


def correlation(s):
    """Question 2: Spearman matrix (handles skew and monotone non-linear links) + VIF."""
    rho = s[FEATURES].corr(method="spearman")
    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(rho.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(FEATURES)), FEATURES, rotation=90)
    ax.set_yticks(range(len(FEATURES)), FEATURES)
    for i in range(len(FEATURES)):
        for j in range(len(FEATURES)):
            if i != j and abs(rho.values[i, j]) >= 0.5:
                ax.text(j, i, f"{rho.values[i, j]:.1f}", ha="center", va="center", fontsize=7)
    fig.colorbar(im, ax=ax, shrink=0.7, label="Spearman rho")
    ax.set_title("How strongly the engineered features move together")
    fig.savefig(os.path.join(OUT, "feature_correlation.png"), dpi=130, bbox_inches="tight")
    plt.close(fig)
    pairs = [(a, b, rho.loc[a, b]) for i, a in enumerate(FEATURES) for b in FEATURES[i + 1:]
             if abs(rho.loc[a, b]) >= CORR_PRUNE]
    return rho, vif(s[FEATURES]).sort_values(ascending=False), pairs


def prune(pairs, importance):
    """Drop the less important feature of every highly correlated pair."""
    drop = set()
    for a, b, _ in pairs:
        if a in drop or b in drop:
            continue
        drop.add(a if importance.get(a, 0) < importance.get(b, 0) else b)
    return [f for f in FEATURES if f not in drop], sorted(drop)


def main():
    os.makedirs(OUT, exist_ok=True)
    s = load_samples()
    y, groups = s.label.values, s.cluster.values
    print(f"{len(s)} cells ({y.sum()} canal), {len(set(groups))} clusters")

    # 1 ---------------------------------------------------------------------------------
    t = univariate(s)
    save_csv(t.round(4), "feature_tests.csv", index=False)
    print("\n1. canal vs background, largest effects first")
    print(t[["feature", "canal_median", "background_median", "cliffs_delta", "magnitude",
             "q_cell", "clusters_same_sign", "q_cluster"]].round(3).to_string(index=False))
    print(f"   significant at cell level: {(t.q_cell < 0.05).sum()}/{len(t)};"
          f" at cluster level: {t.significant_cluster_level.sum()}/{len(t)}"
          "  (the cluster-level count is the honest one)")

    # 2 ---------------------------------------------------------------------------------
    rho, v, pairs = correlation(s)
    save_csv(v.round(2).rename("vif").to_frame(), "feature_vif.csv")
    print("\n2. multicollinearity: VIF above 5 =", ", ".join(f"{k} {x:.1f}" for k, x in v.items() if x > 5) or "none")
    print("   pairs with |rho| >= %.1f:" % CORR_PRUNE,
          "; ".join(f"{a}~{b} {r:.2f}" for a, b, r in pairs) or "none")

    # 3 ---------------------------------------------------------------------------------
    imp = pd.read_csv(os.path.join(S2, "feature_importance.csv"), index_col=0).iloc[:, 0]
    kept, dropped = prune(pairs, imp.to_dict())
    sets = {"all 17 features": FEATURES}
    for g, cols in GROUPS.items():
        sets[f"without {g}"] = [f for f in FEATURES if f not in cols]
        sets[f"only {g}"] = cols
    sets[f"pruned (|rho|<{CORR_PRUNE}), {len(kept)} features"] = kept
    sets["slope only"] = ["slope_deg"]
    print("\n3. ablation under spatial cross-validation (random forest, sprint 2 settings)")
    rows = []
    for name, cols in sets.items():
        a, a_sd, ap, ap_sd = spatial_cv(rf, s[cols].values, y, groups)
        rows.append(dict(feature_set=name, n_features=len(cols), roc_auc=a, roc_auc_sd=a_sd,
                         avg_precision=ap, avg_precision_sd=ap_sd))
        print(f"   {name:<40} AUC {a:.3f} +/- {a_sd:.3f}   AP {ap:.3f}")
    abl = pd.DataFrame(rows)
    base = abl.loc[0, "roc_auc"]
    abl["auc_change_vs_all"] = abl.roc_auc - base
    save_csv(abl.round(4), "feature_ablation.csv", index=False)
    print(f"   pruning dropped: {', '.join(dropped) or 'nothing'}")

    # 4 ---------------------------------------------------------------------------------
    raw = s.copy()
    raw["aspect_deg"] = np.degrees(np.arctan2(s.eastness, s.northness)) % 360
    raw["area_km2"] = 10 ** s.log_area_km2
    raw_cols = [f for f in FEATURES if f not in ("eastness", "northness", "log_area_km2")] + ["aspect_deg", "area_km2"]
    enc = []
    for model_name, make in [("logistic regression", logit), ("random forest", rf)]:
        for label, cols in [("raw (aspect in degrees, area in km2)", raw_cols),
                            ("engineered (eastness/northness, log10 area)", FEATURES)]:
            a, a_sd, ap, _ = spatial_cv(make, raw[cols].values, y, groups)
            enc.append(dict(model=model_name, features=label, roc_auc=a, roc_auc_sd=a_sd, avg_precision=ap))
    enc = pd.DataFrame(enc)
    save_csv(enc.round(4), "feature_encoding.csv", index=False)
    print("\n4. does encoding matter?\n", enc.round(3).to_string(index=False))

    # partial dependence: how the top 4 features move the probability --------------------
    top = [f for f in imp.sort_values(ascending=False).index if f in FEATURES][:4]
    Xf = s[FEATURES].astype("float64")
    model = rf().fit(Xf, y)
    fig, ax = plt.subplots(1, len(top), figsize=(4 * len(top), 3.6))
    PartialDependenceDisplay.from_estimator(model, Xf, top, ax=ax, grid_resolution=40,
                                            percentiles=(0.02, 0.98))
    fig.suptitle("Partial dependence: average canal probability as one feature changes")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "partial_dependence.png"), dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"\nsaved tables and figures to {OUT}")


if __name__ == "__main__":
    main()
