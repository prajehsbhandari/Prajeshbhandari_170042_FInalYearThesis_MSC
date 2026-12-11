"""
Sprint 2, step 4: train and tune the canal model, with honest (spatial) evaluation.

Question the model answers: "how much does this 30 m cell look like the places where people
actually built canals?" Its probability p becomes the routing cost in step 5: cost = 1 + 4(1-p).

Models compared (all scored on clusters they never saw):
  A  logistic regression on slope only   -> the hand-made slope rule of sprint 1, as a model
  B  logistic regression on all features -> is a simple linear model enough?
  C  random forest, tuned                -> the proposed model
  C' the same forest scored with a RANDOM split -> shows how much a random split flatters
     a spatial model (nearby cells leak between training and testing)

Tuning is nested: inside each outer fold, a randomised search with its own grouped folds picks
the hyperparameters, so the outer score never sees data used for tuning.


Usage:  python s2_4_train.py
Output: outputs/sprint2/model_scores.csv, feature_importance.png, best_params.json,
        cluster_folds.csv, data/models/rf_final.joblib
"""
import json
import os

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold, KFold, RandomizedSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from s2_common import DATA, FEATURES, OUT, SEED

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUTER, INNER, N_ITER = 5, 3, 12
GRID = {"n_estimators": [200, 400], "max_depth": [8, 12, 20, None],
        "min_samples_leaf": [1, 5, 20, 50], "max_features": ["sqrt", 0.5, 0.8],
        "class_weight": [None, "balanced"]}


def tuned_rf(X, y, groups):
    search = RandomizedSearchCV(
        RandomForestClassifier(random_state=SEED, n_jobs=-1), GRID, n_iter=N_ITER,
        scoring="average_precision", random_state=SEED,
        cv=GroupKFold(n_splits=INNER, shuffle=True, random_state=SEED))
    search.fit(X, y, groups=groups)
    return search.best_estimator_, search.best_params_


def scores(y, p):
    return roc_auc_score(y, p), average_precision_score(y, p)


def main():
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(os.path.join(DATA, "models"), exist_ok=True)
    s = pd.read_parquet(os.path.join(DATA, "samples.parquet"))
    X, y, groups = s[FEATURES].values, s["label"].values, s["cluster"].values
    print(f"{len(s)} samples, {y.mean():.0%} canal cells, {len(set(groups))} clusters")

    outer = GroupKFold(n_splits=OUTER, shuffle=True, random_state=SEED)
    folds = {}
    rec, imps = [], []
    for f, (tr, te) in enumerate(outer.split(X, y, groups)):
        folds.update({int(g): f for g in set(groups[te])})
        models = {
            "A slope-only logistic": make_pipeline(StandardScaler(), LogisticRegression()),
            "B all-feature logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        }
        for name, m in models.items():
            cols = [FEATURES.index("slope_deg")] if name.startswith("A") else slice(None)
            m.fit(X[tr][:, cols], y[tr])
            rec.append((f, name, *scores(y[te], m.predict_proba(X[te][:, cols])[:, 1])))
        rf, params = tuned_rf(X[tr], y[tr], groups[tr])
        p = rf.predict_proba(X[te])[:, 1]
        rec.append((f, "C random forest (tuned)", *scores(y[te], p)))
        pi = permutation_importance(rf, X[te], y[te], scoring="average_precision",
                                    n_repeats=5, random_state=SEED, n_jobs=-1)
        imps.append(pi.importances_mean)
        print(f"fold {f}: {len(set(groups[te]))} test clusters, RF AUC {rec[-1][2]:.3f} "
              f"AP {rec[-1][3]:.3f}  params {params}")

    # final hyperparameters from all data, then C' (random split) for the leakage comparison
    rf_final, best = tuned_rf(X, y, groups)
    for f, (tr, te) in enumerate(KFold(n_splits=OUTER, shuffle=True, random_state=SEED).split(X)):
        m = clone(rf_final).fit(X[tr], y[tr])
        rec.append((f, "C' same forest, RANDOM split", *scores(y[te], m.predict_proba(X[te])[:, 1])))

    df = pd.DataFrame(rec, columns=["fold", "model", "roc_auc", "avg_precision"])
    summary = df.groupby("model")[["roc_auc", "avg_precision"]].agg(["mean", "std"]).round(3)
    print("\n", summary.to_string())
    print(f"(a model that guesses has AUC 0.5 and average precision {y.mean():.2f})")
    df.to_csv(os.path.join(OUT, "model_scores_by_fold.csv"), index=False)
    summary.to_csv(os.path.join(OUT, "model_scores.csv"))

    with open(os.path.join(OUT, "best_params.json"), "w") as fh:
        json.dump(best, fh, indent=2)
    pd.Series(folds, name="fold").rename_axis("cluster").to_csv(os.path.join(OUT, "cluster_folds.csv"))
    joblib.dump(rf_final, os.path.join(DATA, "models", "rf_final.joblib"), compress=3)

    imp = pd.Series(np.mean(imps, axis=0), index=FEATURES).sort_values()
    imp.to_csv(os.path.join(OUT, "feature_importance.csv"))
    fig, ax = plt.subplots(figsize=(7, 6))
    imp.plot.barh(ax=ax, color="#3b6ea5")
    ax.set_xlabel("drop in average precision when the feature is shuffled")
    ax.set_title("Which terrain features the canal model relies on\n(permutation importance, held-out clusters)")
    fig.savefig(os.path.join(OUT, "feature_importance.png"), dpi=130, bbox_inches="tight")
    print("\nbest hyperparameters:", best)
    print("top features:", ", ".join(imp.index[::-1][:5]))


if __name__ == "__main__":
    main()
