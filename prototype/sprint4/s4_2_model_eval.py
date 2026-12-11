"""
Sprint 4, step 2: how good is the canal model, and how sure are we?

Sprint 2 reported a mean and standard deviation over 5 folds. Five numbers make a weak
interval, so this step keeps every held-out prediction ("out-of-fold") and asks:

  1. 95% confidence intervals for ROC-AUC and average precision, by resampling whole clusters
     (cluster bootstrap), for the slope-only logistic (A), all-feature logistic (B) and RF (C).
  2. Is C really better than A and B?  Interval and p-value for the PAIRED difference: the same
     resampled clusters score both models, so luck in the data cancels out.
  3. Classification metrics at a threshold chosen WITHOUT the test fold (inner CV on the
     training clusters, maximising F1): precision, recall, F1, MCC and the confusion matrix.
  4. Calibration: does p = 0.7 mean "canal 70% of the time"?  Brier score + reliability curve.
     This matters because sprint 2 turns p straight into a routing cost.
  5. Spatial autocorrelation of the residuals (a correlogram by distance band): how far apart cells
     must be before they stop sharing information. Evidence for the size of the spatial folds.

Note: the RF uses the hyperparameters sprint 2's nested search picked on all the data, so its
scores here can be a little optimistic. The headline score stays sprint 2's nested 0.81; this
step adds the uncertainty around it.

Usage:  python s4_2_model_eval.py        (about 3 minutes)
Output: outputs/sprint4/model_ci.csv, model_differences.csv, classification_report.csv,
        oof_predictions.parquet, residual_correlogram.csv, model_curves.png
"""
import os

import matplotlib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix,
                             f1_score, matthews_corrcoef, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from s4_common import (FEATURES, OUT, OUTER, SEED, best_rf_params, boot_p, cluster_bootstrap,
                       describe_ci, load_samples, spatial_correlogram, save_csv)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

MODELS = {
    "A slope-only logistic": (["slope_deg"], lambda: make_pipeline(StandardScaler(), LogisticRegression())),
    "B all-feature logistic": (FEATURES, lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))),
    "C random forest": (FEATURES, lambda: RandomForestClassifier(**best_rf_params(), random_state=SEED, n_jobs=-1)),
}
BANDS = [(0, 250), (250, 500), (500, 1000), (1000, 2000), (2000, 4000), (4000, 8000)]


def f1_threshold(y, p):
    """The probability cut-off that maximises F1 on the data given."""
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
    return float(thr[np.argmax(f1[:-1])])


def out_of_fold(s):
    """Held-out probability for every cell, plus a held-out yes/no from an F1 threshold that
    was tuned only on the training clusters of each fold."""
    y, groups = s.label.values, s.cluster.values
    oof = pd.DataFrame({"cluster": groups, "label": y, "x": s.x.values, "y": s.y.values})
    for name, (cols, make) in MODELS.items():
        X = s[cols].values
        p = np.zeros(len(s))
        hard = np.zeros(len(s), int)
        for tr, te in GroupKFold(n_splits=OUTER, shuffle=True, random_state=SEED).split(X, y, groups):
            m = make().fit(X[tr], y[tr])
            p[te] = m.predict_proba(X[te])[:, 1]
            inner = cross_val_predict(clone(m), X[tr], y[tr], groups=groups[tr], method="predict_proba",
                                      cv=GroupKFold(n_splits=3, shuffle=True, random_state=SEED))[:, 1]
            hard[te] = (p[te] >= f1_threshold(y[tr], inner)).astype(int)
        oof[f"p_{name[0]}"] = p
        oof[f"yhat_{name[0]}"] = hard
        print(f"  {name}: out-of-fold AUC {roc_auc_score(y, p):.3f}")
    return oof


def main():
    os.makedirs(OUT, exist_ok=True)
    s = load_samples()
    print("fitting the three models on 5 spatial folds")
    oof = out_of_fold(s)
    oof.to_parquet(os.path.join(OUT, "oof_predictions.parquet"))
    keys = [n[0] for n in MODELS]

    # 1. confidence intervals (one bootstrap, all models and both metrics at once) ---------
    def all_scores(d):
        out = []
        for k in keys:
            out += [roc_auc_score(d.label, d[f"p_{k}"]), average_precision_score(d.label, d[f"p_{k}"])]
        return np.array(out)
    print(f"cluster bootstrap ({oof.cluster.nunique()} clusters resampled)")
    est, lo, hi, reps = cluster_bootstrap(oof, "cluster", all_scores)
    rows = []
    for i, name in enumerate(MODELS):
        rows.append(dict(model=name, roc_auc=est[2 * i], auc_low=lo[2 * i], auc_high=hi[2 * i],
                         avg_precision=est[2 * i + 1], ap_low=lo[2 * i + 1], ap_high=hi[2 * i + 1]))
    ci = pd.DataFrame(rows)
    save_csv(ci.round(4), "model_ci.csv", index=False)
    print("\n1. scores with 95% cluster-bootstrap intervals")
    for r in rows:
        print(f"   {r['model']:<24} AUC {describe_ci(r['roc_auc'], r['auc_low'], r['auc_high'])}"
              f"   AP {describe_ci(r['avg_precision'], r['ap_low'], r['ap_high'])}")
    print(f"   (no-skill: AUC 0.5, AP {oof.label.mean():.2f})")

    # 2. paired differences ----------------------------------------------------------------
    diffs = []
    for a, b in [("C", "A"), ("C", "B"), ("B", "A")]:
        ia, ib = keys.index(a), keys.index(b)
        for m, off in [("roc_auc", 0), ("avg_precision", 1)]:
            d = reps[:, 2 * ia + off] - reps[:, 2 * ib + off]
            diffs.append(dict(comparison=f"{a} minus {b}", metric=m, difference=est[2 * ia + off] - est[2 * ib + off],
                              low=np.percentile(d, 2.5), high=np.percentile(d, 97.5), p_value=boot_p(d)))
    diffs = pd.DataFrame(diffs)
    save_csv(diffs.round(4), "model_differences.csv", index=False)
    print("\n2. paired differences (same resampled clusters for both models)")
    print(diffs.round(3).to_string(index=False))

    # 3. classification at a threshold chosen without the test fold ------------------------
    rep = []
    for k, name in zip(keys, MODELS):
        yh = oof[f"yhat_{k}"]
        tn, fp, fn, tp = confusion_matrix(oof.label, yh).ravel()
        rep.append(dict(model=name, precision=precision_score(oof.label, yh), recall=recall_score(oof.label, yh),
                        f1=f1_score(oof.label, yh), mcc=matthews_corrcoef(oof.label, yh),
                        brier=brier_score_loss(oof.label, oof[f"p_{k}"]), tp=tp, fp=fp, fn=fn, tn=tn))
    rep = pd.DataFrame(rep)
    save_csv(rep.round(4), "classification_report.csv", index=False)
    print("\n3. held-out classification (threshold tuned on training clusters only)")
    print(rep.round(3).to_string(index=False))
    print(f"   Brier score of always guessing the base rate: {oof.label.mean() * (1 - oof.label.mean()):.3f}")

    # 5. residual spatial autocorrelation --------------------------------------------------
    oof["resid_C"] = oof.label - oof.p_C
    parts = []
    for v, label in [("label", "canal label"), ("resid_C", "RF residual")]:
        cg = spatial_correlogram(oof.x.values, oof.y.values, oof[v].values, BANDS)
        cg.insert(0, "variable", label)
        parts.append(cg)
    cg = pd.concat(parts)
    save_csv(cg.round(4), "residual_correlogram.csv", index=False)
    print("\n5. spatial correlogram (near 0 = cells that far apart no longer share information)")
    print(cg.pivot(index="band_km", columns="variable", values="correlation").reindex(
        [f"{a / 1000:g}-{b / 1000:g}" for a, b in BANDS]).round(3).to_string())

    # figure: ROC, precision-recall, reliability -------------------------------------------
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
    for k, name in zip(keys, MODELS):
        p = oof[f"p_{k}"]
        fpr, tpr, _ = roc_curve(oof.label, p)
        ax[0].plot(fpr, tpr, label=f"{name} ({roc_auc_score(oof.label, p):.2f})")
        pr, rc, _ = precision_recall_curve(oof.label, p)
        ax[1].plot(rc, pr, label=name)
        fr, mp_ = calibration_curve(oof.label, p, n_bins=10, strategy="quantile")
        ax[2].plot(mp_, fr, "o-", label=name)
    ax[0].plot([0, 1], [0, 1], "k:", lw=1)
    ax[0].set(xlabel="false positive rate", ylabel="true positive rate", title="ROC (held-out clusters)")
    ax[1].axhline(oof.label.mean(), color="k", ls=":", lw=1)
    ax[1].set(xlabel="recall", ylabel="precision", title="Precision-recall")
    ax[2].plot([0, 1], [0, 1], "k:", lw=1)
    ax[2].set(xlabel="predicted probability", ylabel="observed share of canal cells", title="Reliability (calibration)")
    for a in ax:
        a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "model_curves.png"), dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"\nsaved tables and figures to {OUT}")


if __name__ == "__main__":
    main()
