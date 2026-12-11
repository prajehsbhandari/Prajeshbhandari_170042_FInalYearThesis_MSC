"""
Sprint 4 shared helpers: the statistics that turn sprint 1-3 outputs into thesis evidence.

Sprints 1-3 built the tool. Sprint 4 asks "how sure are we?" of every number it produces:
  effect sizes and multiple-testing control  -> which engineered features really differ
  multicollinearity (VIF, Spearman)          -> which features say the same thing twice
  cluster bootstrap confidence intervals     -> how much a score would move with other canals
  paired non-parametric tests and equivalence -> did the learned cost beat the slope cost (H1)?
  Bland-Altman agreement                     -> how much two free DEMs disagree on height
  AHP with a consistency ratio, entropy weights, Monte Carlo -> how stable the scheme ranking is


"""
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)                      # the prototype/ folder
sys.path.insert(0, os.path.join(ROOT, "sprint2"))
from s2_common import CELL, DATA, FEATURES, SEED, UTM  # noqa: E402,F401

# ---- settings: each is a design decision to justify in Chapter 3 -----------------------
OUT = os.path.join(ROOT, "outputs", "sprint4")
S2 = os.path.join(ROOT, "outputs", "sprint2")
S1 = os.path.join(ROOT, "outputs", "sprint1")
S3 = os.path.join(ROOT, "outputs", "sprint3")
N_BOOT = 2000             # bootstrap resamples: enough for stable 95% intervals
ALPHA = 0.05              # significance level; q-values use the Benjamini-Hochberg FDR
OUTER = 5                 # spatial folds, the same as sprint 2

# Feature groups for the ablation test (which KIND of engineered feature carries the signal)
GROUPS = {
    "terrain shape": ["slope_deg", "eastness", "northness", "curvature", "tpi_150", "tpi_510",
                      "roughness", "relief_1km"],
    "hydrology": ["log_area_km2", "twi", "dist_stream_m", "hand_m"],
    "land cover": ["lc_crop", "lc_tree", "lc_grass_shrub", "lc_built", "lc_bare"],
}


def best_rf_params():
    """The hyperparameters sprint 2's nested search chose (outputs/sprint2/best_params.json)."""
    with open(os.path.join(S2, "best_params.json")) as fh:
        return json.load(fh)


def load_samples():
    return pd.read_parquet(os.path.join(DATA, "samples.parquet"))


# ---- effect sizes and tests ---------------------------------------------------------------
def cliffs_delta(x, y):
    """Cliff's delta: P(x > y) - P(x < y) for a random pair. -1..1, 0 = no difference.
    Uses ranks, so it suits skewed terrain features (distance to stream, catchment area)."""
    x, y = np.asarray(x), np.asarray(y)
    u = stats.mannwhitneyu(x, y, alternative="two-sided").statistic
    return 2 * u / (len(x) * len(y)) - 1


def delta_label(d):
    """Romano et al. (2006) thresholds for |delta| [check the citation yourself]."""
    a = abs(d)
    return "negligible" if a < 0.147 else "small" if a < 0.33 else "medium" if a < 0.474 else "large"


def bh_qvalues(p):
    """Benjamini-Hochberg adjusted p-values (false discovery rate). Testing 17 features at
    once means about one false 'significant' result at 5% by chance alone without this."""
    p = np.asarray(p, float)
    n = len(p)
    order = np.argsort(p)
    q = p[order] * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.minimum(q, 1)
    return out


def vif(df):
    """Variance inflation factor: 1 / (1 - R2) when each feature is regressed on all the
    others. Above 5-10 the feature is mostly predictable from the rest (multicollinearity)."""
    X = (df - df.mean()) / df.std(ddof=0)
    out = {}
    for c in df.columns:
        others = X.drop(columns=c).values
        A = np.column_stack([np.ones(len(X)), others])
        beta, *_ = np.linalg.lstsq(A, X[c].values, rcond=None)
        resid = X[c].values - A @ beta
        r2 = 1 - resid.var() / X[c].var(ddof=0)
        out[c] = np.inf if r2 >= 1 else 1 / (1 - r2)
    return pd.Series(out)


def hodges_lehmann(d):
    """Hodges-Lehmann estimate for paired differences: the median of all pairwise averages
    (Walsh averages). It is the effect size that goes with the Wilcoxon signed-rank test."""
    d = np.asarray(d, float)
    i, j = np.triu_indices(len(d))
    return float(np.median((d[i] + d[j]) / 2))


def rank_biserial(d):
    """Matched-pairs rank-biserial correlation, the Wilcoxon effect size: -1..1."""
    d = np.asarray(d, float)
    d = d[d != 0]
    if len(d) == 0:
        return 0.0
    r = stats.rankdata(np.abs(d))
    return float((r[d > 0].sum() - r[d < 0].sum()) / r.sum())


def wilson_ci(k, n, z=1.96):
    """95% Wilson interval for a proportion (better than p +/- 1.96 SE near 0 or 1)."""
    if n == 0:
        return np.nan, np.nan
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


# ---- cluster bootstrap --------------------------------------------------------------------
def cluster_bootstrap(df, group, stat, n_boot=N_BOOT, seed=SEED):
    """Resample whole clusters (not single cells) with replacement and recompute `stat`.
    Cells in one cluster are near each other and not independent, so resampling cells would
    give intervals that are far too narrow. Returns (estimate, low, high, all replicates)."""
    rng = np.random.default_rng(seed)
    parts = {g: d for g, d in df.groupby(group)}
    keys = np.array(list(parts))
    est = stat(df)
    reps = []
    for _ in range(n_boot):
        pick = rng.choice(keys, size=len(keys), replace=True)
        sample = pd.concat([parts[k] for k in pick], ignore_index=True)
        try:
            reps.append(stat(sample))
        except ValueError:                        # e.g. a resample with only one class
            continue
    reps = np.array(reps)
    lo, hi = np.nanpercentile(reps, [2.5, 97.5], axis=0)
    return est, lo, hi, reps


def boot_p(reps):
    """Two-sided bootstrap p-value for 'the true difference is 0'."""
    reps = np.asarray(reps)
    return float(min(1.0, 2 * min((reps <= 0).mean(), (reps >= 0).mean())))


# ---- spatial autocorrelation --------------------------------------------------------------
def spatial_correlogram(x, y, v, bands, max_points=4000, seed=SEED):
    """Correlation between the values of every pair of points whose distance falls in each
    band (metres), a Moran's-I-style correlogram scaled to -1..1. Near 0 = points that far
    apart no longer share information. The distance where it reaches ~0 is how far apart
    training and test data must be for spatial cross-validation (Roberts et al. 2017)."""
    rng = np.random.default_rng(seed)
    if len(v) > max_points:
        k = rng.choice(len(v), max_points, replace=False)
        x, y, v = x[k], y[k], v[k]
    dist = np.hypot(x[:, None] - x[None, :], y[:, None] - y[None, :])
    i, j = np.triu_indices(len(v), k=1)
    d = dist[i, j]
    rows = []
    for lo, hi in bands:
        w = (d > lo) & (d <= hi)
        a, b = v[i[w]], v[j[w]]
        r = np.corrcoef(np.r_[a, b], np.r_[b, a])[0, 1] if w.sum() > 2 else np.nan
        rows.append(dict(band_km=f"{lo / 1000:g}-{hi / 1000:g}", pairs=int(w.sum()), correlation=float(r)))
    return pd.DataFrame(rows)


# ---- multi-criteria weighting -------------------------------------------------------------
RANDOM_INDEX = {1: 0.0, 2: 0.0, 3: 0.58, 4: 0.90, 5: 1.12, 6: 1.24, 7: 1.32, 8: 1.41,
                9: 1.45, 10: 1.49}             # Saaty's random consistency index


def ahp(pairwise):
    """Analytic Hierarchy Process (Saaty 1980). The weights are the principal eigenvector of
    the pairwise comparison matrix. The consistency ratio CR checks the judgements agree with
    each other (A > B and B > C should mean A > C). CR < 0.10 is the usual acceptance rule."""
    A = np.asarray(pairwise, float)
    vals, vecs = np.linalg.eig(A)
    k = np.argmax(vals.real)
    w = np.abs(vecs[:, k].real)
    w /= w.sum()
    n = len(A)
    lam = vals[k].real
    ci = (lam - n) / (n - 1) if n > 1 else 0.0
    cr = ci / RANDOM_INDEX[n] if RANDOM_INDEX[n] else 0.0
    return w, lam, cr


def entropy_weights(norm):
    """Shannon entropy weights: a criterion whose values barely differ between schemes cannot
    separate them, so it gets little weight. Purely data-driven, the counterpart to AHP's
    expert judgement (the 'test AHP against data' step from the literature review)."""
    P = norm + 1e-12
    P = P / P.sum(axis=0)
    e = -(P * np.log(P)).sum(axis=0) / np.log(len(P))
    d = 1 - e
    return d / d.sum()


def minmax(col, benefit=True):
    """Rescale a criterion to 0..1 so that 1 is always 'better'."""
    lo, hi = np.nanmin(col), np.nanmax(col)
    s = (col - lo) / (hi - lo) if hi > lo else np.zeros_like(col, dtype=float)
    return s if benefit else 1 - s


def describe_ci(est, lo, hi, digits=3):
    return f"{est:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]"


def save_csv(df, name, **kw):
    os.makedirs(OUT, exist_ok=True)
    df.to_csv(os.path.join(OUT, name), **kw)
    return os.path.join(OUT, name)
