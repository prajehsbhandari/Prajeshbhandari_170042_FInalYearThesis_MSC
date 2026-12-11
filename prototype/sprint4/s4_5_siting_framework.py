"""
Sprint 4, step 5: the siting framework from your literature review, run on real candidates,
with an honest measure of how stable its ranking is.

Your literature thesis (Chapter 5) ends with a staged framework and says, in the research gaps,
that nobody has (a) tested AHP weights against data-driven weights for Nepal or (b) put a
hazard layer into a canal-corridor suitability score. This step does both, on the 330 sprint 1
candidates with the sprint 3 water layers:

  Stage screen (logged, like the sprint 2 cleaning log)
     gravity-feasible -> micro scale (<= 100 kW) -> minimum flow -> head clearly above DEM error
     -> canal mostly off flood-prone ground -> canal not on extreme slopes
     (the grid-distance economic screen is logged as NOT APPLIED: no grid-line data yet)
  Multi-criteria score of the survivors
     criteria rescaled 0..1 (1 = better), weighted sum
     weights three ways: AHP from YOUR pairwise judgements (with the consistency ratio), Shannon
     entropy (purely from the data), and equal weights; rankings compared with Kendall's tau
  Monte Carlo uncertainty (N_SIM runs)
     each run draws: weights around the AHP weights (Dirichlet), the design flow (log-normal,
     because the flow is still a placeholder), and the head (normal, with the DEM error measured
     in step 4); then re-scores and re-ranks every scheme
     -> probability each scheme makes the shortlist, 90% rank interval, kW P5/P50/P95

The AHP matrix below is an EXAMPLE judgement so the code runs. It is the one place in the
pipeline that must be yours: fill it from your literature review (or a palika engineer), and
cite why, e.g. why hazard counts more than canal length.

Usage:  python s4_5_siting_framework.py  (about 30 seconds; run step 4 first for the DEM error)
Output: outputs/sprint4/siting_stages.csv, siting_weights.csv, siting_ranking.csv,
        siting_by_palika.csv, siting_shortlist.gpkg, siting_framework.png
"""
import json
import os
import sys

import geopandas as gpd
import matplotlib
import numpy as np
import pandas as pd
from scipy import stats

from s4_common import OUT, S1, S3, SEED, ahp, entropy_weights, minmax, save_csv

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "sprint2"))
from s2_common import save_layer  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# ---- settings: each is a design decision to justify in Chapter 3 -----------------------
MICRO_MAX_KW = 100.0      # AEPC micro-hydro upper limit (your thesis, section 1.1)
MIN_Q_LS = 10.0           # l/s: below this a scheme cannot run even a small Pelton set [check]
MIN_HEAD_M = 10.0         # m: the lower head limit used in sprint 1
HEAD_Z = 1.96             # head must be this many DEM-error SDs above zero (95%)
MAX_FLOOD_SHARE = 0.20    # at most 20% of the canal on flood-prone ground (sprint 3 layer)
MAX_CANAL_SLOPE = 35.0    # degrees mean hillslope under the canal: steeper = landslide-prone
SHORTLIST = 20            # schemes reported to the district
N_SIM = 2000
DIRICHLET_CONC = 40.0     # higher = weights stay closer to the AHP weights
Q_LOG_SD = 0.35           # log-normal SD of design flow (~35%): placeholder flow, ASSUMPTION
HEAD_SD_DEFAULT = 6.6     # m, used if step 4 has not been run

# criteria: column, benefit (True) or cost (False), what it stands for
CRITERIA = {
    "kw":                 (True,  "power (kW)"),
    "irrigable_ha":       (True,  "irrigable cropland (ha)"),
    "canal_m":            (False, "canal length (build cost)"),
    "mean_slope_deg":     (False, "hillslope under canal (landslide proxy)"),
    "canal_flood_share":  (False, "canal on flood-prone ground"),
    "dem_disagreement":   (False, "head disagreement between DEMs"),
}
# AHP pairwise judgements, Saaty 1-9 scale: PAIRWISE[i][j] = how much more important criterion
# i is than criterion j (1 = equal, 3 = moderately, 5 = strongly, 7 = very strongly).
# Row/column order = CRITERIA order. EXAMPLE ONLY: replace with your own, justified judgements.
PAIRWISE = [
    # kw   irr   canal slope flood dem
    [1,    2,    3,    1,    2,    3],    # kw
    [1/2,  1,    2,    1/2,  1,    2],    # irrigable_ha
    [1/3,  1/2,  1,    1/3,  1/2,  1],    # canal_m
    [1,    2,    3,    1,    2,    3],    # mean_slope_deg (hazard)
    [1/2,  1,    2,    1/2,  1,    2],    # canal_flood_share
    [1/3,  1/2,  1,    1/3,  1/2,  1],    # dem_disagreement
]


def load():
    s3 = pd.read_csv(os.path.join(S3, "schemes_water.csv"))
    s1 = pd.read_csv(os.path.join(S1, "gorkha_schemes.csv"))
    s3["mean_slope_deg"] = s1["mean_slope_deg"].values        # same row order (checked below)
    assert (s1.palika.values == s3.palika.values).all()
    head_sd = HEAD_SD_DEFAULT
    dem_csv = os.path.join(OUT, "dem_head_compare.csv")
    if os.path.exists(dem_csv):
        d = pd.read_csv(dem_csv)[["scheme_id", "head_diff_m"]]
        s3 = s3.merge(d, on="scheme_id", how="left")
        with open(os.path.join(OUT, "dem_summary.json")) as fh:
            head_sd = json.load(fh)["head_error_sd_per_dem_m"]
    else:
        print("  step 4 not run: using the default DEM head error and no per-scheme disagreement")
        s3["head_diff_m"] = np.nan
    s3["dem_disagreement"] = (s3.head_diff_m.abs() / s3.head_m.clip(lower=1)).fillna(0)
    return s3, head_sd


def stage_screen(s, head_sd):
    min_head = max(MIN_HEAD_M, HEAD_Z * head_sd)
    rules = [
        ("gravity-feasible canal found", s.feasible.fillna(False).astype(bool)),
        (f"micro scale (<= {MICRO_MAX_KW:.0f} kW)", s.kw <= MICRO_MAX_KW),
        (f"design flow >= {MIN_Q_LS:.0f} l/s", s.q_ls >= MIN_Q_LS),
        (f"head >= {min_head:.1f} m (above DEM error x {HEAD_Z})", s.head_m >= min_head),
        (f"<= {MAX_FLOOD_SHARE:.0%} of canal on flood-prone ground", s.canal_flood_share <= MAX_FLOOD_SHARE),
        (f"mean canal hillslope <= {MAX_CANAL_SLOPE:.0f} deg", s.mean_slope_deg <= MAX_CANAL_SLOPE),
    ]
    keep = pd.Series(True, index=s.index)
    log = [dict(stage="candidate intakes", schemes_left=len(s), removed=0)]
    for name, rule in rules:
        new = keep & rule.fillna(False)
        log.append(dict(stage=name, schemes_left=int(new.sum()), removed=int(keep.sum() - new.sum())))
        keep = new
    log.append(dict(stage="grid-distance economic screen: NOT APPLIED (no grid-line data)",
                    schemes_left=int(keep.sum()), removed=0))
    return keep, pd.DataFrame(log)


def scores(df, w):
    norm = np.column_stack([minmax(df[c].values.astype(float), b) for c, (b, _) in CRITERIA.items()])
    return norm @ w, norm


def main():
    os.makedirs(OUT, exist_ok=True)
    s, head_sd = load()
    keep, log = stage_screen(s, head_sd)
    save_csv(log, "siting_stages.csv", index=False)
    print("stage screen\n", log.to_string(index=False))
    c = s[keep].reset_index(drop=True)

    # weights ------------------------------------------------------------------------------
    w_ahp, lam, cr = ahp(PAIRWISE)
    print(f"\nAHP: lambda_max {lam:.3f}, consistency ratio {cr:.3f} "
          f"({'acceptable' if cr < 0.10 else 'TOO HIGH: revise the judgements'})")
    _, norm = scores(c, w_ahp)
    w_ent = entropy_weights(norm)
    w_eq = np.full(len(CRITERIA), 1 / len(CRITERIA))
    weights = pd.DataFrame({"criterion": [v[1] for v in CRITERIA.values()], "column": list(CRITERIA),
                            "benefit": [v[0] for v in CRITERIA.values()],
                            "ahp": w_ahp, "entropy": w_ent, "equal": w_eq})
    save_csv(weights.round(4), "siting_weights.csv", index=False)
    print(weights.round(3).to_string(index=False))

    ranks = {}
    for k, w in (("ahp", w_ahp), ("entropy", w_ent), ("equal", w_eq)):
        sc, _ = scores(c, w)
        c[f"score_{k}"] = sc
        ranks[k] = stats.rankdata(-sc, method="min")
        c[f"rank_{k}"] = ranks[k]
    print("\nagreement between weightings (Kendall tau, top-%d overlap)" % SHORTLIST)
    for a, b in (("ahp", "entropy"), ("ahp", "equal"), ("entropy", "equal")):
        tau = stats.kendalltau(ranks[a], ranks[b])
        top = len(set(np.where(ranks[a] <= SHORTLIST)[0]) & set(np.where(ranks[b] <= SHORTLIST)[0]))
        print(f"   {a} vs {b}: tau {tau.statistic:.2f} (p {tau.pvalue:.1e}), {top}/{SHORTLIST} shared")

    # Monte Carlo --------------------------------------------------------------------------
    rng = np.random.default_rng(SEED)
    n = len(c)
    rank_sims = np.zeros((N_SIM, n), int)
    kw_sims = np.zeros((N_SIM, n))
    for i in range(N_SIM):
        w = rng.dirichlet(DIRICHLET_CONC * w_ahp)
        q = c.q_ls.values * rng.lognormal(-Q_LOG_SD ** 2 / 2, Q_LOG_SD, n)   # mean-preserving
        h = np.maximum(c.head_m.values + rng.normal(0, head_sd, n), 1.0)
        kw = 9.81 * q / 1000 * h * 0.5
        draw = c.assign(kw=kw)
        sc, _ = scores(draw, w)
        rank_sims[i] = stats.rankdata(-sc, method="min")
        kw_sims[i] = kw
    c["p_shortlist"] = (rank_sims <= SHORTLIST).mean(0)
    c["rank_p05"], c["rank_median"], c["rank_p95"] = np.percentile(rank_sims, [5, 50, 95], axis=0)
    c["kw_p05"], c["kw_p50"], c["kw_p95"] = np.percentile(kw_sims, [5, 50, 95], axis=0)
    c = c.sort_values("rank_ahp")
    cols = ["scheme_id", "palika", "kw", "kw_p05", "kw_p95", "head_m", "canal_m", "irrigable_ha",
            "mean_slope_deg", "rank_ahp", "rank_entropy", "rank_median", "rank_p05", "rank_p95", "p_shortlist"]
    save_csv(c.round(3), "siting_ranking.csv", index=False)
    print(f"\ntop {SHORTLIST} by AHP, with Monte Carlo uncertainty ({N_SIM} runs)")
    print(c[cols].head(SHORTLIST).round(2).to_string(index=False))
    robust = c[c.p_shortlist >= 0.5]
    print(f"\n{len(robust)} schemes make the top {SHORTLIST} in at least half the runs; "
          f"{(c.p_shortlist >= 0.9).sum()} in 90% of runs")

    # per palika: total kW of screened schemes, with uncertainty -----------------------------
    pre = c.sort_index()              # kw_sims columns follow the unsorted order
    rows = []
    for p in sorted(pre.palika.unique()):
        m = (pre.palika == p).values
        tot = kw_sims[:, m].sum(1)
        rows.append(dict(palika=p, screened_schemes=int(m.sum()), in_shortlist=int(((pre.rank_ahp <= SHORTLIST) & m).sum()),
                         kw_total=pre.kw[m].sum(), kw_total_p05=np.percentile(tot, 5),
                         kw_total_p95=np.percentile(tot, 95), irrigable_ha=pre.irrigable_ha[m].sum()))
    pal = pd.DataFrame(rows)
    save_csv(pal.round(1), "siting_by_palika.csv", index=False)
    print("\nper palika\n", pal.round(1).to_string(index=False))

    # GIS layer for QGIS ---------------------------------------------------------------------
    g = gpd.read_file(os.path.join(S1, "gorkha_schemes.gpkg"), layer="schemes")
    g["scheme_id"] = np.arange(len(g))
    g = g[["scheme_id", "geometry"]].merge(c[cols + ["score_ahp"]], on="scheme_id")
    save_layer(g, os.path.join(OUT, "siting_shortlist.gpkg"))

    # figure -------------------------------------------------------------------------------
    fig, ax = plt.subplots(1, 3, figsize=(17, 5.2))
    x = np.arange(len(CRITERIA))
    for k, (col, off) in enumerate((("ahp", -0.27), ("entropy", 0), ("equal", 0.27))):
        ax[0].bar(x + off, weights[col], 0.27, label=col)
    ax[0].set_xticks(x, [v[1] for v in CRITERIA.values()], rotation=35, ha="right")
    ax[0].set(ylabel="weight", title=f"Criterion weights (AHP CR = {cr:.3f})")
    ax[0].legend()
    top = c.head(25).iloc[::-1]
    yy = np.arange(len(top))
    ax[1].hlines(yy, top.rank_p05, top.rank_p95, color="#9db4d0", lw=4)
    ax[1].plot(top.rank_median, yy, "o", color="#3b6ea5", label="median rank")
    ax[1].plot(top.rank_ahp, yy, "k|", ms=10, label="AHP rank")
    ax[1].axvline(SHORTLIST + 0.5, color="#c0392b", ls="--", lw=1)
    ax[1].set_yticks(yy, [f"{r.palika} #{r.scheme_id}" for r in top.itertuples()], fontsize=7)
    ax[1].set(xlabel="rank (90% interval over Monte Carlo runs)", title="How stable is the ranking?")
    ax[1].legend(fontsize=8, loc="lower right")
    ax[2].barh(pal.palika, pal.kw_total, xerr=[pal.kw_total - pal.kw_total_p05, pal.kw_total_p95 - pal.kw_total],
               color="#3b6ea5", ecolor="#555")
    ax[2].set(xlabel="total kW of screened schemes (bars: 5-95% Monte Carlo)", title="Indicative power per palika")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "siting_framework.png"), dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"\nsaved tables, siting_shortlist.gpkg (open in QGIS) and figure to {OUT}")


if __name__ == "__main__":
    main()
