"""
Sprint 4, step 3: the formal test of H1 (does the learned cost route canals closer to real
canals than the slope-only cost?).

Sprint 2 routed 94 real canals three ways (straight, slope cost, learned cost) and gave one
Wilcoxon p-value. A distinction-level answer needs more than "p < 0.05 or not":

  * paired tests, because the same canal is routed by both methods
      Wilcoxon signed-rank test   is there a consistent difference?
      Hodges-Lehmann estimate     how big is it, in metres or coverage points?
      rank-biserial correlation   effect size on a -1..1 scale
  * a cluster bootstrap interval for the mean difference (canals in one cluster share terrain
    and a training fold, so they are not independent)
  * an EQUIVALENCE test (two one-sided tests, TOST, done with the 90% interval): "not
    significantly different" is NOT the same as "the same". If the 90% interval sits inside
    +/- the margin, the two costs are practically equivalent; if it doesn't, the data simply
    can't tell.
  * feasibility rates with Wilson intervals, and a per-fold breakdown

The margins below are YOUR decisions: write in Chapter 3 why a 5 m offset or 5 coverage points
is the smallest difference a palika engineer would care about.

Output: outputs/sprint4/route_tests.csv, route_feasibility.csv, route_by_fold.csv,
        route_differences.png
"""
import os

import matplotlib
import numpy as np
import pandas as pd
from scipy import stats

from s4_common import (OUT, S2, boot_p, cluster_bootstrap, hodges_lehmann, rank_biserial,
                       save_csv, wilson_ci)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# smallest differences that would matter in practice (equivalence margins): justify them
MARGIN = {"offset_m": 5.0, "coverage_60m": 0.05}
BETTER = {"offset_m": "lower", "coverage_60m": "higher"}
PAIRS = [("learned", "slope"), ("learned", "straight"), ("slope", "straight")]


def paired(wide, metric, a, b):
    both = wide[[a, b, "cluster"]].dropna()
    d = both[a] - both[b]
    if BETTER[metric] == "lower":
        d_good = -d                               
    else:
        d_good = d
    w = stats.wilcoxon(both[a], both[b], zero_method="zsplit")
    frame = both.assign(d=d)
    est, lo, hi, reps = cluster_bootstrap(frame, "cluster", lambda f: f.d.mean())
    lo90, hi90 = np.percentile(reps, [5, 95])
    m = MARGIN[metric]
    if lo90 > -m and hi90 < m:
        verdict = "practically equivalent"
    elif (lo > 0 or hi < 0):
        verdict = f"{a} better" if np.sign(est) == (1 if BETTER[metric] == "higher" else -1) else f"{b} better"
    else:
        verdict = "inconclusive"
    return dict(metric=metric, comparison=f"{a} vs {b}", canals=len(both), clusters=both.cluster.nunique(),
                a_better=float((d_good > 0).mean()), ties=float((d == 0).mean()), b_better=float((d_good < 0).mean()),
                mean_diff=est, ci95_low=lo, ci95_high=hi, ci90_low=lo90, ci90_high=hi90,
                hodges_lehmann=hodges_lehmann(d), rank_biserial=rank_biserial(d_good),
                wilcoxon_p=w.pvalue, bootstrap_p=boot_p(reps), margin=m, verdict=verdict)


def main():
    os.makedirs(OUT, exist_ok=True)
    rt = pd.read_csv(os.path.join(S2, "route_test.csv"))
    print(f"{rt.canal_id.nunique()} canals, {rt.cluster.nunique()} clusters, methods: {sorted(rt.method.unique())}")

    feas = []
    for m, g in rt.groupby("method"):
        k, n = int(g.feasible.sum()), len(g)
        lo, hi = wilson_ci(k, n)
        feas.append(dict(method=m, feasible=k, canals=n, rate=k / n, ci95_low=lo, ci95_high=hi,
                         median_offset_m=g.offset_m.median(), median_coverage=g.coverage_60m.median()))
    feas = pd.DataFrame(feas)
    save_csv(feas.round(4), "route_feasibility.csv", index=False)
    print("\nfeasibility (Wilson 95% intervals)\n", feas.round(3).to_string(index=False))

    rows = []
    for metric in MARGIN:
        wide = rt.pivot_table(index=["canal_id", "cluster"], columns="method", values=metric).reset_index()
        for a, b in PAIRS:
            rows.append(paired(wide, metric, a, b))
    res = pd.DataFrame(rows)
    save_csv(res.round(4), "route_tests.csv", index=False)
    show = ["metric", "comparison", "canals", "a_better", "ties", "mean_diff", "ci95_low", "ci95_high",
            "hodges_lehmann", "rank_biserial", "wilcoxon_p", "verdict"]
    print("\npaired tests (difference = first minus second)\n", res[show].round(3).to_string(index=False))

    byfold = rt.pivot_table(index="fold", columns="method", values="offset_m", aggfunc="median").round(1)
    byfold["canals"] = rt[rt.method == "learned"].groupby("fold").size()
    save_csv(byfold, "route_by_fold.csv")
    print("\nmedian offset (m) per spatial fold\n", byfold.to_string())

    h1 = res[(res.comparison == "learned vs slope")]
    print("\nH1 (learned cost closer to real canals than slope cost):")
    for _, r in h1.iterrows():
        print(f"  {r.metric}: mean difference {r.mean_diff:+.3f} [{r.ci95_low:+.3f}, {r.ci95_high:+.3f}], "
              f"Wilcoxon p = {r.wilcoxon_p:.3f} -> {r.verdict} (margin +/-{r.margin})")

    # figure: paired differences per canal ----------------------------------------------------
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for a_, metric in zip(ax, MARGIN):
        wide = rt.pivot_table(index="canal_id", columns="method", values=metric).dropna()
        d = wide["learned"] - wide["slope"]
        a_.hist(d, bins=30, color="#3b6ea5")
        a_.axvline(0, color="k", lw=1)
        for s in (-1, 1):
            a_.axvline(s * MARGIN[metric], color="#c0392b", ls="--", lw=1)
        a_.set(xlabel=f"learned minus slope: {metric}", ylabel="canals",
               title=f"{metric}: {BETTER[metric]} is better (red = equivalence margin)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "route_differences.png"), dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"\nsaved tables and figure to {OUT}")


if __name__ == "__main__":
    main()
