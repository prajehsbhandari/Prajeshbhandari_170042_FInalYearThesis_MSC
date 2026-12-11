"""
Sprint 4 checks: each statistic is tested on a case whose answer is known, the same idea as
test_synthetic.py for the router. Put one line about this in Chapter 5 ("every statistic was
verified against a known answer before use").

Usage:  python test_s4_stats.py           (prints ALL STATISTICS CHECKS PASSED)
"""
import numpy as np
import pandas as pd

from s4_common import (ahp, bh_qvalues, cliffs_delta, cluster_bootstrap, entropy_weights,
                       hodges_lehmann, rank_biserial, spatial_correlogram, vif, wilson_ci)


def close(a, b, tol=1e-3):
    assert abs(a - b) <= tol, f"{a} != {b}"


def main():
    # Cliff's delta: every x above every y -> +1; identical samples -> 0
    close(cliffs_delta([5, 6, 7], [1, 2, 3]), 1.0)
    close(cliffs_delta([1, 2, 3], [1, 2, 3]), 0.0)

    # Benjamini-Hochberg against the textbook example (statsmodels gives the same)
    q = bh_qvalues([0.01, 0.04, 0.03, 0.005])
    assert np.allclose(q, [0.02, 0.04, 0.04, 0.02]), q

    # VIF: independent columns ~1; a near-copy of a column -> very large
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=2000), rng.normal(size=2000)
    v = vif(pd.DataFrame({"a": a, "b": b, "c": a + 0.01 * rng.normal(size=2000)}))
    assert v["b"] < 1.1 and v["a"] > 100, v

    # Hodges-Lehmann of a constant shift is that shift; rank-biserial of all-positive is +1
    close(hodges_lehmann([2, 2, 2, 2]), 2.0)
    close(rank_biserial([1, 2, 3, 4]), 1.0)

    # Wilson interval: 0 of 10 still gives an upper bound above 0
    lo, hi = wilson_ci(0, 10)
    assert lo < 1e-12 and 0.25 < hi < 0.30, (lo, hi)

    # AHP: a perfectly consistent matrix (w = 0.5, 0.3, 0.2) gives CR = 0 and those weights
    w = np.array([0.5, 0.3, 0.2])
    weights, lam, cr = ahp(w[:, None] / w[None, :])
    assert np.allclose(weights, w) and abs(cr) < 1e-9 and abs(lam - 3) < 1e-9
    # ...and an inconsistent one (A>B, B>C, but C>A) is flagged
    _, _, cr_bad = ahp([[1, 5, 1 / 5], [1 / 5, 1, 5], [5, 1 / 5, 1]])
    assert cr_bad > 0.1, cr_bad

    # Entropy: a criterion that is constant across schemes gets (almost) no weight
    norm = np.column_stack([np.linspace(0, 1, 50), np.full(50, 0.5)])
    we = entropy_weights(norm)
    assert we[1] < 0.01, we

    # Cluster bootstrap: the interval of a mean contains the true mean
    df = pd.DataFrame({"g": np.repeat(np.arange(40), 10), "v": rng.normal(3, 1, 400)})
    est, lo, hi, _ = cluster_bootstrap(df, "g", lambda d: d.v.mean(), n_boot=500)
    assert lo < 3 < hi, (lo, hi)

    # Correlogram: a smooth field is correlated nearby and not far away
    x, y = rng.uniform(0, 20000, 1500), rng.uniform(0, 20000, 1500)
    field = np.sin(x / 1500) + np.cos(y / 1500) + 0.1 * rng.normal(size=1500)
    cg = spatial_correlogram(x, y, field, [(0, 300), (8000, 12000)])
    assert cg.correlation.iloc[0] > 0.8 and abs(cg.correlation.iloc[1]) < cg.correlation.iloc[0] / 2, cg

    print("ALL STATISTICS CHECKS PASSED")


if __name__ == "__main__":
    main()
