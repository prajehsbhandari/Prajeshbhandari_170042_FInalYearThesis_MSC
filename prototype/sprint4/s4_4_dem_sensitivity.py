"""
Sprint 4, step 4: how much do the results depend on WHICH free DEM we use?

The literature review (Bista et al. 2021, West Rapti) found that siting results change with the
DEM, and recommends bounding every head estimate with a second DEM. This step does exactly that
for every feasible sprint 1 scheme, comparing Copernicus GLO-30 (used in sprints 1-3) with an
SRTM-based DEM (AWS Terrain Tiles, the open Mapzen/Tilezen elevation set; in Nepal its source
is SRTM [check the source list in their documentation]).

  1. Agreement of the two DEMs along every canal: Bland-Altman analysis (bias = mean difference,
     limits of agreement = bias +/- 1.96 SD), RMSE and NMAD (a robust SD), split by slope class.
     Expectation from the literature: the disagreement grows with slope.
  2. Head under each DEM, with the SAME rule for both: ground at the forebay minus the lowest
     ground within 180 m (where the powerhouse would go). Agreement by Lin's concordance
     correlation (CCC), Spearman rank correlation, and how many schemes change size class.
  3. Profile noise: the wobble of the ground under each canal around a straight line, compared
     with the 0.2 m a 1:150 canal drops per 30 m cell. This is the numeric version of the
     sprint 1 finding "outputs are corridors, not alignments".
The head error found here feeds the Monte Carlo in step 5.

Heights: Copernicus uses EGM2008, SRTM uses EGM96. The two geoids differ by well under a metre
here, so a constant bias of that size is datum, not terrain [check].


Usage:  python s4_4_dem_sensitivity.py   (downloads ~60 MB the first time, then ~2 minutes)
Output: outputs/sprint4/dem_agreement.csv, dem_agreement_by_slope.csv, dem_head_compare.csv,
        dem_summary.json, dem_bland_altman.png
"""
import json
import math
import os
import urllib.request

import geopandas as gpd
import matplotlib
import numpy as np
import pandas as pd
import rasterio
from rasterio.merge import merge
from rasterio.warp import Resampling, reproject
from scipy import ndimage, stats

from s4_common import CELL, OUT, S1, UTM, save_csv

import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "sprint2"))
from s2_common import DATA, make_grid, warp_dem  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

TILE_URL = "https://s3.amazonaws.com/elevation-tiles-prod/geotiff/{z}/{x}/{y}.tif"
ZOOM = 12                 # ~19 m pixels at this latitude, resampled to the same 30 m grid
TILES = os.path.join(DATA, "sprint4", "srtm_tiles")
PAD_M = 1000.0
POWERHOUSE_R = 6          # cells (180 m), the same powerhouse search radius as sprint 1
SLOPE = 1 / 150
MICRO_MAX_KW = 100.0
SLOPE_CLASSES = [0, 15, 30, 45, 90]
BLUNDER_NMAD = 5          # |difference - median| above 5 NMAD = gross error (e.g. an SRTM void
                          # filled badly). Robust statistics after Hoehle & Hoehle (2009) [check]


def tile_xy(lon, lat, z):
    n = 2 ** z
    x = int((lon + 180) / 360 * n)
    y = int((1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * n)
    return x, y


def srtm_tiles(w, s, e, n):
    x0, y0 = tile_xy(w, n, ZOOM)
    x1, y1 = tile_xy(e, s, ZOOM)
    os.makedirs(TILES, exist_ok=True)
    paths = []
    for x in range(x0, x1 + 1):
        for y in range(y0, y1 + 1):
            p = os.path.join(TILES, f"{ZOOM}_{x}_{y}.tif")
            if not os.path.exists(p):
                urllib.request.urlretrieve(TILE_URL.format(z=ZOOM, x=x, y=y), p + ".part")
                os.replace(p + ".part", p)
            paths.append(p)
    print(f"  {len(paths)} SRTM-based tiles in {TILES}")
    return paths


def warp_srtm(transform, shape, bounds_ll):
    srcs = [rasterio.open(p) for p in srtm_tiles(*bounds_ll)]
    data, tr = merge(srcs)
    crs = srcs[0].crs
    for s in srcs:
        s.close()
    out = np.full(shape, np.nan, np.float32)
    reproject(data[0].astype(np.float32), out, src_transform=tr, src_crs=crs, dst_transform=transform,
              dst_crs=UTM, dst_nodata=np.nan, resampling=Resampling.bilinear)
    return out.astype(np.float64)


def ccc(a, b):
    """Lin's concordance correlation: like Pearson r, but also penalises a bias or a different
    scale, so 1 means the points lie ON the 1:1 line, not just on some line."""
    a, b = np.asarray(a), np.asarray(b)
    cov = np.mean((a - a.mean()) * (b - b.mean()))
    return 2 * cov / (a.var() + b.var() + (a.mean() - b.mean()) ** 2)


def blunders(d):
    """True where a difference is a gross error rather than ordinary DEM noise."""
    nmad = 1.4826 * np.median(np.abs(d - np.median(d)))
    return np.abs(d - np.median(d)) > BLUNDER_NMAD * nmad


def agreement(d):
    sd = d.std(ddof=1)
    return dict(n=len(d), bias_m=d.mean(), sd_m=sd, loa_low=d.mean() - 1.96 * sd, loa_high=d.mean() + 1.96 * sd,
                rmse_m=np.sqrt(np.mean(d ** 2)), nmad_m=1.4826 * np.median(np.abs(d - np.median(d))))


def main():
    os.makedirs(OUT, exist_ok=True)
    sch = gpd.read_file(os.path.join(S1, "gorkha_schemes.gpkg"), layer="schemes")
    sch["scheme_id"] = np.arange(len(sch))
    ok = sch[sch.feasible & (sch.geom_type == "LineString")].copy()
    print(f"{len(ok)} feasible schemes with a canal line")

    xmin, ymin, xmax, ymax = ok.total_bounds
    transform, shape = make_grid(xmin - PAD_M, ymin - PAD_M, xmax + PAD_M, ymax + PAD_M)
    bounds_ll = gpd.GeoSeries(gpd.points_from_xy([xmin - PAD_M, xmax + PAD_M], [ymin - PAD_M, ymax + PAD_M]),
                              crs=UTM).to_crs(4326).total_bounds
    print(f"grid {shape} at {CELL:.0f} m")
    cop = warp_dem(transform, shape).astype(np.float64)
    srtm = warp_srtm(transform, shape, tuple(bounds_ll + np.array([-0.01, -0.01, 0.01, 0.01])))
    gy, gx = np.gradient(cop, CELL)
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))
    disk = np.hypot(*np.mgrid[-POWERHOUSE_R:POWERHOUSE_R + 1, -POWERHOUSE_R:POWERHOUSE_R + 1]) <= POWERHOUSE_R
    low = {k: ndimage.minimum_filter(v, footprint=disk) for k, v in (("cop", cop), ("srtm", srtm))}

    inv = ~transform
    pts, heads = [], []
    for _, s in ok.iterrows():
        xy = np.array(s.geometry.coords)
        c, r = inv * (xy[:, 0], xy[:, 1])
        r, c = np.floor(r).astype(int), np.floor(c).astype(int)
        keep = (r >= 0) & (r < shape[0]) & (c >= 0) & (c < shape[1])
        r, c = r[keep], c[keep]
        if len(r) < 3:
            continue
        chain = np.r_[0, np.cumsum(np.hypot(np.diff(xy[keep, 0]), np.diff(xy[keep, 1])))]
        row = dict(scheme_id=s.scheme_id, palika=s.palika, q_ls=s.q_ls, head_s1=s.head_m, kw_s1=s.kw,
                   canal_m=s.canal_m, mean_slope_deg=s.mean_slope_deg)
        for k, dem in (("cop", cop), ("srtm", srtm)):
            prof = dem[r, c]
            fit = np.polyfit(chain, prof, 1)
            row[f"profile_noise_{k}_m"] = float(np.std(prof - np.polyval(fit, chain), ddof=1))
            fr, fc = r[-1], c[-1]
            row[f"head_{k}_m"] = float(dem[fr, fc] - low[k][fr, fc])
        heads.append(row)
        pts.append(pd.DataFrame({"scheme_id": s.scheme_id, "cop": cop[r, c], "srtm": srtm[r, c],
                                 "slope_deg": slope[r, c]}))
    cells = pd.concat(pts, ignore_index=True).dropna()
    cells["diff"] = cells.cop - cells.srtm
    cells["blunder"] = blunders(cells["diff"].values)
    hd = pd.DataFrame(heads).dropna(subset=["head_cop_m", "head_srtm_m"])

    # 1. agreement along canals ------------------------------------------------------------
    agg = pd.DataFrame([agreement(cells["diff"]) | dict(where="all canal cells"),
                        agreement(cells["diff"][~cells.blunder]) | dict(where="without gross errors")])
    print(f"   gross errors: {cells.blunder.sum()} of {len(cells)} canal cells "
          f"({cells.blunder.mean():.1%}), in {cells[cells.blunder].scheme_id.nunique()} schemes")
    clean = cells[~cells.blunder]
    cells["slope_class"] = pd.cut(cells.slope_deg, SLOPE_CLASSES, right=False,
                                  labels=[f"{a}-{b} deg" for a, b in zip(SLOPE_CLASSES, SLOPE_CLASSES[1:])])
    clean = cells[~cells.blunder]
    by = pd.DataFrame([dict(slope_class=k, **agreement(g["diff"])) for k, g in clean.groupby("slope_class", observed=True)])
    rho_slope = stats.spearmanr(clean.slope_deg, (clean["diff"] - clean["diff"].median()).abs())
    save_csv(agg.round(3), "dem_agreement.csv", index=False)
    save_csv(by.round(3), "dem_agreement_by_slope.csv", index=False)
    print("\n1. Copernicus minus SRTM along canals (metres)\n", agg.round(2).to_string(index=False))
    print("   by slope class, without gross errors\n", by.round(2).to_string(index=False))
    print(f"   spread of the difference vs slope: Spearman rho = {rho_slope.statistic:.2f}, p = {rho_slope.pvalue:.1e}")

    # 2. head under each DEM ---------------------------------------------------------------
    hd["head_diff_m"] = hd.head_cop_m - hd.head_srtm_m
    for k in ("cop", "srtm"):
        hd[f"kw_{k}"] = 9.81 * hd.q_ls / 1000 * hd[f"head_{k}_m"].clip(lower=0) * 0.5
    hd["class_changes"] = (hd.kw_cop > MICRO_MAX_KW) != (hd.kw_srtm > MICRO_MAX_KW)
    hd["head_blunder"] = blunders(hd.head_diff_m.values)
    ha = agreement(hd.head_diff_m[~hd.head_blunder])
    summary = dict(
        schemes=len(hd), head_gross_errors=int(hd.head_blunder.sum()),
        head_bias_m=ha["bias_m"], head_sd_diff_m=ha["sd_m"], head_nmad_diff_m=ha["nmad_m"],
        head_loa_m=[ha["loa_low"], ha["loa_high"]],
        # if both DEMs err equally and independently, var(diff) = 2 var(error)
        head_error_sd_per_dem_m=ha["sd_m"] / np.sqrt(2),
        head_relative_median=float(np.median(hd.head_diff_m.abs() / hd.head_cop_m.clip(lower=1))),
        head_ccc=ccc(hd.head_cop_m[~hd.head_blunder], hd.head_srtm_m[~hd.head_blunder]),
        head_spearman=stats.spearmanr(hd.head_cop_m, hd.head_srtm_m).statistic,
        kw_rank_kendall_tau=stats.kendalltau(hd.kw_cop, hd.kw_srtm).statistic,
        size_class_changes=int(hd.class_changes.sum()),
        wilcoxon_head_p=stats.wilcoxon(hd.head_cop_m, hd.head_srtm_m).pvalue,
        profile_noise_median_cop_m=hd.profile_noise_cop_m.median(),
        profile_noise_median_srtm_m=hd.profile_noise_srtm_m.median(),
        design_drop_per_cell_m=SLOPE * CELL,
        canal_cells=len(cells), canal_gross_error_share=float(cells.blunder.mean()),
        canal_bias_m=agg.bias_m.iloc[1], canal_loa_m=[agg.loa_low.iloc[1], agg.loa_high.iloc[1]],
        slope_vs_abs_diff_spearman=rho_slope.statistic)
    with open(os.path.join(OUT, "dem_summary.json"), "w") as fh:
        json.dump({k: (round(v, 4) if isinstance(v, float) else v) for k, v in summary.items()}, fh, indent=2, default=float)
    save_csv(hd.round(3), "dem_head_compare.csv", index=False)
    print(f"\n2. head, Copernicus vs SRTM, {len(hd)} schemes ({summary['head_gross_errors']} gross errors left out of the limits): bias {ha['bias_m']:+.1f} m, "
          f"limits of agreement {ha['loa_low']:.1f} to {ha['loa_high']:.1f} m")
    print(f"   Lin's CCC {summary['head_ccc']:.2f}, Spearman {summary['head_spearman']:.2f}, "
          f"kW ranking Kendall tau {summary['kw_rank_kendall_tau']:.2f}; "
          f"{summary['size_class_changes']} schemes cross the 100 kW line")
    print(f"   head error per DEM (SD) about {summary['head_error_sd_per_dem_m']:.1f} m -> used in step 5")
    print(f"\n3. profile noise under the canals: median {summary['profile_noise_median_cop_m']:.1f} m (Copernicus), "
          f"{summary['profile_noise_median_srtm_m']:.1f} m (SRTM), against a design drop of "
          f"{summary['design_drop_per_cell_m']:.1f} m per cell")

    # figure ---------------------------------------------------------------------------------
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
    mean = (clean.cop + clean.srtm) / 2
    ax[0].hexbin(mean, clean["diff"], gridsize=60, bins="log", cmap="Blues", mincnt=1)
    for v, ls in ((agg.bias_m.iloc[1], "-"), (agg.loa_low.iloc[1], "--"), (agg.loa_high.iloc[1], "--")):
        ax[0].axhline(v, color="#c0392b", ls=ls, lw=1)
    ax[0].set(xlabel="mean elevation of the two DEMs (m)", ylabel="Copernicus minus SRTM (m)",
              title="Bland-Altman, canal cells without gross errors")
    groups = [g["diff"].values for _, g in clean.groupby("slope_class", observed=True)]
    ax[1].boxplot(groups, tick_labels=[str(k) for k in by.slope_class], showfliers=False)
    ax[1].axhline(0, color="k", lw=0.8)
    ax[1].set(xlabel="hillslope (Copernicus)", ylabel="Copernicus minus SRTM (m)", title="Disagreement by slope")
    lim = [0, hd.head_cop_m.max() * 1.3]
    ax[2].scatter(hd.head_cop_m, hd.head_srtm_m, s=10, alpha=0.6, c=np.where(hd.head_blunder, "#c0392b", "#3b6ea5"))
    ax[2].plot(lim, lim, "k:", lw=1)
    ax[2].set(xlim=lim, ylim=lim, xlabel="head from Copernicus (m)", ylabel="head from SRTM (m)",
              title=f"Head per scheme (CCC {summary['head_ccc']:.2f})")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "dem_bland_altman.png"), dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"\nsaved tables and figure to {OUT}")


if __name__ == "__main__":
    main()
