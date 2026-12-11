"""
Real-data demo on a Gorkha valley (written by Claude as a research-assistant prototype).

Steps: crop + reproject Copernicus GLO-30 -> fill pits -> D8 streams -> pick micro-hydro-sized
intakes -> gravity-constrained routing -> best forebay -> head and power.

ASSUMPTION TO REPLACE: dry-season specific discharge q_spec (l/s per km2) is a placeholder.
In the thesis, the design flow must come from the MIP method / DHM data / your ML model.
"""
import os, sys, math, time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from rasterio.transform import xy
from rasterio.warp import transform as warp_transform
import mhp_proto as mp

DEM_PATH = "data/cop30_N28_E084.tif"
BOUNDS = (84.60, 28.05, 84.75, 28.20)        # west, south, east, north (lon/lat), Gorkha
CELL = 30.0
SLOPE = 1 / 150                               # canal gradient (manual examples 1:30 .. 1:200)
Q_SPEC = 5.0                                  # l/s/km2 dry-season placeholder (!)
AREA_RANGE = (5.0, 60.0)                      # km2: catchments sized for micro hydro
N_INTAKES = 25

t0 = time.time()
dem, transform = mp.load_and_project(DEM_PATH, BOUNDS, res=CELL)
dem = np.where(np.isfinite(dem) & (dem > 0), dem, np.nan)
dem = np.nan_to_num(dem, nan=float(np.nanmax(dem)))
filled = mp.fill_depressions(dem)
area = mp.d8_flow(filled, CELL)
streams = area >= 1.0                          # >= 1 km2 upstream = a stream
river_level, river_dist = mp.nearest_river_level(dem, streams, radius_cells=6, cell=CELL)   # powerhouse within ~180 m
cost, slope_deg, half_relief = mp.slope_cost(dem, CELL)
print(f"grid {dem.shape}, elev {dem.min():.0f}-{dem.max():.0f} m, prep {time.time()-t0:.0f}s")

# candidate intakes: stream cells of micro-hydro catchment size, spaced out
cand = np.argwhere((area >= AREA_RANGE[0]) & (area <= AREA_RANGE[1]))
rng = np.random.default_rng(0)
cand = cand[rng.permutation(len(cand))]
picked = []
for r, c in cand:
    if 10 < r < dem.shape[0] - 10 and 10 < c < dem.shape[1] - 10 and \
       all(math.hypot(r - pr, c - pc) > 20 for pr, pc in picked):
        picked.append((r, c))
    if len(picked) == N_INTAKES:
        break

results = []
for (r, c) in picked:
    q = 0.85 * Q_SPEC * area[r, c] / 1000.0          # m3/s, AEPC: Qd <= 85% of dry flow
    parent, info = mp.gravity_route(dem, cost, (r, c), cell=CELL, slope=SLOPE,
                                    max_len=3000, half_relief=half_relief)
    s, path = mp.best_forebay(info, parent, river_level, river_dist, CELL, q)
    if not path:
        results.append(dict(intake=(r, c), area=area[r, c], ok=False)); continue
    g, d, W = info[s]
    H = W - river_level[s[0], s[1]]
    pen = math.hypot(H, max(river_dist[s[0], s[1]], CELL))
    results.append(dict(intake=(r, c), area=area[r, c], ok=True, path=path, canal_m=d,
                        head=H, pen=pen, q=q, kw=mp.power_kw(q, H), states=len(info)))

ok = [x for x in results if x["ok"]]
print(f"\n{len(ok)}/{len(results)} intakes produced a feasible gravity canal "
      f"(total {time.time()-t0:.0f}s)\n")
print(f"{'#':>2} {'lat':>8} {'lon':>8} {'catch km2':>9} {'Q l/s':>6} {'canal m':>7} {'head m':>6} {'penst m':>7} {'kW':>6}")
for i, x in enumerate(sorted(ok, key=lambda x: -x["kw"])):
    lon, lat = xy(transform, *x["intake"])
    (lon,), (lat,) = warp_transform("EPSG:32645", "EPSG:4326", [lon], [lat])
    print(f"{i+1:>2} {lat:8.4f} {lon:8.4f} {x['area']:9.1f} {x['q']*1000:6.0f} "
          f"{x['canal_m']:7.0f} {x['head']:6.1f} {x['pen']:7.0f} {x['kw']:6.1f}")

# --- figures ---------------------------------------------------------------------------
os.makedirs("outputs", exist_ok=True)
best = max(ok, key=lambda x: x["kw"])
fig, ax = plt.subplots(figsize=(10, 9))
ax.imshow(dem, cmap="terrain")
ax.contour(dem, levels=np.arange(0, 6000, 100), colors="k", linewidths=0.2, alpha=0.5)
sr, sc = np.where(streams)
ax.scatter(sc, sr, s=0.2, c="tab:blue", alpha=0.4)
for x in ok:
    pr = [p[0] for p in x["path"]]; pc = [p[1] for p in x["path"]]
    ax.plot(pc, pr, "r-", lw=1.5 if x is not best else 2.5)
    ax.plot(pc[0], pr[0], "ko", ms=3)
ax.set_title("Gorkha (Copernicus GLO-30): gravity-fed headraces at 1:150 (red), streams (blue)")
plt.savefig("outputs/gorkha_routes.png", dpi=130, bbox_inches="tight")

# zoom on the best scheme + its longitudinal profile
p = best["path"]; pr = np.array([s[0] for s in p]); pc = np.array([s[1] for s in p])
r0, r1 = max(pr.min() - 25, 0), pr.max() + 25; c0, c1 = max(pc.min() - 25, 0), pc.max() + 25
fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 6))
a1.imshow(dem[r0:r1, c0:c1], cmap="terrain")
a1.contour(dem[r0:r1, c0:c1], levels=np.arange(0, 6000, 20), colors="k", linewidths=0.3)
a1.plot(pc - c0, pr - r0, "r-", lw=2.5, label="headrace")
a1.plot(pc[0] - c0, pr[0] - r0, "bo", label="intake"); a1.plot(pc[-1] - c0, pr[-1] - r0, "ms", label="forebay")
a1.legend(); a1.set_title("Best scheme: canal hugs the 20 m contours")
d = [0.0]
for (ra, ca, _), (rb, cb, _) in zip(p, p[1:]):
    d.append(d[-1] + CELL * math.hypot(rb - ra, cb - ca))
W0 = dem[p[0][0], p[0][1]] - 1.0
a2.plot(d, [dem[r, c] for r, c, _ in p], "k-", label="ground under canal (DEM)")
a2.plot(d, [W0 - SLOPE * x for x in d], "b-", label="canal water level (1:150)")
a2.plot(d, [river_level[r, c] for r, c, _ in p], "c--", label="river level nearby")
a2.set_xlabel("distance along canal (m)"); a2.set_ylabel("elevation (m)")
a2.set_title(f"Head grows along the canal: {best['head']:.0f} m at forebay, ≈{best['kw']:.0f} kW")
a2.legend()
plt.savefig("outputs/best_scheme_profile.png", dpi=130, bbox_inches="tight")
print("\nfigures saved in outputs/")
