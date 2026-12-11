"""
Path finder for any part of Nepal: source (A) -> reservoir / forebay (B) -> powerhouse (C).

  A  the source: a point on a stream (found automatically) or a point YOU give, such as a
     waterfall you found in the rainy season
  B  the reservoir (forebay): where the gravity canal from A ends
  C  the powerhouse: straight down from B to the river, at least MIN_HEAD lower (default 100 m)

The canal A -> B is found by mhp_proto.gravity_route: a shortest-path search that tracks the
canal water level, so the water always falls at the set gradient and never runs uphill. For each
A, every point the canal reaches is tried as B, and B is chosen by the objective you pick:

  power-per-cost  most kW per unit of canal + penstock cost (the default)
  max-power       most kW, whatever the cost
  reach           the farthest B that still keeps the B -> C drop (take water as far as possible)

You choose the area: any palikas (several at once work together, canals may cross their
borders), whole districts, a province, a lon/lat box, or all of Nepal (run district by district).
All numbers below can be set on the command line, so they are fixed before the run.

Usage (from the prototype/ folder):
  python pathfinder/find_paths.py --palika Siranchok Ajirkot
  python pathfinder/find_paths.py --district GORKHA --objective reach
  python pathfinder/find_paths.py --source 28.10,84.69,120 --min-head 100
  python pathfinder/find_paths.py --list LAMJUNG              # palika names in a district
  python pathfinder/find_paths.py --all-nepal                 # every district, one by one (hours)
Output: outputs/pathfinder/<run name>/ schemes.csv, schemes.gpkg (layers A_source,
        B_reservoir, C_powerhouse, canal, penstock, area), map.png, profiles.png, settings.json
"""
import argparse
import json
import math
import os
import re
import sys
import time

import geopandas as gpd
import matplotlib
import numpy as np
import pandas as pd
from rasterio.features import geometry_mask
from rasterio.transform import rowcol, xy
from scipy import ndimage
from shapely.geometry import LineString, Point, box

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)                      # the prototype/ folder
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "sprint2"))
import mhp_proto as mp                            # noqa: E402
from s2_common import (CELL, MUTM84, PALIKAS, UTM, d8_fast, make_grid, save_layer,  # noqa: E402
                       warp_dem)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = os.path.join(ROOT, "outputs", "pathfinder")

# ---- defaults: every one is a design decision to justify in Chapter 3 ---------------------
DEFAULTS = dict(
    slope=1 / 150,          # canal gradient A -> B (AEPC headrace range is roughly 1:100 to 1:1000)
    min_head=100.0,         # m, B -> C drop (your proposal's minimum)
    max_canal=4000.0,       # m, longest canal searched from each A ("maximum range")
    min_canal=300.0,        # m, shorter "canals" just use the stream's own drop
    powerhouse_radius=500.0,  # m, how far from B the powerhouse C may sit (plan distance)
    stream_km2=1.0,         # km2 upstream for a cell to count as a stream
    area_min=5.0,           # km2 catchment at an automatic source A
    area_max=60.0,
    intakes_per_unit=30,    # automatic sources per palika selected (or per 100 km2 for a box)
    spacing=600.0,          # m between automatic sources
    q_spec=5.0,             # l/s per km2 dry-season flow: PLACEHOLDER until real flow data
    design_share=0.85,      # AEPC: design flow <= 85% of the dry-season flow
    penstock_cost=3.0,      # a metre of penstock costs this many metres of canal
    max_cut=4.0,            # m the ground may rise above the canal water level (cutting)
    max_fill=2.0,           # m it may fall below it (embankment)
    command_dist=500.0,     # m from the canal that small channels can reach a field
    command_drop=150.0,     # m below the canal a field may lie and still be served
    command_slope=35.0,     # degrees: steeper land is not farmed
    buffer=3000.0,          # m around the selected area, so canals may leave it a little
    micro_max_kw=100.0,     # AEPC micro-hydro limit (larger schemes are flagged, not removed)
)
MAX_CELLS = 30e6            # bigger windows are refused: run district by district instead


# ---- area selection ------------------------------------------------------------------------
def load_units():
    g = gpd.read_file(PALIKAS).set_crs(MUTM84, allow_override=True).to_crs(UTM)
    g["DISTRICT"] = g["DISTRICT"].str.upper()
    return g


def norm(s):
    return re.sub(r"[^a-z]", "", s.lower())


def select_area(units, a):
    """Return (polygon of the selected area, its units, a run name)."""
    if a.palika:
        want = {norm(p) for p in a.palika}
        sel = units[units.UNIT_NAME.map(norm).isin(want)]
        missing = want - set(sel.UNIT_NAME.map(norm))
        if missing:
            sys.exit(f"not found: {', '.join(sorted(missing))}. Use --list <DISTRICT> to see names.")
        name = "_".join(sorted(sel.UNIT_NAME.str.replace(" ", "")))[:80]
    elif a.district:
        sel = units[units.DISTRICT.isin([d.upper() for d in a.district])]
        if sel.empty:
            sys.exit(f"no district {a.district}; choose from {sorted(units.DISTRICT.unique())}")
        name = "_".join(sorted({d.upper() for d in a.district}))
    elif a.province:
        sel = units[units.PROVINCE == a.province]
        name = f"province_{a.province}"
    elif a.bbox:
        w, s, e, n = a.bbox
        poly = gpd.GeoSeries([box(w, s, e, n)], crs=4326).to_crs(UTM)
        return poly.iloc[0], units[units.intersects(poly.iloc[0])], f"box_{w}_{s}_{e}_{n}"
    else:
        return None, units.iloc[0:0], "sources"
    return sel.union_all(), sel, name


def parse_sources(items):
    """'lat,lon' or 'lat,lon,flow_l_per_s' -> list of (lon, lat, flow or None)."""
    out = []
    for it in items or []:
        p = [float(v) for v in it.split(",")]
        out.append((p[1], p[0], p[2] if len(p) > 2 else None))
    return out


# ---- terrain ---------------------------------------------------------------------------------
def river_below(dem, streams, radius_cells):
    """For every cell: the lowest stream cell within the radius (where C could sit), its plan
    distance, and its row/col offset. Same idea as mp.nearest_river_level, plus the position."""
    rows, cols = dem.shape
    R = radius_cells
    pad = np.pad(np.where(streams, dem, np.inf), R, constant_values=np.inf)
    level = np.full(dem.shape, np.inf)
    dist = np.full(dem.shape, np.inf)
    off_r = np.zeros(dem.shape, np.int16)
    off_c = np.zeros(dem.shape, np.int16)
    for dr in range(-R, R + 1):
        for dc in range(-R, R + 1):
            if dr * dr + dc * dc > R * R:
                continue
            sh = pad[R + dr:R + dr + rows, R + dc:R + dc + cols]
            better = sh < level
            level[better] = sh[better]
            dist[better] = CELL * math.hypot(dr, dc)
            off_r[better], off_c[better] = dr, dc
    return level, dist, off_r, off_c


def auto_sources(area, inside, n, spacing_cells, a):
    cand = np.argwhere((area >= a.area_min) & (area <= a.area_max) & inside)
    cand = cand[np.random.default_rng(0).permutation(len(cand))]
    picked = []
    rows, cols = area.shape
    for r, c in cand:
        if 10 < r < rows - 10 and 10 < c < cols - 10 and \
           all((r - pr) ** 2 + (c - pc) ** 2 > spacing_cells ** 2 for pr, pc in picked):
            picked.append((int(r), int(c)))
        if len(picked) >= n:
            break
    return picked


def snap(r, c, area, k=3):
    """Move a user's point to the cell with the most upstream area within k cells (~90 m):
    a GPS point beside a waterfall becomes the stream cell itself."""
    r0, c0 = max(r - k, 0), max(c - k, 0)
    win = area[r0:r + k + 1, c0:c + k + 1]
    i, j = np.unravel_index(np.argmax(win), win.shape)
    return r0 + i, c0 + j


# ---- choosing B ------------------------------------------------------------------------------
def choose_b(info, q, lvl, dist, a):
    """Try every point the canal reached as the reservoir B and keep the best by the objective.
    Only points with a B -> C drop of at least min_head qualify."""
    best, best_score, n_ok = None, -math.inf, 0
    for s, (g, d, W) in info.items():
        if d < a.min_canal:
            continue
        r, c, _ = s
        H = W - lvl[r, c]
        if not np.isfinite(H) or H < a.min_head:
            continue
        n_ok += 1
        kw = mp.power_kw(q, H)
        pen = math.hypot(H, max(dist[r, c], CELL))
        if a.objective == "power-per-cost":
            score = kw / (g + a.penstock_cost * pen + 1.0)
        elif a.objective == "max-power":
            score = kw - 1e-6 * g
        else:                                         # reach
            score = d + 1e-3 * kw
        if score > best_score:
            best, best_score = (s, g, d, W, H, kw, pen), score
    return best, n_ok


def command_area(canal_rc, W_along, dem, slope_deg, a):
    """Land (ha) a canal can serve by gravity: within command_dist of the canal, lower than the
    canal water level (but not more than command_drop below it), and not too steep to farm."""
    rs, cs = np.array([p[0] for p in canal_rc]), np.array([p[1] for p in canal_rc])
    pad = int(a.command_dist / CELL) + 2
    r0, r1 = max(rs.min() - pad, 0), min(rs.max() + pad + 1, dem.shape[0])
    c0, c1 = max(cs.min() - pad, 0), min(cs.max() + pad + 1, dem.shape[1])
    mask = np.ones((r1 - r0, c1 - c0), bool)
    wl = np.full(mask.shape, np.nan)
    mask[rs - r0, cs - c0] = False
    wl[rs - r0, cs - c0] = W_along
    d, idx = ndimage.distance_transform_edt(mask, return_indices=True)
    w_near = wl[idx[0], idx[1]]
    z = dem[r0:r1, c0:c1]
    ok = (d * CELL <= a.command_dist) & (z < w_near) & (z > w_near - a.command_drop) & \
         (slope_deg[r0:r1, c0:c1] <= a.command_slope)
    return ok.sum() * CELL * CELL / 1e4


# ---- one run --------------------------------------------------------------------------------
def run(a, units, poly, sel, name):
    t0 = time.time()
    sources = parse_sources(a.source)
    geoms = []
    if poly is not None:
        geoms.append(poly.buffer(a.buffer))
    if sources:
        pts = gpd.GeoSeries([Point(x, y) for x, y, _ in sources], crs=4326).to_crs(UTM)
        geoms.append(pts.buffer(a.max_canal + 1500).union_all())
    xmin, ymin, xmax, ymax = gpd.GeoSeries(geoms, crs=UTM).total_bounds
    transform, shape = make_grid(xmin, ymin, xmax, ymax)
    if shape[0] * shape[1] > MAX_CELLS:
        sys.exit(f"area is {shape[0] * shape[1] / 1e6:.0f} M cells, too big for one window; "
                 "select fewer palikas or use --all-nepal, which runs district by district")
    print(f"[{name}] grid {shape} ({shape[0] * shape[1] / 1e6:.1f} M cells of 30 m)")

    dem = warp_dem(transform, shape).astype(np.float64)          # downloads tiles once
    filled = mp.fill_depressions(dem)
    area = d8_fast(filled)
    area3000 = d8_fast(filled, weight=dem < 3000)     # catchment below 3000 m, for Hydest floods (sprint 5)
    streams = area >= a.stream_km2
    lvl, dist, offr, offc = river_below(dem, streams, max(1, int(a.powerhouse_radius / CELL)))
    cost, slope_deg, half_relief = mp.slope_cost(dem, CELL)
    print(f"  terrain ready in {time.time() - t0:.0f} s")

    # sources: automatic ones inside the area, plus yours
    todo = []
    if poly is not None:
        inside = ~geometry_mask([poly], shape, transform)
        n = a.n_sources or max(1, a.intakes_per_unit * max(len(sel), 1))
        for r, c in auto_sources(area, inside, n, a.spacing / CELL, a):
            todo.append(("auto", r, c, None))
    for lon, lat, flow in sources:
        x, y = gpd.GeoSeries([Point(lon, lat)], crs=4326).to_crs(UTM).iloc[0].coords[0]
        r, c = rowcol(transform, x, y)
        if not (0 <= r < shape[0] and 0 <= c < shape[1]):
            print(f"  source {lat},{lon} is outside the grid, skipped")
            continue
        r, c = snap(r, c, area)
        todo.append(("yours", r, c, flow))
    print(f"  {len(todo)} sources ({sum(t[0] == 'yours' for t in todo)} yours)")

    rows, lines_canal, lines_pen, pts_a, pts_b, pts_c = [], [], [], [], [], []
    for i, (kind, r, c, flow) in enumerate(todo):
        q_ls = flow if flow is not None else a.design_share * a.q_spec * area[r, c]
        q = q_ls / 1000.0
        parent, info = mp.gravity_route(dem, cost, (r, c), cell=CELL, slope=a.slope,
                                        max_cut=a.max_cut, max_fill=a.max_fill,
                                        max_len=a.max_canal, half_relief=half_relief)
        best, n_ok = choose_b(info, q, lvl, dist, a)
        row = dict(scheme_id=i, source=kind, catch_km2=round(float(area[r, c]), 1),
                   catch3000_km2=round(float(area3000[r, c]), 1), q_ls=round(q_ls, 1),
                   feasible=best is not None, b_options=n_ok, longest_canal_m=round(max(v[1] for v in info.values())))
        xa, ya = xy(transform, r, c)
        row["a_lon"], row["a_lat"] = gpd.GeoSeries([Point(xa, ya)], crs=UTM).to_crs(4326).iloc[0].coords[0]
        row["a_elev_m"] = round(float(dem[r, c]), 1)
        pts_a.append(dict(scheme_id=i, geometry=Point(xa, ya)))
        if best:
            s, g, d, W, H, kw, pen = best
            path = mp._backtrack(parent, s)
            rc = [(p[0], p[1]) for p in path]
            W_along = [info[p][2] for p in path]
            br, bc = s[0], s[1]
            cr, cc = br + int(offr[br, bc]), bc + int(offc[br, bc])
            xb, yb = xy(transform, br, bc)
            xc, yc = xy(transform, cr, cc)
            row.update(canal_m=round(d), b_water_level_m=round(W, 1), c_river_level_m=round(float(lvl[br, bc]), 1),
                       head_m=round(H, 1), penstock_m=round(pen), kw=round(kw, 1),
                       size="micro" if kw <= a.micro_max_kw else "mini (above micro limit)",
                       mean_canal_slope_deg=round(float(np.mean([slope_deg[p] for p in rc])), 1),
                       command_ha=round(command_area(rc, W_along, dem, slope_deg, a), 1))
            lines_canal.append(dict(scheme_id=i, geometry=LineString([xy(transform, p[0], p[1]) for p in rc]
                                                                    if len(rc) > 1 else [(xa, ya), (xb, yb)])))
            lines_pen.append(dict(scheme_id=i, geometry=LineString([(xb, yb), (xc, yc)])))
            pts_b.append(dict(scheme_id=i, geometry=Point(xb, yb)))
            pts_c.append(dict(scheme_id=i, geometry=Point(xc, yc)))
            row["_profile"] = (np.r_[0, np.cumsum([CELL * math.hypot(rc[k][0] - rc[k - 1][0], rc[k][1] - rc[k - 1][1])
                                                   for k in range(1, len(rc))])],
                               [dem[p] for p in rc], W_along, float(lvl[br, bc]))
        rows.append(row)
        if (i + 1) % 10 == 0:
            print(f"  routed {i + 1}/{len(todo)}")

    df = pd.DataFrame(rows)
    ok = df[df.feasible].copy() if len(df) else df
    # which palika each point falls in: shows schemes that cross palika borders
    if len(ok):
        for key, pts in (("a", pts_a), ("b", pts_b), ("c", pts_c)):
            g = gpd.GeoDataFrame(pts, crs=UTM)
            j = gpd.sjoin(g, units[["UNIT_NAME", "DISTRICT", "geometry"]], how="left", predicate="within")
            j = j.drop_duplicates("scheme_id").set_index("scheme_id")
            df[f"{key}_palika"] = df.scheme_id.map(j.UNIT_NAME)
            if key == "a":
                df["district"] = df.scheme_id.map(j.DISTRICT)
        df["crosses_palikas"] = df.feasible & (df.a_palika != df.c_palika)
    out = os.path.join(OUT, name)
    os.makedirs(out, exist_ok=True)
    profiles = {r["scheme_id"]: r.pop("_profile") for r in rows if "_profile" in r}
    df = df.drop(columns="_profile", errors="ignore")
    sort = {"power-per-cost": "kw", "max-power": "kw", "reach": "canal_m"}[a.objective]
    if "kw" in df:
        df = df.sort_values(["feasible", sort], ascending=False)
    df.to_csv(os.path.join(out, "schemes.csv"), index=False)
    with open(os.path.join(out, "settings.json"), "w") as fh:
        json.dump({k: v for k, v in vars(a).items() if k not in ("list",)}, fh, indent=2, default=str)

    # GIS layers (one GeoPackage per layer name; open them all in QGIS)
    layers = {"A_source": pts_a, "B_reservoir": pts_b, "C_powerhouse": pts_c,
              "canal": lines_canal, "penstock": lines_pen}
    attrs = df.drop(columns=[c for c in ("geometry",) if c in df])
    for lname, feats in layers.items():
        if feats:
            g = gpd.GeoDataFrame(feats, crs=UTM).merge(attrs, on="scheme_id", how="left")
            save_layer(g, os.path.join(out, f"{lname}.gpkg"))
    if poly is not None:
        save_layer(gpd.GeoDataFrame({"name": [name]}, geometry=[poly], crs=UTM), os.path.join(out, "area.gpkg"))

    plot_map(dem, transform, poly, sel, df, lines_canal, lines_pen, pts_a, pts_b, pts_c, a, name, out)
    plot_profiles(df, profiles, a, out)
    n_ok = int(df.feasible.sum())
    print(f"  {n_ok}/{len(df)} sources have a layout with a B -> C drop >= {a.min_head:.0f} m; "
          f"total {df.kw.sum() if 'kw' in df else 0:.0f} kW (placeholder flow); {time.time() - t0:.0f} s")
    if n_ok:
        cols = ["scheme_id", "source", "a_palika", "c_palika", "q_ls", "canal_m", "head_m", "penstock_m",
                "kw", "command_ha"]
        print(df[df.feasible][cols].head(10).to_string(index=False))
    print(f"  saved to {out}")
    return df


def plot_map(dem, transform, poly, sel, df, canals, pens, pa, pb, pc, a, name, out):
    ext = (transform.c, transform.c + CELL * dem.shape[1], transform.f - CELL * dem.shape[0], transform.f)
    ls = matplotlib.colors.LightSource(azdeg=315, altdeg=45)
    fig, ax = plt.subplots(figsize=(10, 10))
    ax.imshow(ls.hillshade(dem, vert_exag=2, dx=CELL, dy=CELL), cmap="gray", extent=ext, alpha=0.9)
    ax.imshow(dem, cmap="terrain", extent=ext, alpha=0.35)
    if len(sel):
        sel.boundary.plot(ax=ax, color="k", lw=0.8)
    kw = df.set_index("scheme_id").kw if "kw" in df else pd.Series(dtype=float)
    if canals:
        g = gpd.GeoDataFrame(canals, crs=UTM)
        g["kw"] = g.scheme_id.map(kw)
        g.plot(ax=ax, column="kw", cmap="autumn_r", lw=2.5, legend=True,
               legend_kwds={"label": "kW (placeholder flow)", "shrink": 0.5})
        gpd.GeoDataFrame(pens, crs=UTM).plot(ax=ax, color="#1f4e9c", lw=1.5)
        gpd.GeoDataFrame(pb, crs=UTM).plot(ax=ax, color="#1f4e9c", markersize=18, marker="s", label="B reservoir")
        gpd.GeoDataFrame(pc, crs=UTM).plot(ax=ax, color="#c0392b", markersize=18, marker="^", label="C powerhouse")
    ga = gpd.GeoDataFrame(pa, crs=UTM)
    if len(ga):
        feas = ga.scheme_id.map(df.set_index("scheme_id").feasible)
        ga[feas].plot(ax=ax, color="#2e7d32", markersize=16, label="A source")
        if (~feas).any():
            ga[~feas].plot(ax=ax, color="grey", markersize=8, label="A, no layout")
    ax.legend(loc="lower left", fontsize=8)
    ax.set_title(f"{name}: A source -> canal at 1:{1 / a.slope:.0f} -> B reservoir -> C powerhouse "
                 f"(drop >= {a.min_head:.0f} m), objective {a.objective}", fontsize=10)
    ax.ticklabel_format(style="plain")
    ax.tick_params(axis="x", labelrotation=45)
    fig.savefig(os.path.join(out, "map.png"), dpi=120, bbox_inches="tight")
    plt.close(fig)


def plot_profiles(df, profiles, a, out, n=4):
    ids = [i for i in df[df.feasible].scheme_id if i in profiles][:n]
    if not ids:
        return
    fig, axes = plt.subplots(1, len(ids), figsize=(4.2 * len(ids), 3.8), squeeze=False)
    for ax, i in zip(axes[0], ids):
        dist, ground, water, river = profiles[i]
        r = df.set_index("scheme_id").loc[i]
        ax.plot(dist, ground, color="k", lw=1, label="ground under canal")
        ax.plot(dist, water, color="#1f77b4", lw=2, label="canal water level")
        ax.plot([dist[-1], dist[-1]], [water[-1], river], color="#c0392b", lw=2, label=f"B to C drop {r.head_m:.0f} m")
        ax.axhline(river, color="#17becf", ls=":", lw=1, label="river at C")
        ax.set(title=f"scheme {i}: {r.kw:.0f} kW, canal {r.canal_m:.0f} m", xlabel="distance along canal (m)",
               ylabel="elevation (m)")
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "profiles.png"), dpi=120, bbox_inches="tight")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    g = p.add_argument_group("where")
    g.add_argument("--palika", nargs="+", help="one or more palika names (they are treated as one area)")
    g.add_argument("--district", nargs="+", help="one or more district names, e.g. GORKHA LAMJUNG")
    g.add_argument("--province", type=int, help="province number 1-7")
    g.add_argument("--bbox", nargs=4, type=float, metavar=("W", "S", "E", "N"), help="lon/lat box")
    g.add_argument("--source", nargs="+", help="your own sources A as lat,lon or lat,lon,flow_l_per_s")
    g.add_argument("--all-nepal", action="store_true", help="every district, one after another")
    g.add_argument("--list", metavar="DISTRICT", help="print the palika names of a district and stop")
    g.add_argument("--name", help="run name (output folder)")
    o = p.add_argument_group("design numbers (fixed before the run)")
    for k, v in DEFAULTS.items():
        o.add_argument("--" + k.replace("_", "-"), type=type(v), default=v)
    o.add_argument("--n-sources", type=int, default=0, help="automatic sources in total (0 = intakes-per-unit x palikas)")
    o.add_argument("--objective", choices=["power-per-cost", "max-power", "reach"], default="power-per-cost")
    a = p.parse_args()

    units = load_units()
    if a.list:
        print("\n".join(sorted(units[units.DISTRICT == a.list.upper()].UNIT_NAME)))
        return
    if a.all_nepal:
        allrows = []
        for d in sorted(units.DISTRICT.unique()):
            a.district, a.palika = [d], None
            poly, sel, name = select_area(units, a)
            try:
                allrows.append(run(a, units, poly, sel, name).assign(run=name))
            except SystemExit as e:
                print(f"  {d}: {e}")
        pd.concat(allrows).to_csv(os.path.join(OUT, "all_nepal_schemes.csv"), index=False)
        return
    if not (a.palika or a.district or a.province or a.bbox or a.source):
        p.error("choose an area (--palika, --district, --province, --bbox) and/or --source points")
    poly, sel, name = select_area(units, a)
    if a.source and poly is None:
        name = "sources_" + "_".join(s.replace(",", "-") for s in a.source)[:60]
    run(a, units, poly, sel, a.name or name)


if __name__ == "__main__":
    main()
