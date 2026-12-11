"""
mhp_proto.py: proof-of-concept for gravity-fed headrace routing on a satellite DEM.


Pipeline
  1. load_and_project()   crop a Copernicus DEM tile and reproject it to metres (UTM 45N)
  2. fill_depressions()   priority-flood sink filling so water can always drain
  3. d8_flow()            D8 flow direction + flow accumulation -> stream network
  4. gravity_route()      the core idea: a Dijkstra/A* search whose state includes the
                          distance travelled, so the canal water level W(d) = W0 - S*d
                          is known at every step and the canal can never run uphill
  5. power_kw()           AEPC power estimate P = 9.81 * Q * H * 0.5
"""
import heapq
import math

import numpy as np
import rasterio
from rasterio.warp import calculate_default_transform, reproject, Resampling
from rasterio.windows import from_bounds

# 8 neighbours: (d_row, d_col)
NEIGHBOURS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


# ----------------------------------------------------------------------------------------
# 1. Data
# ----------------------------------------------------------------------------------------
def load_and_project(path, bounds_lonlat, dst_crs="EPSG:32645", res=30.0):
    """Crop a geographic DEM to (west, south, east, north) and reproject it to a metric CRS.

    Why: slope, distance and gradient must be in metres. Degrees are not square on the
    ground (1 deg longitude is shorter than 1 deg latitude at 28 N).
    """
    with rasterio.open(path) as src:
        win = from_bounds(*bounds_lonlat, transform=src.transform)
        data = src.read(1, window=win)
        src_transform = src.window_transform(win)
        h, w = data.shape
        west, south, east, north = bounds_lonlat
        transform, width, height = calculate_default_transform(
            src.crs, dst_crs, w, h, west, south, east, north, resolution=res)
        out = np.empty((height, width), dtype=np.float32)
        reproject(data, out, src_transform=src_transform, src_crs=src.crs,
                  dst_transform=transform, dst_crs=dst_crs, resampling=Resampling.bilinear)
    return out, transform


# ----------------------------------------------------------------------------------------
# 2-3. Hydrology
# ----------------------------------------------------------------------------------------
def fill_depressions(dem):
    """Priority-flood (Barnes et al., 2014). Raises every pit to its spill level.

    Why: DEM noise creates false pits. Without filling, flow routing stops inside them
    and the stream network breaks into pieces.
    """
    rows, cols = dem.shape
    filled = dem.astype(np.float64).copy()
    seen = np.zeros(dem.shape, bool)
    pq = []
    for r in range(rows):
        for c in (0, cols - 1):
            heapq.heappush(pq, (filled[r, c], r, c)); seen[r, c] = True
    for c in range(cols):
        for r in (0, rows - 1):
            if not seen[r, c]:
                heapq.heappush(pq, (filled[r, c], r, c)); seen[r, c] = True
    while pq:
        z, r, c = heapq.heappop(pq)
        for dr, dc in NEIGHBOURS:
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols and not seen[nr, nc]:
                seen[nr, nc] = True
                filled[nr, nc] = max(filled[nr, nc], z + 1e-4)  # tiny gradient so flats drain
                heapq.heappush(pq, (filled[nr, nc], nr, nc))
    return filled


def d8_flow(filled, cell):
    """D8: each cell drains to its steepest-descent neighbour. Returns accumulation in km2."""
    rows, cols = filled.shape
    receiver = -np.ones(filled.size, dtype=np.int64)
    for r in range(rows):
        for c in range(cols):
            best, target = 0.0, -1
            for dr, dc in NEIGHBOURS:
                nr, nc = r + dr, c + dc
                if 0 <= nr < rows and 0 <= nc < cols:
                    drop = (filled[r, c] - filled[nr, nc]) / (cell * math.hypot(dr, dc))
                    if drop > best:
                        best, target = drop, nr * cols + nc
            receiver[r * cols + c] = target
    acc = np.ones(filled.size)
    for idx in np.argsort(-filled, axis=None):          # highest cell first
        if receiver[idx] >= 0:
            acc[receiver[idx]] += acc[idx]
    return (acc * cell * cell / 1e6).reshape(filled.shape)  # catchment area, km2


def nearest_river_level(dem, streams, radius_cells, cell=30.0):
    """Lowest stream elevation within radius_cells of each cell = where a powerhouse could sit.
    Also returns the horizontal distance (m) to that stream cell = penstock plan length."""
    river = np.where(streams, dem, np.inf)
    level = np.full(dem.shape, np.inf)
    dist = np.full(dem.shape, np.inf)
    rows, cols = dem.shape
    R = radius_cells
    pad = np.pad(river, R, constant_values=np.inf)
    for dr in range(-R, R + 1):
        for dc in range(-R, R + 1):
            if dr * dr + dc * dc > R * R:
                continue
            shifted = pad[R + dr:R + dr + rows, R + dc:R + dc + cols]
            better = shifted < level
            level[better] = shifted[better]
            dist[better] = cell * math.hypot(dr, dc)
    return level, dist


# ----------------------------------------------------------------------------------------
# 4. Gravity-constrained routing (the core idea)
# ----------------------------------------------------------------------------------------
def gravity_route(dem, cost, start, cell=30.0, slope=1 / 150, intake_depth=1.0,
                  max_cut=4.0, max_fill=2.0, max_len=4000.0, goal=None,
                  w_gap=0.5, bucket=10.0, half_relief=None):
    """Search canal paths that drop exactly `slope` per metre from the intake.

    State = (row, col, distance bucket). Because distance is part of the state,
    the canal water level W(d) = W0 - slope*d is known exactly, and a move is allowed only
    if the ground there is within [W - max_fill, W + max_cut]:
      ground much higher than W -> deep cutting/tunnel (rejected)
      ground much lower than W  -> high embankment/aqueduct (rejected)
    So gravity flow is guaranteed by construction. The cost surface only chooses
    WHICH admissible path is preferred.

    half_relief: elevation range inside each 30 m pixel (0.5 * cell * tan(slope)).
    On a steep hillside one pixel spans many metres of height, and the canal can sit
    anywhere on the contour inside it. So the tolerance band is widened by this amount.
    Without it, no path exists on steep 30 m terrain: a lesson in DEM resolution.

    Returns (states, parent): states maps (r, c, k) -> (g_cost, distance, water_level).
    If `goal` (r, c) is given, A* stops there and the path is returned as a list.
    """
    rows, cols = dem.shape
    r0, c0 = start
    W0 = dem[r0, c0] - intake_depth
    s0 = (r0, c0, 0)
    best = {s0: 0.0}
    info = {s0: (0.0, 0.0, W0)}
    parent = {s0: None}
    h = (lambda r, c: cell * math.hypot(r - goal[0], c - goal[1])) if goal else (lambda r, c: 0.0)
    pq = [(h(r0, c0), 0.0, 0.0, s0)]
    while pq:
        _, g, d, s = heapq.heappop(pq)
        if g > best.get(s, math.inf):
            continue
        r, c, _ = s
        if goal and (r, c) == tuple(goal):
            return _backtrack(parent, s), info
        for dr, dc in NEIGHBOURS:
            nr, nc = r + dr, c + dc
            if not (0 <= nr < rows and 0 <= nc < cols):
                continue
            step = cell * math.hypot(dr, dc)
            nd = d + step
            if nd > max_len:
                continue
            W = W0 - slope * nd
            gap = dem[nr, nc] - W                    # + = cut, - = fill
            hr = 0.0 if half_relief is None else half_relief[nr, nc]
            if gap > max_cut + hr or -gap > max_fill + hr:
                continue                             # gravity / buildability rule
            excess = max(0.0, abs(gap) - hr)         # cut/fill beyond what the pixel allows
            ng = g + step * (cost[nr, nc] + w_gap * excess)
            ns = (nr, nc, int(nd // bucket))
            if ng < best.get(ns, math.inf):
                best[ns] = ng
                info[ns] = (ng, nd, W)
                parent[ns] = s
                heapq.heappush(pq, (ng + h(nr, nc), ng, nd, ns))
    return (None if goal else parent), info


def _backtrack(parent, s):
    path = []
    while s is not None:
        path.append(s)
        s = parent[s]
    return path[::-1]


def best_forebay(info, parent, river_level, river_dist, cell, q_m3s, penstock_cost=3.0):
    """Choose the forebay that maximises power per unit cost.

    head = canal water level at the forebay - lowest river level nearby (the powerhouse).
    Cost proxy = canal cost + penstock_cost * penstock length (a pipe costs more per m).
    """
    best_s, best_score = None, -1.0
    for s, (g, d, W) in info.items():
        r, c, _ = s
        H = W - river_level[r, c]
        if not np.isfinite(H) or H < 10:            # AEPC/Pelton: below ~10 m is not useful
            continue
        P = power_kw(q_m3s, H)
        pen_len = math.hypot(H, max(river_dist[r, c], cell))   # penstock length (m)
        score = P / (g + penstock_cost * pen_len + 1.0)
        if score > best_score:
            best_s, best_score = s, score
    return best_s, _backtrack(parent, best_s) if best_s else None


# ----------------------------------------------------------------------------------------
# 5. Power (AEPC design aids manual, ch. 7)
# ----------------------------------------------------------------------------------------
def power_kw(q_m3s, head_m, eff=0.5):
    """AEPC/MGSP guideline: P = 9.81 * Q * H * 0.5 (50% overall efficiency)."""
    return 9.81 * q_m3s * head_m * eff


def slope_cost(dem, cell):
    """Hand-weighted baseline cost: steeper hillside = harder and riskier to build a canal.
    (The ML step later REPLACES this with a cost learned from real canals.)"""
    gy, gx = np.gradient(dem, cell)
    slope_deg = np.degrees(np.arctan(np.hypot(gx, gy)))
    half_relief = 0.5 * cell * np.tan(np.radians(slope_deg))
    return 1.0 + (slope_deg / 30.0) ** 2, slope_deg, half_relief
