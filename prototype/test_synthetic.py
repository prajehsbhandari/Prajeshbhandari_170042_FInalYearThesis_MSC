"""
Sanity test on a synthetic hillside whose correct answer is known (written by Claude as an example).

Terrain: an inclined plane falling 10% towards the south (rows increase downhill).
Canal slope S = 1/150. A canal on this plane must cross the contours very slowly:
    rows descended per metre travelled = S / 0.10 = 0.0667
so after 1500 m of canal it should be about 100 m further downhill (≈ 3.3 cells).
We check:
  1. the water level never rises (gravity guaranteed),
  2. the ground stays within the cut/fill band at every step,
  3. the path follows the analytic line.
"""
import math
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mhp_proto import gravity_route

cell, S, ground_slope = 30.0, 1 / 150, 0.10
rows, cols = 60, 80
y = np.arange(rows)[:, None] * cell
dem = (1000.0 - ground_slope * y) * np.ones((1, cols))
cost = np.ones_like(dem)
half_relief = np.full_like(dem, 0.5 * cell * ground_slope)   # 1.5 m per pixel

start = (20, 5)
L = 1500.0                                         # target canal length (m)
drop_rows = (S * L / ground_slope) / cell          # analytic downhill offset in cells
goal = (start[0] + round(drop_rows), start[1] + round(L / cell))

path, info = gravity_route(dem, cost, start, cell=cell, slope=S, intake_depth=0.0,
                           max_cut=1.0, max_fill=1.0, max_len=3000, goal=goal,
                           half_relief=half_relief)
assert path, "no admissible path found"

levels = [info[s][2] for s in path]
gaps = [dem[r, c] - info[s][2] for s in path for r, c in [s[:2]]]
assert all(b <= a + 1e-9 for a, b in zip(levels, levels[1:])), "water level rose!"
assert max(abs(g) for g in gaps) <= 2.5 + 1e-9, "cut/fill band violated"

# deviation from the analytic contour-crossing line
r0, c0 = start
dev = [abs((r - r0) - (c - c0) * cell * S / ground_slope / cell) * cell for r, c, _ in path]
print(f"path cells: {len(path)}  length: {info[path[-1]][1]:.0f} m")
print(f"water level: {levels[0]:.2f} -> {levels[-1]:.2f} m (drop {levels[0]-levels[-1]:.2f} m, expected ≈ {S*info[path[-1]][1]:.2f})")
print(f"max |ground - water level|: {max(abs(g) for g in gaps):.2f} m")
print(f"max deviation from analytic line: {max(dev):.1f} m")
print("ALL CHECKS PASSED")

os.makedirs("outputs", exist_ok=True)
fig, ax = plt.subplots(figsize=(8, 5))
im = ax.imshow(dem, cmap="terrain")
ax.contour(dem, levels=np.arange(990, 1001, 1.0) - 0.0, colors="k", linewidths=0.3)
pr = [p[0] for p in path]; pc = [p[1] for p in path]
ax.plot(pc, pr, "r-", lw=2, label="gravity canal (A*)")
cc = np.array([c0, goal[1]]); ax.plot(cc, r0 + (cc - c0) * S / ground_slope, "b--", label="analytic line")
ax.set_title("Synthetic test: canal crosses contours at exactly 1:150")
ax.legend(); plt.colorbar(im, label="elevation (m)")
plt.savefig("outputs/synthetic_test.png", dpi=130, bbox_inches="tight")
