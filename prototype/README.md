# Prototype: gravity-fed headrace routing on a satellite DEM (Gorkha)

> **Written by Claude (AI) as a research-assistant prototype to test whether the idea works.** It is not student work.
> Use it to understand the method, then rebuild and extend it yourself in your own code, and declare AI assistance as your college requires.

## 1. What was tested

**Research question being tested:** *Can a free 30 m satellite DEM, plus a search algorithm that holds a canal at a fixed gentle slope, find feasible gravity-fed micro-hydro layouts (intake → canal → forebay → penstock) automatically?*

**Short answer: yes, at corridor level.** The algorithm found a feasible layout for 23 of 25 randomly chosen intakes in a 15 × 17 km area of Gorkha in about 17 seconds. The DEM is too coarse to set the exact canal levels, though.

## 2. Files

| File | What it does |
|---|---|
| `mhp_proto.py` | The library: DEM loading/reprojection, sink filling, D8 flow, gravity routing, forebay choice, power |
| `test_synthetic.py` | Proves the router is correct on a terrain whose answer is known |
| `run_gorkha_demo.py` | Runs everything on real Copernicus GLO-30 data for Gorkha |
| `data/cop30_N28_E084.tif` | Copernicus GLO-30 tile N28 E084 (downloaded from the public AWS bucket `copernicus-dem-30m`) |
| `outputs/*.png` | The figures below |

## 3. How to run it on your laptop

```bash
conda create -n mhp python=3.11 numpy scipy matplotlib rasterio -c conda-forge
conda activate mhp
cd prototype
python test_synthetic.py      # should print "ALL CHECKS PASSED"
python run_gorkha_demo.py     # ~20 s; writes outputs/gorkha_routes.png, best_scheme_profile.png
```

## 4. How it works, and why each step exists

**Step 1: Reproject to metres (`load_and_project`).** The DEM comes in degrees. Slope and canal gradient need metres, so it is reprojected to UTM zone 45N (EPSG:32645) at 30 m.

**Step 2: Fill pits (`fill_depressions`, priority-flood).** Radar DEMs contain false pits where water would get "stuck". Filling them lets every cell drain to the edge, so the stream network is continuous.

**Step 3: D8 flow and streams (`d8_flow`).** Each cell sends its water to its steepest downhill neighbour. Summing the upstream cells gives the *catchment area* of every cell. Cells with ≥ 1 km² upstream are treated as streams. Intakes were picked on streams with 5–60 km² catchments, a micro-hydro size.

**Step 4: The core idea, gravity-constrained routing (`gravity_route`).**
- A normal shortest path only knows *where* it is. Our search also remembers **how far the water has travelled (d)**, so it knows the canal water level exactly: **W(d) = W₀ − S·d** (here S = 1:150).
- A move into a cell is allowed only if the ground there is close to W(d), within a cut/fill tolerance. **So the water can never run uphill. Gravity is guaranteed by construction, not learned.**
- Among the allowed paths, the search prefers cheap ones. Cost = path length × (hillside-steepness cost + penalty for extra cut/fill). This hand-made cost is the **baseline that the ML model will later replace**.

**Step 5: Choose the forebay (`best_forebay`).** At every point the canal reaches, head = canal water level − the lowest river within 180 m (where a powerhouse would go). It picks the point with the best *power ÷ (canal cost + 3 × penstock length)*.

**Step 6: Power (`power_kw`).** The AEPC rule from the manual: **P = 9.81 × Q × H × 0.5**.

## 5. Results

### 5.1 Synthetic sanity test (proves correctness)
On an inclined plane (10% ground slope), a 1:150 canal must cross the contours at a known angle.

```
path cells: 51  length: 1537 m
water level: 940.00 -> 929.75 m (drop 10.25 m, expected ≈ 10.25)
max |ground - water level|: 1.48 m
max deviation from analytic line: 16.0 m      (about half a 30 m pixel)
ALL CHECKS PASSED
```
![synthetic](outputs/synthetic_test.png)

### 5.2 Real data: Gorkha (84.60–84.75 E, 28.05–28.20 N)
![routes](outputs/gorkha_routes.png)

Top schemes (Q is a **placeholder**: 85% of 5 l/s per km², NOT real hydrology):

| # | lat | lon | catchment km² | Q l/s | canal m | head m | penstock m | kW |
|---|---|---|---|---|---|---|---|---|
| 1 | 28.1037 | 84.6930 | 23.4 | 100 | 2828 | 106.3 | 205 | 52.0 |
| 2 | 28.0929 | 84.6575 | 18.6 | 79 | 912 | 73.7 | 195 | 28.6 |
| 3 | 28.0566 | 84.6403 | 21.6 | 92 | 132 | 61.1 | 165 | 27.5 |
| 4 | 28.1859 | 84.6225 | 11.9 | 51 | 0 | 99.0 | 196 | 24.6 |
| 5 | 28.0860 | 84.6497 | 5.9 | 25 | 1381 | 127.1 | 216 | 15.7 |

(23 of 25 intakes produced a feasible layout. The full table is printed by the script.)

![best scheme](outputs/best_scheme_profile.png)

## 6. What the test taught us (write these down: they are findings for your thesis)

1. **The "skirt rule" works and the head appears by itself.** In the best scheme (right-hand plot) the canal water level (blue) falls only ~19 m over 2.8 km. Meanwhile the river it ends above (cyan) is ~100 m lower, because the canal carried water from a tributary round the hillside to a point high above the main valley. That is exactly how real Nepali MHPs gain head.
2. **Gravity is guaranteed by the algorithm, not by ML.** This is your strongest design argument: the ML component can only change *which* valid route is chosen. It can never produce an invalid one.
3. **30 m pixels are coarse on steep hills.** At first the router found *no path at all* on steep ground. On a 35° slope a single 30 m pixel spans about 10 m of height, while a 1:150 canal drops only 0.2 m per pixel. The fix was to let the canal sit anywhere along the contour *inside* a pixel (the `half_relief` tolerance). Thesis point: **DEM resolution sets a hard limit on precision**.
4. **The DEM is noisy along the canal.** The black line (ground under the canal) wobbles ±10–15 m around the water level. A real canal can't do that. So outputs are **corridors for field survey**, not final alignments. This is your key limitation and also your ethics argument (don't over-trust the tool).
5. **DEM artefacts are visible.** The straight parallel "streams" in the top-left of the map are an artefact of flow routing across a large flat or filled area of the DEM. Always inspect the map; never trust the numbers blindly.
6. **Some layouts have no canal (canal = 0 m).** Here the intake is on a steep stream right above a deeper river, so a penstock alone gives the head. That is realistic, but these cases need checking against the AEPC penstock rules (head loss ≤ 10%).

## 7. What is NOT done yet (your next steps)

| Gap | What you do |
|---|---|
| **Real design flow** | Replace the placeholder Q with the MIP method (manual ch. 3) or DHM data. This is where an ML flow model would go if you choose that framing. |
| **ML learned cost** | Export canals from overpass-turbo.eu (query `way["waterway"~"canal|ditch"]` in the Gorkha box). Then: rasterise → sample canal vs nearby non-canal cells → features (slope, curvature, land cover, distance to stream, aspect) → Random Forest with spatial CV → cost = 1 + k·(1 − P(canal)). Rerun and compare against the baseline cost. *(I couldn't reach OpenStreetMap from my environment, so this needs your export.)* |
| **Validation** | Compare generated routes against real canals or AEPC plants: mean distance, % within 30/60 m. |
| **DEM sensitivity** | Rerun with SRTM and compare. |
| **AEPC checks** | Penstock head loss (D = 41·Q^0.38), canal velocity ≥ 0.3 m/s, freeboard. |

## 8. Parameters you can change (and should discuss in the thesis)

`SLOPE` (canal gradient), `max_cut`/`max_fill` (how much digging or embankment is acceptable), `AREA_RANGE` (catchment size), the stream threshold (1 km²), the powerhouse search radius (6 cells ≈ 180 m), and `penstock_cost`. Each is a design assumption. Run a sensitivity test on a few of them.

## Sprint 4 (added 27 Oct 2026): statistics and the siting framework

`sprint4/` tests how far every number above can be trusted: feature-engineering statistics, confidence intervals for the model, the formal H1 test, a Copernicus vs SRTM DEM comparison, and the staged siting framework from the literature thesis with AHP, entropy weights and Monte Carlo ranking. See `sprint4/README.md`. One environment now covers all sprints: `conda env create -f environment.yml`.

## Sprint 5 (added 19 Nov 2026): AEPC design rules

`sprint5/` closes the "Real design flow" (in part) and "AEPC checks" gaps from section 7. It adds the MIP monthly hydrograph and the 11-month design flow, Hydest floods, and canal and penstock checks. Every formula is tested against the AEPC manual's worked examples (`python sprint5/test_aepc.py`). The flow is still a placeholder until you measure it, but `python sprint5/aepc.py --flow <l/s> --date MM-DD --region <1-7>` turns one field measurement into an AEPC design flow. See `sprint5/README.md`.
