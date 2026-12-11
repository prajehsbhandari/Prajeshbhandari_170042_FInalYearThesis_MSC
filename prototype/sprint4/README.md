# Sprint 4: statistics and feature engineering (how sure are we?)

> Code written by Claude (AI) as a research assistant for this project. Run it, read it, change it, and be ready to explain every step in the viva. Your brief says the work must be your own and asks you to acknowledge tools, so declare the AI assistance as your college requires, and confirm with your module leader (Manoj Shrestha) what AI use is allowed.

## What it adds

Sprints 1 to 3 built the tool: gravity routing, a Random Forest canal cost, and water layers. Sprint 4 builds no new GIS layers. It tests whether the numbers the tool produces can be trusted. That is the evidence the 40% "solution construction" and the 30% "methods" sections are marked on. It also runs the six-stage siting framework from your literature thesis (Chapter 5) on real candidates. It closes two of the gaps your Chapter 7.3 names: AHP weights tested against data-driven weights, and a hazard layer inside a canal-corridor score.

| Step | Script | Question it answers | Statistics and feature-engineering topics |
|---|---|---|---|
| 0 | `test_s4_stats.py` | Is every statistic coded correctly? | Checks each one against a known answer |
| 1 | `s4_1_features.py` | Which engineered features matter, and do any repeat each other? | Cliff's delta, Mann-Whitney U, Benjamini-Hochberg FDR, a cluster-level Wilcoxon test, Spearman correlation, VIF, group ablation, correlation pruning, circular and log encoding, partial dependence |
| 2 | `s4_2_model_eval.py` | How good is the canal model, with uncertainty? | Out-of-fold predictions, cluster bootstrap 95% CIs, paired model differences, F1 threshold tuned without the test fold, precision, recall, MCC, Brier score, calibration, spatial correlogram |
| 3 | `s4_3_route_stats.py` | H1: does the learned cost beat the slope cost? | Paired Wilcoxon signed-rank test, Hodges-Lehmann estimate, rank-biserial effect size, equivalence test (TOST), Wilson intervals |
| 4 | `s4_4_dem_sensitivity.py` | Do results change with the DEM (Copernicus or SRTM)? | Bland-Altman limits of agreement, RMSE, robust NMAD, gross-error screen, Lin's CCC, Kendall's tau |
| 5 | `s4_5_siting_framework.py` | Which schemes should a palika survey first, and how stable is that list? | Staged exclusion screen, min-max scaling, AHP with a consistency ratio, entropy weights, Monte Carlo with Dirichlet, log-normal and normal draws, rank intervals |

All outputs go to `outputs/sprint4/`. Every table is a CSV. `siting_shortlist.gpkg` opens in QGIS.

## How to run it on your laptop

You need the `prototype/` folder with its `data/` subfolder (DEM tiles, `samples.parquet`) and the earlier outputs. Copy the whole project `prototype/` folder plus `data/local_level/`, keeping the folder layout.

```bash
# once: one environment for sprints 1-4 (Anaconda or Miniconda installed first)
conda env create -f prototype/environment.yml
conda activate mhp

# every time
cd prototype/sprint4
python test_s4_stats.py       # prints "ALL STATISTICS CHECKS PASSED"
python run_sprint4.py         # all steps, about 10 minutes; step 4 downloads ~60 MB once
python run_sprint4.py 3 5     # or just some steps
```

On Windows, run these in the "Anaconda Prompt". If `conda env create` is slow, use `conda install -n base conda-libmamba-solver` and then `conda config --set solver libmamba`. Steps 1 and 2 take 2 to 3 minutes each on a 4-core laptop. Close other programs if memory is short.

## What the run found (run here on 27 Oct 2026)

These are the real outputs of the code as it stands. Re-run on your laptop and quote your own numbers.

**Feature engineering (step 1).**
- At the cell level all 17 features "differ significantly". At the cluster level only 12 of 17 do. The cluster count is the honest one: 22,516 cells from 36 places are not 22,516 independent observations.
- The strongest features are height above the nearest stream (Cliff's delta -0.55, large) and distance to stream (-0.53, large). Canals sit low on the hillside, near water.
- Three pairs carry nearly the same information: slope and roughness (rho 0.99), curvature and TPI-150 (0.97), distance to stream and HAND (0.80). Dropping one of each pair changed the AUC by only -0.007. The land-cover fractions have high VIF because they add up to about 1, so they are compositional data.
- Ablation: the hydrology features alone give AUC 0.80, almost the full model's 0.81. Removing them costs the most (-0.045). Terrain shape alone gives 0.75, land cover alone 0.66 and slope alone 0.67.
- Encoding aspect as eastness and northness, and taking log10 of catchment area, changed almost nothing for either model (0.785 vs 0.786). The textbook reason to encode (a linear model can't use 359° ≈ 1°) is real, but aspect carries little signal here. That is an honest, reportable result.

**Model evaluation (step 2).**
- AUC with 95% cluster-bootstrap CIs: slope-only logistic 0.64 [0.60, 0.69], all-feature logistic 0.77 [0.72, 0.83], Random Forest 0.80 [0.76, 0.85].
- The RF beats slope-only clearly (+0.16 [0.11, 0.22]). Its AUC gain over the all-feature logistic is small and not significant (+0.03 [-0.003, 0.048], p = 0.07), but its average-precision gain is (+0.08 [0.04, 0.12]).
- With the threshold chosen without the test fold, the RF gives F1 0.56, recall 0.81, precision 0.43 and MCC 0.40. Its Brier score of 0.147 beats the base rate's 0.188.
- Spatial correlogram: residual correlation is 0.80 within 250 m, 0.06 at 1 to 2 km, and about 0 beyond 2 km. Sprint 2's clusters are at least 4 km apart, so the spatial CV blocks are big enough. That is direct evidence for Roberts et al. (2017).

**H1, the route test (step 3).** The learned cost and the slope cost are **practically equivalent**:
- mean offset difference -0.8 m, 95% CI [-2.6, +1.1], Wilcoxon p = 0.29
- coverage difference +0.013 [0.000, 0.028]
- both 90% intervals sit inside the ±5 m and ±5-point margins

Both beat a straight line by about 27 m (p < 0.001). Write H1 as "not supported, and equivalence shown", not as "failed". The model ranks canal terrain well (step 2), but the gravity rule already forces the route onto the contour. So the cost can only choose between a few nearly identical paths. That is a finding about how the method is designed, and it links to Brock et al. (2020): at 30 m, the DEM limits the result more than the model does.

**DEM sensitivity (step 4).**
- Along 5,309 canal cells, Copernicus is on average 5.5 m lower than SRTM. The limits of agreement are -17 to +6 m, after removing 2.3% gross errors (SRTM voids in Chum Nubri, one worth 690 m of "head").
- The spread grows with slope: NMAD is 3 m below 15° and 12 m above 45° (Spearman 0.35).
- Head per scheme agrees well overall (CCC 0.97, kW ranking tau 0.83, only 2 schemes cross the 100 kW line). But each scheme's head carries about ±6.6 m of error per DEM.
- The ground under a canal wobbles by about 4 m around a straight line, against a design drop of 0.2 m per cell. That number puts the "corridors, not alignments" argument in figures.

**Siting framework (step 5).**
- Of 330 candidates, 235 pass the six screens. The head screen is the one that uses statistics: head must be at least 1.96 × the DEM error (13 m). It removed 32 schemes.
- The example AHP matrix is consistent (CR 0.003). The entropy weights put 64% on irrigable land, because most schemes have 0 ha, and entropy rewards variation, not importance. That is a known weakness of entropy weighting and a good point for your discussion.
- AHP and entropy share only 12 of the top 20 (tau 0.48). The choice of weights matters, which is your gap 1 in action.
- In the Monte Carlo, 18 of the AHP top 20 stay in the top 20 in at least half the runs, but only 2 stay in 90% of runs. Large schemes on steep ground (for example Sulikot #316) swing widely. Report the shortlist with its probabilities, not as a fixed list.

## Decisions that are yours (justify each in Chapter 3)

- `PAIRWISE` in `s4_5_siting_framework.py` is an **example** so the code runs. Replace it with your own judgements, each backed by a source from your literature review, and keep CR below 0.10.
- `MARGIN` in `s4_3_route_stats.py` (5 m, 5 points) is the smallest difference a palika engineer would care about.
- `Q_LOG_SD` (35% flow uncertainty) is an assumption until real flow data or the manual's method replaces the placeholder flow.
- `MAX_CANAL_SLOPE` (35°) is a landslide **proxy**. The real landslide inventory (Roback et al. 2018) would be better. It could not be downloaded here.
- The grid-distance economic screen (Stage 1 of your framework) is logged as **not applied**, because there is no grid-line data. Say so in your limitations.

## Where each output goes in the thesis

| Output | Chapter |
|---|---|
| `feature_tests.csv`, `feature_correlation.png`, `feature_vif.csv`, `feature_ablation.csv`, `feature_encoding.csv`, `partial_dependence.png` | 5.4 Feature engineering |
| `model_ci.csv`, `model_differences.csv`, `classification_report.csv`, `model_curves.png` | 6 Results (F1, AUC with CIs) |
| `residual_correlogram.csv` | 3 Validation (why spatial CV and how big the blocks are) |
| `route_tests.csv`, `route_differences.png`, `route_feasibility.csv` | 6.1 RQ1 and the H1 verdict |
| `dem_agreement*.csv`, `dem_bland_altman.png`, `dem_summary.json` | 6 DEM sensitivity; 3.5 limitations; ethics (over-trust) |
| `siting_*.csv`, `siting_framework.png`, `siting_shortlist.gpkg` | 5 Solution construction; 6 Findings; 7 normative claim |
| `test_s4_stats.py` | 5 "every statistic was verified against a known answer" |

## Questions to prepare for the viva

1. *Why test at the cluster level when you have 22,000 cells?* Nearby cells share terrain (the correlogram shows correlation up to about 2 km). Treating them as independent makes p-values far too small.
2. *Why Cliff's delta and not a t-test?* The features are skewed (distance, catchment area) and bounded (land-cover fractions). A rank-based effect size makes no assumption of normality.
3. *What does a VIF of 46 for slope mean?* 98% of slope's variance is predictable from the other features, mostly roughness. It doesn't hurt the RF's predictions, but it splits permutation importance between the twins. So read importance by feature group.
4. *Your RF and logistic regression AUCs overlap. Is the RF worth it?* The paired bootstrap shows a clear gain in average precision but not in AUC. The RF is better at the top of the ranking, which is where a cost surface matters.
5. *H1 was not supported. Is the ML useless?* No. The equivalence test shows the routes are the same within 5 m, because the gravity constraint dominates. The ML adds value as a suitability map and an explanation (partial dependence), not as a route changer at 30 m.
6. *Why the Bland-Altman analysis and not just a correlation?* Two DEMs can correlate at 0.99 and still disagree by 10 m everywhere. Limits of agreement show the error in metres, which is what a canal designer needs.
7. *Why remove "gross errors"?* SRTM has voids in steep Himalayan terrain. Robust statistics (NMAD) and a 5-NMAD screen follow Höhle and Höhle (2009). The count is reported, not hidden.
8. *Why AHP and entropy?* AHP turns expert knowledge into weights and checks that the judgements agree with each other (CR). Entropy weights come from the data alone. Where they disagree, the criterion is uncertain, so it goes into the Monte Carlo, as your literature thesis recommends.
9. *What does P(shortlist) = 0.28 mean?* In 28% of the plausible combinations of weights, flow and head, that scheme makes the top 20. The ranking is fragile, so it needs a field visit before any money is spent.
10. *What would change your conclusions?* Real dry-season flow (DHM or the AEPC method), a landslide inventory layer, and a finer DEM.
