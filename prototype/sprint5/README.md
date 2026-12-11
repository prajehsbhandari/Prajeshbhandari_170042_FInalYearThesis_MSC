# Sprint 5: would the schemes pass the AEPC design rules?


## Why this sprint

The path finder shows **where** a scheme can go (A → canal → B → penstock → C). A palika engineer would next ask whether it meets the AEPC rules. Until now, three of the prototype's "not done yet" gaps were open:

1. The design flow was a flat 85% of a placeholder dry flow. The AEPC rule says something else: **85% of the flow available 11 months a year**, from the MIP method.
2. There was no flood estimate.
3. Nobody had checked the canal or the penstock against the AEPC rules (velocity, freeboard, D = 41·Q^0.38, head loss ≤ 10%).

Sprint 5 closes these gaps using the formulas in the **AEPC Design Aids Manual (Chitrakar 2004)**. Every formula is tested against the manual's own worked examples.

## Files

| File | What it does |
|---|---|
| `aepc.py` | The rules: MIP monthly flows, design flow, flow budget, Hydest floods, canal check and sizing, penstock diameter and head loss. Each function names its manual page. |
| `test_aepc.py` | Checks every function against the manual's worked examples (Chhyota MHP, Gothi MHP, the canal and pipe examples). |
| `s5_check_schemes.py` | Puts every scheme from a path-finder run through the rules and writes tables and a figure. |

The path finder also gained one new column, `catch3000_km2`. It holds the catchment area below 3000 m, which the Hydest flood formulas need, and it costs one extra flow-accumulation pass. Nothing else in the path finder changed.

## How to run it

From the `prototype/` folder, with the `mhp` environment active:

```bash
python sprint5/test_aepc.py                    # prints "ALL AEPC CHECKS PASSED"
python pathfinder/find_paths.py --palika Siranchok Ajirkot      # re-run so the new column exists
python sprint5/s5_check_schemes.py             # checks the newest path-finder run
python sprint5/s5_check_schemes.py --region 3 --dry-date 04-15  # set your own choices
```

**For your own field measurement**, for example a flow you measured with a bucket or by salt dilution:

```bash
python sprint5/aepc.py --flow 80 --date 03-23 --region 3 --a3000 1.5
```

This prints the 12 monthly flows, the AEPC design flow, the number of months it is available, and the floods. It reproduces the manual's Chhyota example exactly.

Outputs go to `outputs/sprint5/<run name>/`:

- `aepc_schemes.csv`: one row per scheme with every check
- `region_sensitivity.csv`: the same run for MIP regions 1 to 7
- `aepc_checks.png`: the figure
- `summary.json`

## How each rule works (in plain words)

**MIP flow (manual ch. 3).** Rivers in a region rise and fall in the same pattern through the year. The MIP table gives that pattern as multiples of the April flow. One dry-season measurement therefore gives all 12 months: divide the measurement by the coefficient on its date to get April, then multiply April by each month's coefficient. If the date is not the 15th, the coefficient is interpolated.

**Design flow.** AEPC wants the turbine flow available at least 11 months a year. With 12 monthly values, that is the second-lowest month. The design flow is then at most 85% of it. The intake must also take extra water for losses (5%) and leave some in the river (5%). The manual counts the months in which the river carries that total.

**Floods (Hydest).** Floods come from rain, and rain above about 3000 m falls mostly as snow. So the formulas use only the catchment area below 3000 m. AEPC asks for a flood wall when the design flow is above 100 l/s.

**Canal (manual ch. 5).** The code sizes a stone-masonry rectangular canal (width = 2 × depth) to carry 115% of the diverted flow at the route's slope (1:150), using Manning's equation. It then checks three things: the velocity is between 0.3 m/s (self-cleaning) and 2 m/s (no erosion), the flow stays below 80% of critical velocity, and the freeboard is min(0.3 m, half the depth).

**Penstock (manual ch. 7).** The trial diameter is D = 41·Q^0.38 mm. The head loss is friction (Darcy-Weisbach with Colebrook) plus fittings. If the loss is above 10% of the gross head, the code steps up to the next standard size.

## What it found (run here on 19 Nov 2026: Siranchok + Ajirkot, 45 feasible schemes)

- **All 45 schemes pass the canal and penstock rules.** At a 1:150 slope the canals run at 0.7 to 1.3 m/s, and the trial penstock diameter keeps the loss between 1% and 8%. That makes sense: with 100 to 440 m of head, a 10% loss allowance is generous. *Thesis point:* at this planning stage the hydraulic rules don't decide whether a scheme is feasible. Head and flow do.
- **The AEPC flow rule raises the design flow by 38%** (region 3) compared with the path finder's flat 85%. The 11-month flow is the March flow, which is 1.38 × April. Total power rises from 3,015 kW to 4,160 kW. **This depends on reading the 5 l/s/km² placeholder as the April (driest) flow.** It is still a placeholder, so treat the rise as an effect of the method, not as a real gain.
- **The MIP region matters.** Region 5 gives 3,015 kW and region 7 gives 4,220 kW (`region_sensitivity.csv`). In region 5, May is drier than April, so the 11-month flow there is the April flow itself. Check which region Gorkha is in on the manual's map (Figure 3.3) and set `REGION`.
- **11 schemes exceed 100 kW** under the AEPC flow rule, up from 8. These are mini-hydro, outside the micro-hydro subsidy rules.
- **9 schemes need a flood wall** (design flow above 100 l/s). The 20-year instantaneous flood is between 8 and 92 m³/s.
- **Two honest gaps in the manual itself.** (1) For a measurement on 1 April, Figure 3.5 and the written formula differ by about 1% (see `test_aepc.py`, check 2). (2) The manual's Q100 instantaneous value is rounded (28.669 against 28.672 here).

## Decisions that are yours (Chapter 3)

- `REGION`: look it up on the manual's MIP map. Don't keep 3 just because it is the default.
- `DRY_DATE`: what date the placeholder flow stands for. With a real measurement, use its date.
- `LOSSES`, `RELEASE`: 5% each, as in the manual's example.
- Canal: stone masonry, n = 0.020, 115% capacity. Penstock: roughness 0.06 mm, fitting losses K = 2.8, as in the manual's Gothi example.
- The penstock length is the straight line from B to C. A real alignment is longer, so the losses here are slightly low.

## Where it goes in the thesis

| Output | Chapter |
|---|---|
| `aepc.py` + `test_aepc.py` ("every rule verified against the AEPC manual's worked examples") | 5.7 Head, power and AEPC checks |
| `aepc_schemes.csv`, `aepc_checks.png` | 6 Results: RQ1 "meet AEPC design rules" |
| `region_sensitivity.csv` | 6 Sensitivity; 3.5 Limitations |
| The placeholder-flow caveat | 3.5 Limitations; 8 Ethics (over-trust) |

## Viva questions to prepare

1. *Why not just use 85% of the dry flow?* AEPC defines the design flow by 11-month availability. The MIP hydrograph is how you get that from a single measurement.
2. *Why only the catchment below 3000 m for floods?* Above that height, much of the precipitation falls as snow and doesn't run off as flood water straight away (WECS/DHM 1990).
3. *Everything passed the hydraulic checks. Is the check useless?* No. It shows the binding constraints are head and flow, not canal or pipe hydraulics, and it gives pipe and canal sizes for costing.
4. *What would change these numbers most?* A real dry-season measurement at each intake, and the correct MIP region.
