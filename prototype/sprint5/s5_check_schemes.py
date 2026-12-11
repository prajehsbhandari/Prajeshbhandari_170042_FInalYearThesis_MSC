"""
Sprint 5: put every path-finder scheme through the AEPC design rules.

The path finder (pathfinder/find_paths.py) finds WHERE a scheme can go: source A, canal, reservoir B,
powerhouse C. This script asks whether each scheme would pass the AEPC rules a palika engineer
would apply next, using the formulas in aepc.py (each one tested against the manual in test_aepc.py):

  1. Flow     MIP monthly hydrograph -> design flow = 85% of the 11-month flow (not a flat 85%)
  2. Floods   Hydest 20-year flood from the catchment below 3000 m; flood wall if Qd > 100 l/s
  3. Canal    size a stone-masonry canal for the diverted flow at the route's slope; velocity
              between 0.3 and 2.0 m/s and below 80% of critical; freeboard
  4. Penstock trial diameter D = 41 Q^0.38, then the standard size that keeps loss <= 10%
  5. Size     micro-hydro is <= 100 kW

Run from the prototype/ folder (after a path-finder run):
  python sprint5/s5_check_schemes.py                                   # newest path-finder run
  python sprint5/s5_check_schemes.py --run outputs/pathfinder/Ajirkot_Siranchok --region 3
  python sprint5/s5_check_schemes.py --dry-date 03-01                  # placeholder = 1 March flow

Output: outputs/sprint5/<run name>/ aepc_schemes.csv, region_sensitivity.csv, aepc_checks.png,
        summary.json

"""
import argparse
import glob
import json
import os
import sys

import matplotlib
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import aepc  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# ---- your decisions (justify each in Chapter 3) ------------------------------------------------
REGION = 3            # MIP region. CHECK Gorkha on the region map (manual Figure 3.3); the manual's
                      # own worked example from neighbouring Dhading is region 3. region_sensitivity.csv
                      # shows how much the answer moves if the region is different.
DRY_DATE = "04-15"    # date the placeholder dry-season flow stands for. 15 April is the driest point
                      # of every MIP region (coefficient 1.00), so the placeholder is read as the
                      # April mean flow. With a real measurement, give its real date.
LOSSES, RELEASE = 0.05, 0.05     # manual example: 5% canal/flushing losses, 5% environmental release
MICRO_MAX_KW = 100.0

BLUE, ORANGE, GREY = "#2a78d6", "#eb6834", "#52514e"


def newest_run():
    runs = sorted(glob.glob(os.path.join(ROOT, "outputs", "pathfinder", "*", "schemes.csv")),
                  key=os.path.getmtime)
    if not runs:
        sys.exit("no path-finder run found: run pathfinder/find_paths.py first")
    return os.path.dirname(runs[-1])


def dry_flow(row, s):
    """The path finder stores the DESIGN flow q_ls. For automatic sources it is
    design_share x q_spec x catchment, so the dry-season flow is q_ls / design_share. A flow you
    typed for your own source is treated as a measured dry-season flow."""
    placeholder = s["design_share"] * s["q_spec"] * row.catch_km2
    # automatic sources always use the placeholder; your own source does unless you typed a flow
    # (the CSV rounds area and flow to 0.1, hence the small tolerance)
    if row.source == "auto" or abs(row.q_ls - placeholder) <= 0.3 + 0.01 * placeholder:
        return row.q_ls / s["design_share"], "placeholder (q_spec x area)"
    return row.q_ls, "your measured flow"


def check_scheme(row, s, region, month, day):
    q_dry, basis = dry_flow(row, s)
    m = aepc.mip_monthly(q_dry, month, day, region)
    q11, qd = aepc.design_flow(m)                       # l/s
    bud = aepc.flow_budget(qd, min(m), LOSSES, RELEASE)
    out = dict(scheme_id=row.scheme_id, flow_basis=basis, q_dry_ls=q_dry, q_min_month_ls=min(m),
               q11_ls=q11, qd_aepc_ls=qd, q_diverted_ls=bud["q_diverted"],
               months_available=aepc.exceedance_months(m, bud["q_required"]),
               kw_pathfinder=row.kw, kw_aepc=aepc.power_kw(qd / 1000, row.head_m))
    a3000 = getattr(row, "catch3000_km2", np.nan)
    if pd.isna(a3000):                                  # runs made before sprint 5
        a3000 = row.catch_km2
    fl = aepc.hydest_floods(a3000)
    out.update(a3000_km2=a3000, q20_inst_m3s=fl["q20_inst"], flood_wall_needed=qd > 100)

    if row.canal_m > 0:
        c = aepc.canal_optimum(bud["q_diverted"] / 1000, s["slope"])
        out.update(canal_width_m=c["width"], canal_depth_m=c["depth_full"] + c["freeboard"],
                   canal_velocity=c["velocity"], canal_velocity_ok=c["velocity_ok"],
                   canal_subcritical_ok=c["subcritical_ok"], canal_unlined_allowed=c["unlined_allowed"])
        canal_ok = c["velocity_ok"] and c["subcritical_ok"]
    else:
        canal_ok = True
    p = aepc.penstock_size(qd / 1000, row.head_m, row.penstock_m)
    out.update(penstock_d_trial_mm=p["d_trial_mm"], penstock_loss_pct_trial=p["loss_pct_first_std"],
               penstock_d_mm=p["d_mm"], penstock_loss_pct=p["loss_pct"], penstock_velocity=p["velocity"],
               penstock_ok=p["ok"])
    out["micro"] = out["kw_aepc"] <= MICRO_MAX_KW
    out["aepc_pass"] = bool(out["months_available"] >= 11 and canal_ok and p["ok"])
    out["monthly"] = m
    return out


def figure(df, best, out_png, region):
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
    # (a) MIP hydrograph of the best scheme
    m = best["monthly"]
    x = np.arange(12)
    ax[0].bar(x, m, color=BLUE, width=0.7)
    ax[0].axhline(best["q11_ls"], color=GREY, lw=1, ls="--", label="11-month flow")
    ax[0].axhline(best["qd_aepc_ls"], color=ORANGE, lw=2, label="AEPC design flow (85% of it)")
    ax[0].legend(frameon=False, fontsize=8, loc="upper left")
    ax[0].set(xticks=x, xticklabels=[s[0] for s in aepc.MONTHS], ylabel="mean monthly flow (l/s)",
              title=f"(a) MIP hydrograph, scheme {best['scheme_id']} (region {region})")
    # (b) kW before and after the AEPC design flow
    lim = max(df.kw_pathfinder.max(), df.kw_aepc.max()) * 1.05
    ax[1].plot([0, lim], [0, lim], color=GREY, lw=1)
    ax[1].axhline(MICRO_MAX_KW, color=GREY, lw=0.8, ls=":")
    ax[1].text(lim, MICRO_MAX_KW, "micro-hydro limit 100 kW", ha="right", va="bottom", fontsize=8,
               color=GREY)
    ax[1].scatter(df.kw_pathfinder, df.kw_aepc, s=36, color=BLUE, edgecolor="white", lw=1)
    ax[1].set(xlim=(0, lim), ylim=(0, lim), xlabel="kW, path finder (flat 85% of dry flow)",
              ylabel="kW, AEPC design flow (MIP)", title="(b) Power with the AEPC flow rule")
    # (c) penstock loss with the first standard size above 41 Q^0.38
    ok = df.penstock_loss_pct_trial <= 10
    ax[2].scatter(df.penstock_loss_pct_trial[ok], df.index[ok].map(lambda i: df.kw_aepc[i]), s=36,
                  color=BLUE, edgecolor="white", lw=1, label="trial size is enough")
    ax[2].scatter(df.penstock_loss_pct_trial[~ok], df.index[~ok].map(lambda i: df.kw_aepc[i]), s=36,
                  color=ORANGE, edgecolor="white", lw=1, label="needs a bigger pipe")
    ax[2].axvline(10, color=GREY, lw=1, ls="--")
    ax[2].set(xlabel="penstock head loss with trial diameter (% of gross head)", ylabel="kW, AEPC",
              title="(c) Penstock: 10% head-loss rule")
    ax[2].legend(frameon=False, fontsize=8)
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
        a.grid(axis="y", color="#e6e5e1", lw=0.6)
        a.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(out_png, dpi=160)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    p.add_argument("--run", help="path-finder output folder (default: the newest run)")
    p.add_argument("--region", type=int, default=REGION, help="MIP region 1-7")
    p.add_argument("--dry-date", default=DRY_DATE, help="MM-DD the dry-season flow refers to")
    a = p.parse_args()
    run = os.path.abspath(a.run) if a.run else newest_run()
    s = json.load(open(os.path.join(run, "settings.json")))
    df = pd.read_csv(os.path.join(run, "schemes.csv"))
    df = df[df.feasible].reset_index(drop=True)
    if "catch3000_km2" not in df:
        print("note: this run has no catch3000_km2 column (made before sprint 5); floods use the "
              "whole catchment, which overestimates them. Re-run the path finder to fix this.")
    month, day = (int(x) for x in a.dry_date.split("-"))
    name = os.path.basename(run.rstrip("/"))
    out = os.path.join(ROOT, "outputs", "sprint5", name)
    os.makedirs(out, exist_ok=True)

    res = [check_scheme(r, s, a.region, month, day) for r in df.itertuples()]
    best = max(res, key=lambda r: r["kw_aepc"])
    table = pd.DataFrame([{k: v for k, v in r.items() if k != "monthly"} for r in res])
    keep = ["scheme_id", "a_palika", "c_palika", "catch_km2", "canal_m", "head_m", "penstock_m"]
    table = df[keep].merge(table, on="scheme_id").sort_values("kw_aepc", ascending=False)
    table.round(3).to_csv(os.path.join(out, "aepc_schemes.csv"), index=False)

    sens = []
    for reg in range(1, 8):
        rr = [check_scheme(r, s, reg, month, day) for r in df.itertuples()]
        sens.append(dict(region=reg, total_kw=sum(x["kw_aepc"] for x in rr),
                         design_flow_vs_pathfinder=np.mean([x["qd_aepc_ls"] / r.q_ls
                                                            for x, r in zip(rr, df.itertuples())]),
                         schemes_over_100kw=sum(not x["micro"] for x in rr),
                         schemes_passing=sum(x["aepc_pass"] for x in rr)))
    pd.DataFrame(sens).round(3).to_csv(os.path.join(out, "region_sensitivity.csv"), index=False)
    figure(table.set_index(pd.RangeIndex(len(table))), best, os.path.join(out, "aepc_checks.png"), a.region)

    summ = dict(run=name, region=a.region, dry_date=a.dry_date, schemes=len(table),
                pass_all=int(table.aepc_pass.sum()),
                canal_velocity_fail=int((~table.canal_velocity_ok.fillna(True).astype(bool)).sum()),
                canal_supercritical=int((~table.canal_subcritical_ok.fillna(True).astype(bool)).sum()),
                penstock_trial_too_small=int((table.penstock_loss_pct_trial > 10).sum()),
                flood_wall_needed=int(table.flood_wall_needed.sum()),
                total_kw_pathfinder=round(float(table.kw_pathfinder.sum()), 1),
                total_kw_aepc=round(float(table.kw_aepc.sum()), 1),
                micro_schemes=int(table.micro.sum()))
    json.dump(summ, open(os.path.join(out, "summary.json"), "w"), indent=2)
    print(json.dumps(summ, indent=2))
    cols = ["scheme_id", "a_palika", "head_m", "qd_aepc_ls", "kw_pathfinder", "kw_aepc", "canal_width_m",
            "canal_velocity", "penstock_d_mm", "penstock_loss_pct", "q20_inst_m3s", "aepc_pass"]
    print(table[cols].head(10).round(2).to_string(index=False))
    print(pd.DataFrame(sens).round(2).to_string(index=False))
    print(f"saved to {out}")


if __name__ == "__main__":
    main()
