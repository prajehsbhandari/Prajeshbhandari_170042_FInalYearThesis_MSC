"""
AEPC design rules from the Micro-hydropower Design Aids Manual (Chitrakar, SHPP/GTZ & AEPC-MGSP, 2004).

Every function here is one formula or one rule from the manual, with the page it comes from.
test_aepc.py checks each function against the manual's own worked examples, so you can say in
Chapter 5: "every design rule was verified against the worked examples in the AEPC manual".

  Hydrology (manual ch. 3)
    mip_monthly(q_measured, month, day, region)   12 mean monthly flows from ONE dry-season measurement
    design_flow(monthly)                          AEPC design flow: <= 85% of the 11-month flow
    hydest_floods(a3000_km2)                      2, 20 and 100-year floods (WECS/DHM 1990)
  Canal (manual ch. 5)
    canal_check(q, b, d, slope, n)                capacity, velocity, critical velocity, freeboard
    canal_optimum(q, slope, n)                    smallest efficient rectangular canal for q and slope
  Penstock (manual ch. 7)
    penstock_trial_d(q)                           trial diameter D = 41 x Q^0.38 (mm, Q in l/s)
    pipe_headloss(q, d, length, ...)              Darcy-Weisbach friction + fitting losses
    penstock_size(q, gross_head, length)          trial D, then the next standard size until loss <= 10%


Quick use for a field measurement (from the prototype/ folder):
    python sprint5/aepc.py --flow 80 --date 03-23 --region 3 --a3000 1.5
"""
import argparse
import math

G = 9.81
NU = 1.14e-6          # m2/s, kinematic viscosity of water at about 15 deg C (gives the manual's Re)

# ---- Hydrology ---------------------------------------------------------------------------------
# Table 3.1 (manual p. 16): MIP non-dimensional monthly coefficients, April = 1, for regions 1-7.
MIP_COEFF = {
    1: [2.40, 1.80, 1.30, 1.00, 2.60, 6.00, 14.50, 25.00, 16.50, 8.00, 4.10, 3.10],
    2: [2.24, 1.70, 1.33, 1.00, 1.21, 7.27, 18.18, 27.27, 20.91, 9.09, 3.94, 3.03],
    3: [2.71, 1.88, 1.38, 1.00, 1.88, 3.13, 13.54, 25.00, 20.83, 10.42, 5.00, 3.75],
    4: [2.59, 1.88, 1.38, 1.00, 2.19, 3.75, 6.89, 27.27, 20.91, 6.89, 5.00, 3.44],
    5: [2.42, 1.82, 1.36, 1.00, 0.91, 2.73, 11.21, 13.94, 10.00, 6.52, 4.55, 3.33],
    6: [2.03, 1.62, 1.27, 1.00, 2.57, 6.08, 24.32, 33.78, 27.03, 6.08, 3.38, 2.57],
    7: [3.30, 2.20, 1.40, 1.00, 3.50, 6.00, 14.00, 35.00, 24.00, 12.00, 7.50, 5.00],
}
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
DRY_MONTHS = {11, 12, 1, 2, 3, 4, 5}   # AEPC rule 1: measure between November and May


def mip_coeff_on_date(month, day, region):
    """Coefficient on the measurement date. The table gives it for the 15th of each month;
    between two 15ths it is interpolated in a straight line (30-day months, manual p. 17 and 20).
    Example: 23 March, region 3 -> 1.38 + (1.00 - 1.38) x (23 - 15) / 30 = 1.2787."""
    k = MIP_COEFF[region]
    t = (month - 1) * 30 + (day - 15)          # days after 15 January
    m0 = math.floor(t / 30)                    # the mid-month on or before the date
    frac = (t - 30 * m0) / 30
    k0, k1 = k[m0 % 12], k[(m0 + 1) % 12]
    return k0 + (k1 - k0) * frac


def mip_monthly(q_measured, month, day, region):
    """MIP method (manual p. 16-21). One flow measured in the dry season -> 12 mean monthly flows.
    Q_April = Q_measured / coefficient on the measurement date, then Q_month = Q_April x C_month.
    Units are whatever you give (l/s in, l/s out)."""
    if region not in MIP_COEFF:
        raise ValueError("MIP region must be 1 to 7 (see the region map, manual Figure 3.3)")
    q_april = q_measured / mip_coeff_on_date(month, day, region)
    return [q_april * c for c in MIP_COEFF[region]]


def exceedance_months(monthly, q):
    """How many months of the year the river flow is at least q (the manual counts whole months).
    Pass the flow the scheme needs at the intake (flow_budget()['q_required']), as the manual does."""
    return sum(m >= q - 1e-9 for m in monthly)


def design_flow(monthly, share=0.85):
    """AEPC rule 4 (manual p. 20): the design flow must be available 11 months a year, and may be at
    most 85% of the 11-month exceedance flow. With 12 monthly values, the flow that is equalled or
    exceeded in 11 months is the second-lowest month. Returns (q11, q_design)."""
    q11 = sorted(monthly)[1]
    return q11, share * q11


def flow_budget(q_design, q_min_month, losses=0.05, release=0.05):
    """Manual p. 21-22: water the intake must take from the river for a given turbine flow.
    Q_diverted = Q_turbine / (1 - losses); Q_release = lowest monthly flow x release share."""
    q_div = q_design / (1 - losses)
    q_rel = q_min_month * release
    return dict(q_turbine=q_design, q_diverted=q_div, q_losses=q_div - q_design,
                q_release=q_rel, q_required=q_div + q_rel)


# Hydest floods (WECS/DHM 1990, manual p. 18-21). A = catchment area below 3000 m, km2.
def hydest_floods(a3000_km2):
    """Daily and instantaneous floods for 2, 20 and 100 years, m3/s.
    The 20-year flood uses the log-normal step: ln Q_T = ln Q2 + S x sigma,
    sigma = ln(Q100 / Q2) / 2.326, S = 1.645 for 20 years (Table 3.2)."""
    a = a3000_km2 + 1.0
    q2d, q2i = 0.8154 * a ** 0.9527, 1.8767 * a ** 0.8783
    q100d, q100i = 4.144 * a ** 0.8448, 14.630 * a ** 0.7343

    def q_t(q2, q100, s):
        return math.exp(math.log(q2) + s * math.log(q100 / q2) / 2.326)
    return dict(q2_daily=q2d, q2_inst=q2i, q20_daily=q_t(q2d, q100d, 1.645),
                q20_inst=q_t(q2i, q100i, 1.645), q100_daily=q100d, q100_inst=q100i)


# ---- Canal (manual ch. 5) ----------------------------------------------------------------------
N_STONE_MASONRY = 0.020     # Manning's n, stone masonry (manual p. 7 and the canal example)
V_MIN = 0.3                 # m/s self-cleaning velocity (rule 5.2.1 b)
V_MAX = {"unlined": 0.6, "stone masonry": 2.0, "concrete": 3.0}   # erosion-free upper limits, p. 34-35
Q_UNLINED_MAX = 0.030       # m3/s: unlined canals only in stable ground and Q <= 30 l/s (rule c)


def canal_check(q, b, d, slope, n=N_STONE_MASONRY):
    """Check a rectangular canal of width b and water depth d (m) at bed slope `slope` (manual p. 35-36).
    Manning: Q = A r^(2/3) S^0.5 / n.  Critical velocity Vc = sqrt(A g / T); the flow should stay
    below 80% of Vc so it does not turn supercritical. Freeboard = min(0.3, 0.5 d)."""
    area, top, perim = b * d, b, b + 2 * d
    r = area / perim
    v = q / area
    vc = math.sqrt(area * G / top)
    return dict(capacity=area * r ** (2 / 3) * slope ** 0.5 / n, velocity=v, v_critical=vc,
                subcritical_ok=v < 0.8 * vc, freeboard=min(0.3, 0.5 * d), hyd_radius=r,
                d_sediment_mm=11000 * r * slope)


def canal_optimum_for_velocity(q, v):
    """The manual's 'optimum canal' (p. 36-37) for a chosen velocity: A = Q / v, r = 0.35 sqrt(A),
    depth = 2r, width = 4r."""
    area = q / v
    r = 0.35 * math.sqrt(area)
    return dict(area=area, hyd_radius=r, depth=2 * r, width=4 * r,
                v_critical=math.sqrt(area * G / (4 * r)))


def normal_depth(q, b, slope, n=N_STONE_MASONRY):
    """Water depth at which a rectangular canal of width b carries q (Manning, solved by bisection)."""
    lo, hi = 1e-4, 10.0
    for _ in range(60):
        d = (lo + hi) / 2
        a, r = b * d, b * d / (b + 2 * d)
        if a * r ** (2 / 3) * slope ** 0.5 / n < q:
            lo = d
        else:
            hi = d
    return (lo + hi) / 2


def canal_optimum(q, slope, n=N_STONE_MASONRY, capacity_factor=1.15):
    """Smallest efficient rectangular canal (width = 2 x depth, so r = depth / 2) that carries
    capacity_factor x q at this slope (rule 5.2.1 a: carry 110-120% of the design flow).
    From Manning with A = 2 d^2 and r = d / 2:  d = (Qc n 2^(2/3) / (2 S^0.5))^(3/8)."""
    qc = capacity_factor * q
    d = (qc * n * 2 ** (2 / 3) / (2 * slope ** 0.5)) ** 0.375
    b = 2 * d
    chk = canal_check(q, b, normal_depth(q, b, slope, n), slope, n)   # water depth at the design flow
    # Sized as a lined stone-masonry canal (the manual's example). An earth canal would also be
    # allowed for small flows in stable ground (rule c), which is reported, not assumed.
    chk.update(width=b, depth_full=d, water_depth=normal_depth(q, b, slope, n),
               unlined_allowed=q <= Q_UNLINED_MAX,
               velocity_ok=V_MIN <= chk["velocity"] <= V_MAX["stone masonry"])
    return chk


# ---- Penstock (manual ch. 7) -------------------------------------------------------------------
K_PIPE_STEEL = 0.06         # mm roughness ks used in the manual's penstock example
K_FITTINGS = 2.8            # sum of entrance, bend and valve loss coefficients (Gothi example: 2.82)
STD_DIAMETERS_MM = [100, 125, 150, 200, 250, 300, 350, 400, 450, 500, 550, 600, 700, 800, 900, 1000,
                    1100, 1200]


def penstock_trial_d(q_ls):
    """Rule 7.2.4: recommended initial trial internal diameter D = 41 x Q^0.38 mm, Q in l/s."""
    return 41 * q_ls ** 0.38


def friction_factor(re, rel_rough):
    """Colebrook-White, solved by iteration (the manual uses the ESHA Layman's Guidebook iteration)."""
    if re < 2000:
        return 64 / re
    f = 0.02
    for _ in range(50):
        f = (-2 * math.log10(rel_rough / 3.7 + 2.51 / (re * math.sqrt(f)))) ** -2
    return f


def pipe_headloss(q, d, length, ks_mm=K_PIPE_STEEL, k_fittings=K_FITTINGS):
    """Darcy-Weisbach friction loss plus fitting losses (manual p. 39-41 and 52-53), all in metres.
    q in m3/s, d in m."""
    area = math.pi * d * d / 4
    v = q / area
    re = d * v / NU
    f = friction_factor(re, ks_mm / 1000 / d)
    hf = f * length / d * v * v / (2 * G)
    hfit = k_fittings * v * v / (2 * G)
    return dict(velocity=v, reynolds=re, f=f, h_friction=hf, h_fittings=hfit, h_total=hf + hfit)


def penstock_size(q, gross_head, length, max_loss=0.10, **kw):
    """Rule 7.2.5: total penstock head loss <= 10% of the gross head. Start at the next standard
    size above the trial diameter and step up until the rule is met."""
    trial = penstock_trial_d(q * 1000)
    sizes = [s for s in STD_DIAMETERS_MM if s >= trial] or [STD_DIAMETERS_MM[-1]]
    trial_loss = pipe_headloss(q, sizes[0] / 1000, length, **kw)
    for s in sizes:
        hl = pipe_headloss(q, s / 1000, length, **kw)
        if hl["h_total"] <= max_loss * gross_head:
            return dict(d_trial_mm=trial, d_first_std_mm=sizes[0],
                        loss_pct_first_std=100 * trial_loss["h_total"] / gross_head,
                        d_mm=s, loss_m=hl["h_total"], loss_pct=100 * hl["h_total"] / gross_head,
                        velocity=hl["velocity"], ok=True)
    return dict(d_trial_mm=trial, d_first_std_mm=sizes[0],
                loss_pct_first_std=100 * trial_loss["h_total"] / gross_head, d_mm=math.nan,
                loss_m=math.nan, loss_pct=math.nan, velocity=math.nan, ok=False)


def power_kw(q_m3s, head_m, eff=0.5):
    """AEPC rule of thumb used throughout the project: P = 9.81 x Q x H x 0.5."""
    return G * q_m3s * head_m * eff


# ---- Command line: hydrology for one field measurement -----------------------------------------
def main():
    p = argparse.ArgumentParser(description="MIP monthly flows, AEPC design flow and Hydest floods "
                                "for one dry-season flow measurement")
    p.add_argument("--flow", type=float, required=True, help="measured flow, l/s")
    p.add_argument("--date", required=True, help="measurement date as MM-DD, e.g. 03-23")
    p.add_argument("--region", type=int, required=True, help="MIP region 1-7 (manual Figure 3.3)")
    p.add_argument("--a3000", type=float, help="catchment area below 3000 m, km2 (for floods)")
    p.add_argument("--losses", type=float, default=0.05, help="evaporation/flushing/seepage share")
    p.add_argument("--release", type=float, default=0.05, help="environmental release share")
    a = p.parse_args()
    month, day = (int(x) for x in a.date.split("-"))
    if month not in DRY_MONTHS:
        print("warning: AEPC asks for the measurement between November and May")
    m = mip_monthly(a.flow, month, day, a.region)
    q11, qd = design_flow(m)
    print(f"MIP region {a.region}, {a.flow:g} l/s measured on {MONTHS[month - 1]} {day}")
    for name, q in zip(MONTHS, m):
        print(f"  {name}  {q:9.2f} l/s")
    print(f"  annual mean {sum(m) / 12:.2f} l/s")
    b = flow_budget(qd, min(m), a.losses, a.release)
    print(f"11-month flow {q11:.2f} l/s -> AEPC design flow (85%) {qd:.3f} l/s; the river carries "
          f"the {b['q_required']:.2f} l/s it needs in {exceedance_months(m, b['q_required'])} months")
    print("  " + ", ".join(f"{k} {v:.3f}" for k, v in b.items()) + " (l/s)")
    if a.a3000 is not None:
        fl = hydest_floods(a.a3000)
        print("Hydest floods (m3/s): " + ", ".join(f"{k} {v:.3f}" for k, v in fl.items()))
        if qd > 100:
            print("design flow above 100 l/s: AEPC recommends a flood wall against the 20-year flood")


if __name__ == "__main__":
    main()
