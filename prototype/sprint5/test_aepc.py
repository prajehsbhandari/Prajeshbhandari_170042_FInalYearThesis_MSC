"""
Checks every formula in aepc.py against the worked examples printed in the AEPC Design Aids Manual
(Chitrakar 2004). If the manual says 86.34 l/s, the code must give 86.34 l/s.

Run from the prototype/ folder:   python sprint5/test_aepc.py   -> "ALL AEPC CHECKS PASSED"
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import aepc  # noqa: E402

FAILS = []


def check(name, got, want, tol):
    ok = abs(got - want) <= tol
    print(f"  {'ok ' if ok else 'BAD'} {name}: got {got:.4f}, manual {want}")
    if not ok:
        FAILS.append(name)


print("1. MIP method, Chhyota MHP example (manual p. 20-23): 80 l/s on 23 March, region 3")
check("coefficient on 23 March", aepc.mip_coeff_on_date(3, 23, 3), 1.2787, 1e-4)
m = aepc.mip_monthly(80, 3, 23, 3)
for month, want in zip(aepc.MONTHS, [169.55, 117.62, 86.34, 62.57, 117.62, 195.83, 847.13, 1564.13,
                                     1303.23, 651.93, 312.83, 234.62]):
    check(f"Q {month}", m[aepc.MONTHS.index(month)], want, 0.02 * want / 100 + 0.02)
check("annual mean", sum(m) / 12, 471.950, 0.05)
q11, qd = aepc.design_flow(m)
check("AEPC design flow (85% of 11-month flow)", qd, 73.389, 0.002)
# The manual counts the months in which the river carries the flow the scheme NEEDS at the intake
# (turbine flow + losses + environmental release), not just the turbine flow.
b80 = aepc.flow_budget(80, min(m), 0.05, 0.05)
check("Q required for an 80 l/s turbine", b80["q_required"], 87.339, 0.002)
check("months an 80 l/s design is available", aepc.exceedance_months(m, b80["q_required"]), 10, 0)
b = aepc.flow_budget(qd, min(m), 0.05, 0.05)
check("months the AEPC design flow is available", aepc.exceedance_months(m, b["q_required"]), 11, 0)
check("Q diverted", b["q_diverted"], 77.252, 0.002)
check("Q losses", b["q_losses"], 3.863, 0.002)
check("Q release", b["q_release"], 3.128, 0.002)
check("Q required at river", b["q_required"], 80.380, 0.002)

print("2. Date interpolation (manual p. 17 and 20): 54 l/s measured, region 3")
# Figure 3.5 draws 1 April exactly half-way between 15 March and 15 April (coefficient 1.19,
# April flow 45.38 l/s). The written formula on p. 20 puts 1 April one day past half-way
# (coefficient 1.177, 45.87 l/s). The code follows the written formula; the 1% gap is worth a
# sentence in your limitations: the measurement date matters, as the manual itself stresses.
for day_m, want in [((4, 1), 45.87), ((4, 15), 54.00), ((4, 30), 37.50)]:
    check(f"April flow if measured {day_m}", 54 / aepc.mip_coeff_on_date(*day_m, 3), want, 0.01)

print("3. Hydest floods, Chhyota example (manual p. 21): A below 3000 m = 1.5 km2")
fl = aepc.hydest_floods(1.5)
for k, want in [("q2_daily", 1.952), ("q2_inst", 4.197), ("q100_daily", 8.987), ("q100_inst", 28.669),
                ("q20_daily", 5.747), ("q20_inst", 16.334)]:
    check(k, fl[k], want, 0.0002 * want + 0.001)      # the manual rounds its constants

print("4. Canal check, Chhyota intake canal (manual p. 35-36): 0.5 x 0.3 m, S = 0.01299, n = 0.02")
c = aepc.canal_check(0.185, 0.5, 0.3, 0.01299, 0.02)
check("capacity m3/s", c["capacity"], 0.226, 0.001)
check("critical velocity", c["v_critical"], 1.72, 0.005)
check("velocity", c["velocity"], 1.233, 0.001)
check("velocity below 80% of critical (1 = yes)", c["subcritical_ok"], 1, 0)
check("freeboard", c["freeboard"], 0.15, 1e-9)
check("self-cleaning sediment size mm", c["d_sediment_mm"], 19.48, 0.02)

print("5. Optimum canal (manual p. 36-37): Q = 0.185, desired velocity 1 m/s")
o = aepc.canal_optimum_for_velocity(0.185, 1.0)
check("hydraulic radius", o["hyd_radius"], 0.1505, 1e-4)
check("depth", o["depth"], 0.301, 0.001)
check("width", o["width"], 0.602, 0.001)
check("critical velocity", o["v_critical"], 1.74, 0.005)

print("6. Canal sizing by Manning is self-consistent (no manual example: checks the algebra)")
s = aepc.canal_optimum(0.150, 1 / 150)
full = aepc.canal_check(0.150 * 1.15, s["width"], s["depth_full"], 1 / 150)
check("full canal carries 115% of the design flow", full["capacity"], 0.1725, 1e-4)
check("width = 2 x full depth", s["width"] / s["depth_full"], 2, 1e-9)

print("7. Penstock trial diameter D = 41 Q^0.38 (manual p. 40 and 52)")
check("110 l/s headrace pipe example", aepc.penstock_trial_d(110), 245, 1)
check("150 l/s Gothi penstock example", aepc.penstock_trial_d(150), 275, 1)

print("8. Penstock head loss, Gothi MHP (manual p. 52-53): 0.150 m3/s, 300 mm, 121 m, ks 0.06, K 2.82")
h = aepc.pipe_headloss(0.150, 0.300, 121, ks_mm=0.06, k_fittings=2.82)
check("velocity", h["velocity"], 2.12, 0.005)
check("Reynolds number", h["reynolds"], 558214, 1000)
check("friction factor", h["f"], 0.0153, 0.0002)
check("friction loss m", h["h_friction"], 1.41, 0.02)
check("fitting loss m", h["h_fittings"], 0.65, 0.01)
check("loss as % of 69 m gross head", 100 * h["h_total"] / 69, 2.99, 0.05)

print("9. Headrace pipe, Chhyota (manual p. 41): 0.110 m3/s, 400 mm PVC, 100 m, ks 0.01, K 1.71")
h = aepc.pipe_headloss(0.110, 0.400, 100, ks_mm=0.01, k_fittings=1.71)
check("velocity", h["velocity"], 0.88, 0.005)
check("friction factor", h["f"], 0.0147, 0.0002)
check("friction loss m", h["h_friction"], 0.14, 0.01)
check("fitting loss m", h["h_fittings"], 0.07, 0.01)

print("10. Penstock sizing meets the 10% rule")
p = aepc.penstock_size(0.150, 69, 121)
check("chosen size keeps loss <= 10% (1 = yes)", p["ok"] and p["loss_pct"] <= 10, 1, 0)

print("ALL AEPC CHECKS PASSED" if not FAILS else f"{len(FAILS)} CHECKS FAILED: {FAILS}")
sys.exit(1 if FAILS else 0)
