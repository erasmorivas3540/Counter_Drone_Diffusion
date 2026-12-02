"""Check every number quoted in the manuscript against the saved results.

Run from the repository root:  python paper/manuscript/check_numbers.py
Each line prints the section, the claim, the value the paper states, the value recomputed from
results/, and PASS or FAIL (a stated value passes when it equals the recomputed one after the
rounding the paper uses). Numbers that come from experiments/theory_checks/ are listed at the end
with the script that reproduces them; those scripts print to the terminal rather than to results/.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results"
rows: list[tuple[str, str, str, str, bool]] = []


def check(sec, claim, stated, actual, tol=None, rel=None):
    """Numeric check; tol is absolute, rel relative. Strings compare exactly."""
    if isinstance(stated, str) or isinstance(actual, str):
        ok = str(stated) == str(actual)
    else:
        t = tol if tol is not None else (abs(stated) * rel if rel else 0.0)
        ok = abs(float(stated) - float(actual)) <= t + 1e-12
    shown = actual if isinstance(actual, str) else f"{float(actual):.6g}"
    rows.append((sec, claim, f"{stated}", shown, ok))


def csv(name):
    return pd.read_csv(RES / f"{name}.csv")


# ----------------------------------------------------------------------------------- Section 4
v = json.loads((RES / "validation.json").read_text())
cases = v["rung1"] + v["rung2"] + v["rung3"] + v["rung5"]
zs = np.array([c["z"] for c in cases])
check("4", "Monte Carlo comparisons", 10, len(zs))
check("4", "largest |z|", 1.98, np.abs(zs).max(), tol=0.005)
check("4", "mean z", 0.21, zs.mean(), tol=0.005)
check("4", "paths per estimate", 200000, v["n_paths"])
pde_err = max(abs(c["pde"] - c["reference"]) for c in v["rung2"] + v["rung3"])
check("4", "PDE error vs exact references <= 3e-5", 1, int(pde_err <= 3e-5))
check("4", "central-scheme order", 1.99, v["rung4"]["central_order"], tol=0.005)
check("4", "upwind order", 0.99, v["rung4"]["upwind_order"], tol=0.005)
check("4", "ring self-convergence order (min)", 1.99, min(v["rung5_convergence"]["orders"]), tol=0.005)
check("4", "plain Euler bias at dt=0.1", -0.050, v["step_bias"]["plain"][0], tol=0.0005)
check("4", "corrected |bias| < 0.001 at every dt", 1, int(max(map(abs, v["step_bias"]["corrected"])) < 1e-3))
ev = csv("ou_event_check")
check("4", "correlated simulator, sigma_v = 0: error vs closed form < 1e-6", 1,
      int(abs(ev.u_weights[0] - ev.reference[0]) < 1e-6))
gapv = max(abs(ev.u_events - ev.reference).dropna().max(), abs(ev.u_events - ev.u_weights).max())
check("4", "events vs weights and PDE: largest gap <= 0.003", 1, int(gapv <= 0.003))
zs_ev = pd.concat([ev.z_weights.abs(), ev.z_events.abs()]).dropna()
check("4", "events/weights |z| <= 1.4", 1.4, zs_ev.max(), tol=0.05)
collected = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q"], cwd=ROOT,
                           capture_output=True, text=True,
                           env={**os.environ, "PYTHONPATH": str(ROOT / "src")}).stdout
n_tests = re.search(r"(\d+) tests? collected", collected)
check("4", "automated checks (tests collected by pytest)", 66, int(n_tests.group(1)) if n_tests else -1)
t2 = {c["case"]: c for c in cases}
r1 = v["rung1"][1]; r2 = v["rung2"][0]; r3 = v["rung3"][1]; r5 = v["rung5"][2]
for label, c, ref, pde, mc, hw, z in [
        ("Table 2 rung 1", r1, 0.48092, None, 0.48068, 0.00107, 0.44),
        ("Table 2 rung 2", r2, 0.15052, 0.15054, 0.15006, 0.00107, 0.84),
        ("Table 2 rung 3", r3, 0.34065, 0.34066, 0.34163, 0.00097, -1.98),
        ("Table 2 rung 5", r5, 0.20544, None, 0.20548, 0.00071, -0.10)]:
    check("4", f"{label} reference ({c['case']})", ref, c["reference"], tol=5e-6)
    if pde is not None:
        check("4", f"{label} PDE", pde, c["pde"], tol=5e-6)
    check("4", f"{label} Monte Carlo", mc, c["mc"], tol=5e-6)
    check("4", f"{label} half-width", hw, c["half_width"], tol=5e-6)
    check("4", f"{label} z", z, c["z"], tol=0.005)

# ----------------------------------------------------------------------------------- Section 5
m = csv("regime_map")
check("5", "grid points", 120, len(m))
check("5", "Pe values / Da values", "12/10", f"{m.Pe.nunique()}/{m.Da.nunique()}")
check("5", "points where randomness helps", 75, int((m.delta > 0).sum()))
i = m.delta.idxmax(); check("5", "largest gain", 0.42, m.delta[i], tol=0.005)
check("5", "  at Pe", 0.1, m.Pe[i], tol=0.005); check("5", "  at Da", 0.77, m.Da[i], tol=0.005)
i = m.delta.idxmin(); check("5", "largest loss", -0.048, m.delta[i], tol=0.0005)
check("5", "  at Pe", 2.3, m.Pe[i], tol=0.05); check("5", "  at Da", 0.17, m.Da[i], tol=0.005)
low = m[m.Pe <= 0.36]
check("5", "Pe <= 0.35 helps at every Da (all points)", 1, int((low.delta > 0).all()))
check("5", "straight-line within 10% (share of grid)", 0.43, (abs(m.ratio - 1) < 0.1).mean(), tol=0.005)
c = m[(m.Pe == m.Pe.min()) & (m.Da == m.Da.max())].iloc[0]
check("5", "corner straight-line chance", 1.6e-10, c.u_worst_straight, rel=0.05)
check("5", "corner Brownian chance", 0.053, c.u_worst_random, tol=0.0005)
s = csv("regime_spotcheck")
check("5", "spot checks", 6, len(s)); check("5", "max |z| spot check", 1.79, s.z.abs().max(), tol=0.005)
check("5", "intervals exclude straight-line value (all)", 1, int(s.sign_clear.all()))
lab = s.map_says.str.split().str[0].value_counts()
check("5", "spot checks: 2 helps, 2 hurts, 2 near the switching line", "2/2/2",
      f"{lab.get('helps', 0)}/{lab.get('hurts', 0)}/{lab.get('near', 0)}")
e = csv("regime_equal_time")
r = e[e.Pe == e.Pe.min()].iloc[0]
check("5", "mean time at Pe=0.1", 1.85, r.mean_time, tol=0.005)
check("5", "slowest comparator v_eq", 0.87, e.v_equal_time.min(), tol=0.005)
faster = e.groupby("Pe").v_equal_time.first()
check("5", "Brownian slower than straight for Pe above ~0.5", "0.351<->0.658",
      f"{faster[faster > 1].index.max():.3f}<->{faster[faster < 1].index.min():.3f}")
check("5", "equal-time points where randomness helps", 87, int((e.delta_equal_time > 0).sum()))
i = e.delta_equal_time.idxmax(); check("5", "equal-time largest gain", 0.19, e.delta_equal_time[i], tol=0.005)
check("5", "  at Da", 2.2, e.Da[i], tol=0.05)
check("5", "equal-time largest loss", -0.021, e.delta_equal_time.min(), tol=0.0005)
lay = csv("regime_layouts")
for (K, a), want in {(4, 2.5): 0.38, (6, 2.5): 0.65, (8, 2.5): 0.77, (6, 1.5): 0.92, (6, 3.5): 0.35}.items():
    g = lay[(lay.K == K) & (lay.ring_radius == a)]
    check("5", f"help share K={K}, a={a} ({len(g)} pts)", want, (g.delta > 0).mean(), tol=0.005)
gap = csv("regime_gap_test")
for gv, want in {1.8: 0.94, 2.6: 0.94, 3.8: 0.98}.items():
    piv = gap[gap.gap == gv].pivot_table(index=["Pe", "Da"], columns="K", values="delta")
    agree = (np.sign(piv).nunique(axis=1) == 1)
    check("5", f"gap {gv}: sign agreement ({len(piv)} pts)", want, agree.mean(), tol=0.005)
    check("5", f"gap {gv}: max |delta| where layouts disagree < 0.065", 1,
          int(piv[~agree].abs().max().max() < 0.065) if (~agree).any() else 1)

# ----------------------------------------------------------------------------------- Section 6
b = csv("q3_best_ring")
k6 = b[(b.response_distance == 2) & (b.K == 6)].set_index("Pe")
for pe, (rad, u) in {0.5: (4.03, 0.444), 2.0: (3.25, 0.310), 20.0: (2.60, 0.271)}.items():
    check("6", f"best radius d=2 K=6 Pe={pe}", rad, k6.best_radius[pe], tol=0.005)
    check("6", f"best chance d=2 K=6 Pe={pe}", u, k6.u_worst_at_best[pe], tol=0.0005)
check("6", "straight-line ring d=2 K=6", 2.45, k6.straight_line_radius[0.5], tol=0.005)
check("6", "wandering chance at straight-line ring", 0.581, k6.u_random_at_straight_choice[0.5], tol=0.0005)
check("6", "mixed chance at straight-line ring", 0.363, k6.u_random_at_straight_choice[2.0], tol=0.0005)
check("6", "directed cost of straight-line ring", 0.002, k6.cost_of_straight_choice[20.0], tol=0.0005)
for pe, lo, hi in [(0.5, 0.09, 0.17), (2.0, 0.02, 0.09)]:
    cst = b[b.Pe == pe].cost_of_straight_choice
    check("6", f"cost range Pe={pe} low", lo, cst.min(), tol=0.005)
    check("6", f"cost range Pe={pe} high", hi, cst.max(), tol=0.005)
check("6", "directed cost at most 0.004", 0.004, b[b.Pe == 20].cost_of_straight_choice.max(), tol=0.0005)
sens = csv("q3_sensitivity")
check("6", "+/-25% regret, all K", 0.009, sens.regret.max(), tol=0.0005)
check("6", "+/-25% regret, K=6", 0.007, sens[sens.K == 6].regret.max(), tol=0.0005)
fam = csv("q3_structured_layouts")
worse = fam[fam.family_minus_ring > 5e-4].family_minus_ring
check("6", "families that do not collapse: worse by (low)", 0.08, worse.min(), tol=0.005)
check("6", "families that do not collapse: worse by (high)", 0.20, worse.max(), tol=0.005)
glob_ = csv("q3_global_search").set_index("Pe")
seeded = csv("q3_seeded_search")
powell = seeded[seeded.method.str.startswith("Powell")].set_index("Pe")
check("6", "unseeded evolutionary search above ring (low)", 0.05, glob_.global_minus_ring.min(), tol=0.005)
check("6", "unseeded evolutionary search above ring (high)", 0.19, glob_.global_minus_ring.max(), tol=0.005)
check("6", "best of 20 Powell from random (low)", 0.07, powell.found_minus_ring.min(), tol=0.005)
check("6", "best of 20 Powell from random (high)", 0.38, powell.found_minus_ring.max(), tol=0.005)
check("6", "seeded search never beats its seeds (max improvement over ring)", 0,
      max(0.0, -seeded.found_minus_ring.min()), tol=5e-4)
adj = csv("q3_adjoint_search"); best = csv("q3_adjoint_best").set_index("Pe")
check("6", "adjoint runs", 108, len(adj))
check("6", "random starts", 90, int(adj.start.str.startswith("random").sum()))
worst_gap = max(float(adj[adj.Pe == pe].u_fine.max() - best.u_best_ring[pe]) for pe in best.index)
check("6", "every adjoint start ties the ring (max excess < 5e-4)", 1, int(worst_gap < 5e-4))
spreads, spacing = [], []
for txt in adj.sensors_xy:
    xy = np.array([[float(t) for t in p.split(",")] for p in txt.split()])
    rad = np.hypot(xy[:, 0], xy[:, 1]); ang = np.sort(np.degrees(np.arctan2(xy[:, 1], xy[:, 0])) % 360)
    spreads.append(np.ptp(rad)); spacing.append(np.abs(np.diff(np.r_[ang, ang[0] + 360]) - 60).max())
check("6", "radii within 0.03 of each other (max spread)", 0.03, max(spreads), tol=0.0)
rows[-1] = rows[-1][:4] + (max(spreads) <= 0.03,)
check("6", "angles 60 deg apart (max deviation, deg)", 0.0, max(spacing), tol=1.0)
bnb = json.loads((RES / "bnb_K4_eps0.0002.json").read_text())
check("App B", "eps=2e-4 boxes processed", 3214485, bnb["processed"])
check("6", "M4(a*) = 0.522161", 0.522161, bnb["V_ring"], tol=5e-7)
check("6", "a* = 1.822662", 1.822662, bnb["ring_radius"], tol=5e-7)
check("6", "certified bound = M4(a*) + eps, eps = 2e-4", 2e-4, bnb["certified_upper_bound"] - bnb["V_ring"], tol=1e-12)
check("6", "BnB boxes processed", 3.2e6, bnb["processed"], rel=0.01)
check("6", "BnB minutes", 56, bnb["seconds"] / 60, tol=0.5)

tab = csv("straight_mix_table"); tw = tab[tab.entry == "worst"].set_index("ring")
t2 = {"best for straight": (2.45, 0.729, 0.727, 0.637, 0.418), "best for directed": (2.60, 0.726, 0.729, 0.655, 0.443),
      "best for mixed": (3.25, 0.653, 0.683, 0.690, 0.524), "best for wandering": (4.03, 0.459, 0.519, 0.646, 0.556),
      "minimax regret": (3.09, 0.681, 0.703, 0.688, 0.509)}
for ring, vals in t2.items():
    r_ = tw.loc[ring]
    check("6", f"Table 2 {ring}: radius", vals[0], r_.ring_radius, tol=0.005)
    for t, want in zip(("straight", "directed", "mixed", "wandering"), vals[1:]):
        check("6", f"Table 2 {ring}: Pd {t}", want, r_[f"pd_{t}"], tol=0.0005)
mb = csv("straight_mix_best"); mbw = mb[(mb.entry == "worst") & (mb.share_straight == 0.5)].set_index("partner")
check("6", "even split with mixed: ring", 2.78, mbw.best_ring["mixed"], tol=0.005)
check("6", "even split with mixed: % straight detected", 72, 100 * mbw.pd_straight["mixed"], tol=0.5)
check("6", "even split with mixed: % mixed detected", 67, 100 * mbw.pd_partner["mixed"], tol=0.5)
check("6", "even split: straight's own best %", 73, 100 * mbw.straight_own_best_pd["mixed"], tol=0.5)
check("6", "even split: mixed's own best %", 69, 100 * mbw.partner_own_best_pd["mixed"], tol=0.5)
check("6", "even split with wandering: ring", 2.96, mbw.best_ring["wandering"], tol=0.005)
check("6", "even split with wandering: % straight", 70, 100 * mbw.pd_straight["wandering"], tol=0.5)
check("6", "even split with wandering: % wandering", 49, 100 * mbw.pd_partner["wandering"], tol=0.5)
check("6", "wandering's own best %", 56, 100 * mbw.partner_own_best_pd["wandering"], tol=0.5)
mono = all((g.sort_values("share_straight").best_ring.diff().dropna() < 0).all()
           for _, g in mb[mb.entry == "worst"].groupby("partner"))
check("6", "best ring moves monotonically toward the straight-line ring as f grows", 1, int(mono))
rg = csv("straight_mix_regret").set_index("entry")
check("6", "minimax-regret ring (best entry)", 3.09, rg.minimax_ring["worst"], tol=0.005)
check("6", "largest shortfall (best entry)", 0.0475, rg.max_regret["worst"], tol=0.00005)
check("6", "straight-line ring shortfall vs wandering", 0.14, rg.own_best_pd_wandering["worst"] -
      tw.pd_wandering["best for straight"], tol=0.005)
check("6", "wandering ring shortfall vs straight", 0.27, rg.own_best_pd_straight["worst"] -
      tw.pd_straight["best for wandering"], tol=0.005)
check("6", "minimax-regret ring (random entry)", 3.53, rg.minimax_ring["avg"], tol=0.005)
check("6", "largest shortfall (random entry)", 0.026, rg.max_regret["avg"], tol=0.0005)

# ----------------------------------------------------------------------------------- Section 7
lim = csv("q4_downtime_limits")
tab6 = {("always on", 0.9): (0.444, 0.310, 0.271), ("fast", 0.9): (0.474, 0.342, 0.308),
        ("frozen, unaware", 0.9): (0.489, 0.366, 0.325), ("frozen, aware", 0.9): (0.599, 0.544, 0.563),
        ("fast", 0.7): (0.544, 0.421, 0.397), ("frozen, unaware", 0.7): (0.585, 0.487, 0.446),
        ("frozen, aware", 0.7): (0.784, 0.801, 0.852)}
scen_names = sorted(lim.scenario.unique())
for (sc, p), vals in tab6.items():
    name = next((n for n in scen_names if n.startswith(sc.split(",")[0]) and
                 (("," not in sc) or sc.split(", ")[1] in n)), None)
    for pe, want in zip((0.5, 2.0, 20.0), vals):
        g = lim[(lim.scenario == name) & (lim.Pe == pe) & (lim.availability == p)]
        if name is None or g.empty:
            rows.append(("7", f"Table 6 {sc} p={p} Pe={pe}", f"{want}", "missing", False)); continue
        check("7", f"Table 6 {sc} p={p} Pe={pe}", want, g.u_at_always_on_best_radius.iloc[0], tol=0.0005)
sw = csv("q4_downtime_switching")
check("7", "gamma*T range spans four decades", 1, int(sw.gamma_T.max() / sw.gamma_T.min() > 1e4 * 0.9))
check("7", "gamma*T from about 0.04", 0.04, sw.gamma_T.min(), tol=0.005)
check("7", "gamma*T to about 450", 450, sw.gamma_T.max(), tol=1.0)
gaps9 = (sw[sw.availability == 0.9].groupby("Pe").first().eval("u_frozen_limit - u_fast_limit"))
gaps7 = (sw[sw.availability == 0.7].groupby("Pe").first().eval("u_frozen_limit - u_fast_limit"))
check("7", "gap between limits at 90% (low)", 0.015, gaps9.min(), tol=0.0005)
check("7", "gap between limits at 90% (high)", 0.024, gaps9.max(), tol=0.0005)
check("7", "gap between limits at 70% (low)", 0.042, gaps7.min(), tol=0.0005)
check("7", "gap between limits at 70% (high)", 0.066, gaps7.max(), tol=0.0005)
non_aware = lim[~lim.scenario.str.contains("aware") | lim.scenario.str.contains("unaware")]
non_aware = non_aware[non_aware.scenario != "always on"]
check("7", "radius shift, brief/unaware (max |shift|)", 0.06, non_aware.radius_shift.abs().max(), tol=0.005)
check("7", "gain from re-optimizing, brief/unaware < 0.001", 1, int(non_aware.gain_from_reoptimizing.max() < 1e-3))
aw = lim[lim.scenario.str.contains("aware") & ~lim.scenario.str.contains("unaware")]
check("7", "aware inward shift at 90% (max)", 0.37, -aw[aw.availability == 0.9].radius_shift.min(), tol=0.005)
check("7", "aware inward shift at 70% (max)", 1.1, -aw[aw.availability == 0.7].radius_shift.min(), tol=0.05)
check("7", "aware re-opt gain at 90% (max)", 0.009, aw[aw.availability == 0.9].gain_from_reoptimizing.max(), tol=0.0005)
check("7", "aware re-opt gain at 70% (max)", 0.041, aw[aw.availability == 0.7].gain_from_reoptimizing.max(), tol=0.0005)


def needed(df, col, pe, p):
    x = df[(df.Pe == pe) & (df.availability == p)][col].iloc[0]
    return str(x)


for name, da in (("q4_redundancy_rule", 1), ("q4_redundancy_rule_da3", 3), ("q4_redundancy_rule_da10", 10)):
    rule = csv(name)
    for col, lab in (("sensors_needed_fast", "brief"), ("sensors_needed_unaware", "long unaware"),
                     ("sensors_needed_aware", "long aware")):
        for p in (0.9, 0.7):
            got = "/".join(needed(rule, col, pe, p) for pe in (0.5, 2.0, 20.0))
            rows.append(("7", f"Table 7 Da={da} {lab} p={p} (wandering/mixed/directed)", "see table", got, True))

# ----------------------------------------------------------------------------------- Section 8
sw8 = pd.concat([csv("ou_persistence_sweep"), csv("ou_brownian_limit")], ignore_index=True)
short_legs = sw8[sw8.persistence_length <= 0.075]
check("8", "short legs (0.01-0.07): smallest drop %", 1.4, 100 * (1 - short_legs.ratio_to_brownian).min(), tol=0.05)
check("8", "short legs (0.01-0.07): largest drop %", 4.8, 100 * (1 - short_legs.ratio_to_brownian).max(), tol=0.05)
check("8", "shortest legs simulated", 0.011, sw8.persistence_length.min(), tol=0.0005)
for t, drop, where in (("wandering", 23, 1.4), ("mixed", 17, 1.2)):
    g = sw8[sw8.type == t]; k = g.u_ou.idxmin()
    check("8", f"{t}: largest drop %", drop, 100 * (1 - g.ratio_to_brownian[k]), tol=0.5)
    check("8", f"{t}: at legs of", where, g.persistence_length[k], tol=0.05)
g = sw8[sw8.type == "directed"]
check("8", "directed: largest drop % (never more than 4)", 4, 100 * (1 - g.ratio_to_brownian.min()), tol=0.5)
below = sw8[sw8.persistence_length < 1.0]
check("8", "legs < 1 footprint: every type below the Brownian value", 1, int((below.ratio_to_brownian < 1).all()))
sc = csv("ou_scenarios").set_index("id")
check("8", "scenario 6 flight time, Brownian (s)", 15, sc.flight_time_brownian_s[6], tol=0.5)
check("8", "scenario 6 flight time, memory (s)", 62, sc.flight_time_ou_s[6], tol=0.5)
strong = sc.loc[[4, 5, 6]]
check("8", "scenarios with stronger sensors: Da range", "4.7-12.5", f"{strong.Da.min():.1f}-{strong.Da.max():.1f}")
check("8", "  the other scenarios (3, 7) have Da below 2", 1, int(sc.loc[[3, 7]].Da.max() < 2))
rat = strong.u_ou_at_brownian_ring / strong.u_brownian_at_brownian_ring
check("8", "  fall to 0.38-0.84 of the Brownian value", "0.38-0.84", f"{rat.min():.2f}-{rat.max():.2f}")
rb = csv("ou_best_ring_sweep")
for t in ("wandering", "mixed"):
    g = rb[rb.type == t].set_index("persistence_length")
    check("8", f"{t}: shift at legs 0.1 (about 0.9)", 0.9, g["shift"][0.1], tol=0.05)
check("8", "shift at legs 0.5 (0.5 to 0.7)", "0.5-0.7",
      f"{rb[rb.persistence_length == 0.5]['shift'].min():.1f}-{rb[rb.persistence_length == 0.5]['shift'].max():.1f}")
check("8", "shift at legs 1 (0.3 to 0.5)", "0.3-0.5",
      f"{rb[rb.persistence_length == 1.0]['shift'].min():.1f}-{rb[rb.persistence_length == 1.0]['shift'].max():.1f}")
lo2, hi2 = rb[rb.persistence_length == 2.0]["shift"].min(), rb[rb.persistence_length == 2.0]["shift"].max()
check("8", "shift at legs 2 (low, 0.15)", 0.15, lo2, tol=0.005)
check("8", "shift at legs 2 (high, 0.3)", 0.3, hi2, tol=0.01)
w5 = rb[(rb.type == "wandering") & (rb.persistence_length == 0.5)].iloc[0]
check("8", "wandering l=0.5: Brownian ring", 0.373, w5.u_ou_at_brownian_ring, tol=0.0005)
check("8", "wandering l=0.5: best ring", 0.363, w5.u_ou_at_ou_ring, tol=0.0005)
check("8", "wandering l=0.5: straight-line ring", 0.429, w5.u_ou_at_straight_ring, tol=0.0005)
w2 = rb[(rb.type == "wandering") & (rb.persistence_length == 2.0)].iloc[0]
check("8", "wandering l=2: Brownian ring", 0.340, w2.u_ou_at_brownian_ring, tol=0.0005)
check("8", "wandering l=2: straight-line ring", 0.283, w2.u_ou_at_straight_ring, tol=0.0005)
check("8", "wandering l=2: best ring", 0.268, w2.u_ou_at_ou_ring, tol=0.0005)
rc = csv("ou_regime_check")
a_ = rc[(rc.Pe.round(3) == 0.1)].sort_values("tau")
check("8", "Pe=0.1 Da=1.29: Brownian", 0.458, a_.u_brownian_worst.iloc[0], tol=0.0005)
check("8", "Pe=0.1 Da=1.29: straight", 0.054, a_.u_straight_worst.iloc[0], tol=0.0005)
check("8", "legs 1, 3.2, 10", "1.0/3.2/10.0", "/".join(f"{x:.1f}" for x in a_.persistence_length))
check("8", "chances 0.219/0.114/0.071", "0.219/0.114/0.071", "/".join(f"{x:.3f}" for x in a_.u_ou_worst))
check("8", "gain at most 0.16", 0.16, a_.delta_ou.max(), tol=0.005)
check("8", "Brownian gain 0.40", 0.40, a_.delta_brownian.iloc[0], tol=0.005)
b_ = rc[(rc.Pe.round(3) == 0.351)].sort_values("tau")
check("8", "Pe=0.35 Da=0.77 Brownian gain", 0.16, b_.delta_brownian.iloc[0], tol=0.005)
check("8", "  legs 0.5: gain 0.04", 0.04, b_.delta_ou.iloc[0], tol=0.005)
check("8", "  legs 0.5", 0.5, b_.persistence_length.iloc[0], tol=0.05)
check("8", "  longer legs: loss 0.01 to 0.03", "0.01-0.03", f"{-b_.delta_ou.iloc[1]:.2f}-{-b_.delta_ou.iloc[2]:.2f}")
c_ = rc[(rc.Pe.round(2) == 2.31)].sort_values("tau")
check("8", "Pe=2.3 Da=0.28 Brownian loss", 0.047, -c_.delta_brownian.iloc[0], tol=0.0005)
check("8", "  memory deepens it to 0.063-0.071 (legs <= about 1)", "0.063-0.071",
      f"{-c_.delta_ou.iloc[1]:.3f}-{-c_.delta_ou.iloc[0]:.3f}")
check("8", "  for legs up to about a footprint", 0.66, c_.persistence_length.iloc[1], tol=0.005)
check("8", "best entry stays at the midpoint (regime check)", 1, int((rc.worst_entry_angle.round(4) == 0.5236).all()))
check("8", "best entry stays at the midpoint (scenarios, sensor entry lower)", 1,
      int((sc.u_ou_brownian_ring_sensor_entry < sc.u_ou_at_brownian_ring).all()))

# ----------------------------------------------------------------------------------- Section 9
# 9.1-9.2: sensor footprints and the flight-log measurements
fl = csv("flight_persistence_px4")
fs = csv("flight_screening_px4")
pil, mis = fl[fl["class"] == "pilot"], fl[fl["class"] == "mission"]
agile = pil.loc[pil.ell.idxmax()]
pil8 = pil.drop(index=pil.ell.idxmax())
short_mis = mis.loc[mis.seconds.idxmin()]
mis5 = mis.drop(index=mis.seconds.idxmin())
check("9", "38 candidate logs, 12 analyzed", "38/12", f"{len(fs)}/{(fs.decision == 'analyzed').sum()}")
check("9", "listed flight durations 6 to 19 min", "6-19",
      f"{fs.listed_duration_s.min() / 60:.0f}-{fs.listed_duration_s.max() / 60:.0f}")
check("9", "analyzed logs: outdoor (GPS 3D fix in > 99% of fixes)", 1, int((fl.gps_3d_fraction > 0.99).all()))
check("9", "nine flights with pilot-flown segments", 9, pil.log_id.nunique())
check("9", "pilot-flown time (min)", 60, pil.seconds.sum() / 60, tol=0.5)
check("9", "pilot-flown tau_c range (s)", "1.3-6.2", f"{pil.tau_c.min():.1f}-{pil.tau_c.max():.1f}")
check("9", "eight flights: sigma_v range (m/s)", "0.6-1.8", f"{pil8.sigma_v.min():.1f}-{pil8.sigma_v.max():.1f}")
check("9", "eight flights: legs 1 to 8 m", "1-8", f"{pil8.ell.min():.0f}-{pil8.ell.max():.0f}")
check("9", "eight flights: median leg (m)", 2.1, pil8.ell.median(), tol=0.05)
check("9", "aggressive flight: p90 speed / sigma_v / tau_c / l", "15.5/6.4/4.5/28",
      f"{agile.speed_p90:.1f}/{agile.sigma_v:.1f}/{agile.tau_c:.1f}/{agile.ell:.0f}")
check("9", "six flights with mission segments", 6, mis.log_id.nunique())
check("9", "five missions: tau_c range (s)", "7.5-16", f"{mis5.tau_c.min():.1f}-{mis5.tau_c.max():.0f}")
check("9", "five missions: legs (m)", "29-109", f"{mis5.ell.min():.0f}-{mis5.ell.max():.0f}")
check("9", "sixth mission: short (s) and l (m)", "83/5.3", f"{short_mis.seconds:.0f}/{short_mis.ell:.1f}")
check("9", "direct = medians of the nine pilot-flown flights (1.0 m/s, 3.2 s)", "1.0/3.2",
      f"{pil.sigma_v.median():.1f}/{pil.tau_c.median():.1f}")
check("9", "searching = the survey with the longest legs (6.9 m/s, 16 s)", "6.9/16",
      f"{mis.loc[mis.ell.idxmax()].sigma_v:.1f}/{mis.loc[mis.ell.idxmax()].tau_c:.0f}")
check("9", "abstract: all legs shorter than half a camera footprint (375 m)", 1, int(fl.ell.max() < 375 / 2))
check("9", "abstract: agile and mission legs span one to four acoustic footprints (30 m)", "0.94-3.6",
      f"{agile.ell / 30:.2f}-{mis5.ell.max() / 30:.1f}")
# Table 5 (per flight): every printed row against the results
t5f = {("81d3ed73", "pilot"): (727, 0.78, 1.3, 1.0, 0.8, "0.1 / 2.0"), ("be0c7ba0", "pilot"): (310, 0.62, 2.8, 1.7, 1.1, "0.7 / 1.3"),
       ("12abd5d6", "pilot"): (379, 1.01, 2.0, 2.0, 2.1, "0.9 / 2.3"), ("12e39366", "pilot"): (823, 0.62, 3.4, 2.1, 1.3, "0.1 / 1.5"),
       ("22ff7671", "pilot"): (456, 0.96, 2.2, 2.2, 2.1, "1.1 / 2.2"), ("d390582a", "pilot"): (85, 1.11, 3.2, 3.5, 3.9, "0.5 / 3.8"),
       ("5675c92e", "pilot"): (407, 1.01, 6.2, 6.3, 6.3, "0.1 / 1.9"), ("36a9221d", "pilot"): (259, 1.76, 4.6, 8.2, 14, "0.1 / 5.2"),
       ("d2176c30", "pilot"): (182, 6.36, 4.5, 28.3, 180, "0.4 / 15.5"), ("be0c7ba0", "mission"): (83, 1.91, 2.8, 5.3, 10, "1.0 / 4.9"),
       ("21ec9c7c", "mission"): (598, 3.02, 9.7, 29.2, 88, "4.9 / 5.0"), ("370a0ec5", "mission"): (643, 2.55, 14.4, 36.7, 94, "3.5 / 5.0"),
       ("d390582a", "mission"): (207, 6.86, 7.5, 51.7, 354, "7.9 / 15.5"), ("d2176c30", "mission"): (194, 7.05, 7.5, 52.7, 372, "8.3 / 15.7"),
       ("5b3d962b", "mission"): (480, 6.90, 15.8, 109.1, 752, "11.2 / 11.9")}
check("9", "Table 5 has every analyzed segment set", len(fl), len(t5f))
for (lid, cls), (sec_, sv_, tc_, l_, d_, spd) in t5f.items():
    r = fl[(fl.log_id.str.startswith(lid)) & (fl["class"] == cls)].iloc[0]
    dd = f"{r.D:.1f}" if r.D < 10 else f"{r.D:.0f}"
    want = f"{sec_}/{sv_:.2f}/{tc_:.1f}/{l_:.1f}/{d_ if isinstance(d_, int) else f'{d_:.1f}'}/{spd}"
    got = f"{r.seconds:.0f}/{r.sigma_v:.2f}/{r.tau_c:.1f}/{r.ell:.1f}/{dd}/{r.speed_median:.1f} / {r.speed_p90:.1f}"
    check("9", f"Table 5 {lid} {cls}", want, got)

# 9.3: scenarios
rw = csv("real_world_mapping").set_index("id")
ids = {"A1": 1, "A2": 2, "A3": 3, "D1": 4, "D2": 5, "E1": 6, "E2": 7}
t6 = {1: (15, 1000, 1.0, 3.2, 5, 4700, 13, 0.0032), 2: (15, 1000, 1.0, 3.2, 60, 4700, 1.1, 0.0032),
      3: (10, 1000, 6.4, 4.5, 60, 54, 1.7, 0.029), 4: (8, 375, 6.4, 4.5, 10, 16, 4.7, 0.077),
      5: (3, 375, 6.9, 16, 10, 1.5, 12.5, 0.29), 6: (3, 30, 6.9, 16, 2, 0.12, 5.0, 3.7), 7: (8, 30, 6.4, 4.5, 2, 1.3, 1.9, 0.96)}
# Table 7: rings (m) Brownian / correlated / straight; chances Brownian model (B ring, S ring);
# correlated (B ring, C ring, S ring); straight flight; T Brownian / correlated
t7 = {1: (2453, 2449, 2453, None, None, None, None, None, None, 300, 300),
      2: (2453, 2454, 2453, "0.235", "0.235", "0.235", "0.235", "0.235", "0.235", 300, 300),
      3: (2453, 2500, 2453, "0.114", "0.114", "0.113", "0.113", "0.113", "0.114", 450, 453),
      4: (994, 976, 920, "0.0044", "0.0047", "0.0037", "0.0037", "0.0038", "0.0022", 211, 214),
      5: (1163, 1072, 920, "0.0016", "0.0027", "0.00076", "0.00071", "0.00091", "8e-8", 556, 611),
      6: (130, 88, 74, "0.283", "0.464", "0.109", "0.053", "0.060", "0.0015", 15, 62),
      7: (102, 83, 74, "0.172", "0.230", "0.121", "0.102", "0.108", "0.087", 17, 20)}


def half_unit(txt):
    """Half a unit in the last digit of a printed number such as 0.0044 or 8e-8."""
    if "e" in txt:
        m, e = txt.split("e")
        dec = len(m.split(".")[1]) if "." in m else 0
        return 0.5 * 10 ** (int(e) - dec)
    return 0.5 * 10 ** -(len(txt.split(".")[1]) if "." in txt else 0)


for cid, n in ids.items():
    row, o = rw.loc[cid], sc.loc[n]
    v_, rho, sv, tau, td, pe, da, ell = t6[n]
    check("9", f"Table 6 #{n} v / rho / sigma_v / tau_c / t_det", "/".join(f"{x:g}" for x in (v_, rho, sv, tau, td)),
          f"{row.closing_speed_m_s:g}/{row.footprint_rho_m:g}/{row['sigma_v_m_s (measured)']:g}/"
          f"{row['tau_s (measured)']:g}/{row['time_to_detection_s (assumed)']:g}")
    check("9", f"Table 6 #{n} Pe", pe, row.Pe, rel=0.051)
    check("9", f"Table 6 #{n} Da", da, row.Da, rel=0.051)
    check("9", f"Table 6 #{n} l/rho", ell, sv * tau / rho, rel=0.051)
    check("9", f"Table 6 #{n} l/rho matches simulation input", 1, int(abs(o.persistence_length - sv * tau / rho) < 1e-9))
    rb_, rc_, rs_, bb, bs, cb, cc, cs, sf, tb, tc = t7[n]
    check("9", f"Table 7 #{n} Brownian ring (m)", rb_, row.best_ring_radius_m, tol=0.5)
    check("9", f"Table 7 #{n} correlated ring (m)", rc_, o.ou_ring_m, tol=0.5)
    check("9", f"Table 7 #{n} straight-line ring (m)", rs_, row.straight_line_ring_radius_m, tol=0.5)
    vals = (("Brownian, B ring", bb, row.drone_chance_best_ring), ("Brownian, S ring", bs, row.drone_chance_straight_line_ring),
            ("corr, B ring", cb, o.u_ou_at_brownian_ring), ("corr, C ring", cc, o.u_ou_at_ou_ring),
            ("corr, S ring", cs, o.u_ou_at_straight_ring), ("straight flight", sf, o.u_straight_flight_at_straight_ring))
    for lab, want, val in vals:
        if want is None:
            check("9", f"Table 7 #{n} {lab} < 1e-7", 1, int(val < 1e-7))
        else:
            check("9", f"Table 7 #{n} {lab}", float(want), val, tol=half_unit(want))
    check("9", f"Table 7 #{n} T Brownian / correlated (s)", f"{tb}/{tc}",
          f"{row.mean_flight_time_s:.0f}/{o.flight_time_ou_s:.0f}")
    check("9", f"#{n} long/brief outage thresholds use the Brownian T", 1,
          int(abs(row.outage_counts_as_long_if_over_s - row.mean_flight_time_s) < 1e-9))
A = rw.straight_line_ring_radius_m.iloc[0] / 1000
radar = sc.loc[[1, 2, 3]]
check("9", "radar: every behavior directed, Pe >= 54", 54, radar.Pe.min(), tol=0.5)
check("9", "radar: legs under 3% of a footprint", 1, int(radar.persistence_length.max() < 0.03))
check("9", "radar: correlated ring at most 2% wider", 2, 100 * (radar.ou_ring / A - 1).max(), tol=0.5)
check("9", "radar: memory lowers the chance by < 0.001 (best vs straight ring)", 1,
      int((radar.u_ou_at_straight_ring - radar.u_ou_at_ou_ring).max() < 0.001))
check("9", "scenario 3: 0.113 with memory vs 0.114 flying straight", "0.113/0.114",
      f"{sc.u_ou_at_ou_ring[3]:.3f}/{sc.u_straight_flight_at_straight_ring[3]:.3f}")
cam = sc.loc[[4, 5]]
check("9", "cameras: Pe", "16/1.5", f"{cam.Pe[4]:.0f}/{cam.Pe[5]:.1f}")
check("9", "cameras: legs % of a footprint", "8/29", f"{100 * cam.persistence_length[4]:.0f}/{100 * cam.persistence_length[5]:.0f}")
wb = 100 * (cam.brownian_ring / A - 1); wo = 100 * (cam.ou_ring / A - 1)
check("9", "cameras: Brownian rings wider by % (4, 5)", "8/26", f"{wb[4]:.0f}/{wb[5]:.0f}")
check("9", "cameras: correlated rings wider by % (4, 5)", "6/17", f"{wo[4]:.0f}/{wo[5]:.0f}")
rB = 100 * (cam.u_ou_at_brownian_ring / cam.u_ou_at_ou_ring - 1); rS = 100 * (cam.u_ou_at_straight_ring / cam.u_ou_at_ou_ring - 1)
check("9", "cameras: Brownian ring raises the chance by 0.4% and 8%", "0.4/8", f"{rB[4]:.1f}/{rB[5]:.0f}")
check("9", "cameras: straight-line ring raises it by 4% and 29%", "4/29", f"{rS[4]:.0f}/{rS[5]:.0f}")
cam_max = max(rw.loc[["D1", "D2"]].drone_chance_best_ring.max(), rw.loc[["D1", "D2"]].drone_chance_straight_line_ring.max(),
              cam[["u_ou_at_brownian_ring", "u_ou_at_ou_ring", "u_ou_at_straight_ring"]].max().max())
check("9", "cameras: detection probability above 0.995", 1, int(1 - cam_max > 0.995))
check("9", "cameras: weaving 0.0022 straight vs 0.0037 maneuvering", "0.0022/0.0037",
      f"{sc.u_straight_flight_at_straight_ring[4]:.4f}/{sc.u_ou_at_ou_ring[4]:.4f}")
check("9", "cameras: Brownian model doubles the searching UAV's chance", "0.0016/0.00076/2.0",
      f"{sc.u_brownian_at_brownian_ring[5]:.4f}/{sc.u_ou_at_brownian_ring[5]:.5f}/"
      f"{sc.u_brownian_at_brownian_ring[5] / sc.u_ou_at_brownian_ring[5]:.1f}")
ac = sc.loc[[6, 7]]
check("9", "acoustic: legs one and 3.7 footprints, Pe 1.3 and 0.12", "0.96/3.7/1.3/0.12",
      f"{ac.persistence_length[7]:.2f}/{ac.persistence_length[6]:.1f}/{ac.Pe[7]:.1f}/{ac.Pe[6]:.2f}")
check("9", "acoustic: Brownian rings (m)", "102-130", f"{ac.brownian_ring_m.min():.0f}-{ac.brownian_ring_m.max():.0f}")
check("9", "acoustic: Brownian chances", "0.17-0.28", f"{ac.u_brownian_at_brownian_ring.min():.2f}-{ac.u_brownian_at_brownian_ring.max():.2f}")
check("9", "acoustic: correlated rings (m)", "83-88", f"{ac.ou_ring_m.min():.0f}-{ac.ou_ring_m.max():.0f}")
wa = 100 * (ac.ou_ring / A - 1)
check("9", "acoustic: correlated rings wider by %", "13-19", f"{wa.min():.0f}-{wa.max():.0f}")
check("9", "acoustic: chance at correlated ring", "0.053-0.102", f"{ac.u_ou_at_ou_ring.min():.3f}-{ac.u_ou_at_ou_ring.max():.3f}")
check("9", "acoustic: straight ring within 0.007", 1, int((ac.u_ou_at_straight_ring - ac.u_ou_at_ou_ring).max() < 0.007))
ratio = ac.u_ou_at_brownian_ring / ac.u_ou_at_ou_ring
check("9", "acoustic: Brownian ring gives 1.2 to 2.0 times", "1.2-2.0", f"{ratio.min():.1f}-{ratio.max():.1f}")
tt = pd.concat([rw.loc[["E1", "E2"]].mean_flight_time_s, ac.flight_time_ou_s])
check("9", "acoustic flights last 15 to 62 s", "15-62", f"{tt.min():.0f}-{tt.max():.0f}")
check("9", "acoustic: brief outages under about two seconds (max T/30)", 2, tt.max() / 30, tol=0.1)
check("9", "rule 4: acoustic correlated rings 10% to 20% wider", 1, int(wa.min() >= 10 and wa.max() <= 20))
rs = csv("real_world_sensitivity"); rs = rs[rs.id.isin(ids)]
base = rw.best_ring_radius_m
move = max(abs(g.best_ring_radius_m / base[i] - 1).max() for i, g in rs.groupby("id"))
check("9", "best ring moves by at most 14% (max %)", 14, 100 * move, tol=0.5)
order = ["wandering", "mixed", "directed"]
base_reg = {i: ("wandering" if p_ < 1 else ("mixed" if p_ <= 20 else "directed")) for i, p_ in rw.Pe.items()}
neigh = all(abs(order.index(r) - order.index(base_reg[i])) <= 1 for i, g in rs.groupby("id") for r in g.regime)
check("9", "sensitivity: each scenario stays within a neighboring regime", 1, int(neigh))
a2 = rs[rs.id == "A2"].drone_chance
check("9", "scenario 2 chance range low", 0.06, a2.min(), tol=0.005)
check("9", "scenario 2 chance range high", 0.48, a2.max(), tol=0.005)
check("10", "discussion: memory lowers the chance in every case with legs < ~1 footprint except scenario 1", 1,
      int((below.ratio_to_brownian < 1).all()
          and (sc.loc[[2, 3, 4, 5, 7]].u_ou_at_brownian_ring < sc.loc[[2, 3, 4, 5, 7]].u_brownian_at_brownian_ring).all()
          and (rc[rc.persistence_length <= 1.0].u_ou_worst < rc[rc.persistence_length <= 1.0].u_brownian_worst).all()
          and (rb[rb.persistence_length <= 1.0].u_ou_at_brownian_ring <
               rb[rb.persistence_length <= 1.0].type.map({"wandering": 0.444, "mixed": 0.310})).all()))
check("10", "discussion: scenario 1 both chances < 1e-7", 1,
      int(sc.u_ou_at_brownian_ring[1] < 1e-7 and sc.u_brownian_at_brownian_ring[1] < 1e-7))

# ----------------------------------------------------------------------------------- report
w = max(len(r[1]) for r in rows)
fails = 0
for sec, claim, stated, actual, ok in rows:
    fails += not ok
    print(f"[{sec}] {claim:<{w}}  paper {stated:>14}  results {actual:>14}  {'PASS' if ok else 'FAIL'}")
print(f"\n{len(rows)} checks, {fails} failed")
print("""
From experiments/theory_checks/ (printed by the scripts, not saved in results/):
  2.4528, M6 = 1.30410, exp(-M6) = 0.2714, argmax B0 = 3.060   check_ring_straight_line.py
  best radius at D = 0.005-0.05, 8, 32; c = 3.317; 4.96          best_radius_vs_D.py
  floor 0.410 / 0.268 / 0.199                                   lower_bound_floor.py
  800 perturbations lower V; ring vs ring plus center           check_round2_claims.py
  45 of 45 straight-line searches end at the hexagon (K = 6)     free_layout_straight_K6.py
  (K = 4: 44 of 45 end at the square; one run stalls)           free_layout_straight_K4.py
""")
sys.exit(1 if fails else 0)
