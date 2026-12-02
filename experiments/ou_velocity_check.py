"""Correlated maneuvers: how far do the Brownian-model answers move when the UAV's
maneuver velocity has memory?

The main model treats maneuvers as Brownian motion. A more realistic maneuver model
(Singer 1970) gives the UAV a maneuver velocity U that wanders as an Ornstein-Uhlenbeck
process with spread sigma_v and correlation time tau; its position spreads like Brownian
motion with D = sigma_v^2 tau only over times much longer than tau. This script reruns
the paper's cases with that model (cdd.correlated.simulate_u_ou). Dimensionless units as
in the paper: lengths in footprints rho, time in rho / v, so

    sigma_v' = sigma_v / v,   tau' = tau v / rho,   D' = sigma_v'^2 tau' = 1 / Pe,
    persistence length  l' = sigma_v' tau' = sigma_v tau / rho  (straight-leg length in footprints).

Part A (persistence sweep): the three UAV types (Pe = 0.5, 2, 20) at their best rings
    (six sensors, d = 2, R = 6.5, Da = 1), entering midway between sensors, with D held
    fixed and tau' from 0.01 to 30. tau' -> 0 is the Brownian model; tau' -> infinity at
    fixed D is straight flight.
Part B (scenarios): the seven real-world scenarios of Section 9, with their own sigma_v and
    tau (measured from PX4 flight logs). For each: the UAV's chance at the Brownian model's best ring and at the
    straight-line ring; a scan for the best ring under correlated maneuvers; the cost of
    using the Brownian ring instead; and mean flight times.
Part C (detections as events): the same chances estimated by simulating each detection as
    the first event of a Poisson process along the path, rather than by survival weights.
Part E (best ring against persistence): for the wandering and mixed types, the best ring
    under correlated maneuvers as the persistence length grows at fixed D, from near the
    Brownian ring toward the straight-line ring.
Part F (approach to the Brownian limit): Part A's three types at shorter correlation
    times, tau' = 0.0025 and 0.005, to show the gap to the Brownian value closing in
    proportion to the persistence length.
Part D (Question 1 again): regime-map cases (six sensors on a ring of radius 2.5 around a
    site of radius 0.5, edge at 5) where Brownian maneuvering helps or hurts the UAV most,
    rerun with correlation times tau' = 0.1, 1 and 10 at the same D.

Run:  PYTHONPATH=src python experiments/ou_velocity_check.py            (about 30 minutes)
      PYTHONPATH=src python experiments/ou_velocity_check.py --part A   (one part only)
Writes results/ou_persistence_sweep.csv, results/ou_scenarios.csv,
results/ou_scenario_scan.csv, results/ou_event_check.csv, results/ou_regime_check.csv,
results/ou_best_ring_sweep.csv, results/ou_best_ring_scan.csv and
results/ou_brownian_limit.csv.
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from real_world_mapping import (A_STRAIGHT, D_RHO, K, R_RHO, mean_flight_time,  # noqa: E402
                                straight_exposure)
from q3_best_ring import ROOT  # noqa: E402

from cdd import Scenario, ring_sensors, solve  # noqa: E402
from cdd.correlated import simulate_u_ou  # noqa: E402

MID = np.pi / K                                   # entry midway between two sensors
TYPES = {"wandering": (0.5, 4.027), "mixed": (2.0, 3.254), "directed": (20.0, 2.598)}
TAUS = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0)
# id, label, v (m/s), rho (m), sigma_v (m/s), tau (s), time to actionable detection (s);
# the same inputs as real_world_mapping.py (maneuver statistics measured from PX4 flight logs)
SCENARIOS = [
    ("1", "direct approach, radar, open terrain", 15, 1000, 1.0, 3.2, 5),
    ("2", "direct approach, radar, clutter", 15, 1000, 1.0, 3.2, 60),
    ("3", "weaving, radar, clutter", 10, 1000, 6.4, 4.5, 60),
    ("4", "slow weaving, EO/IR", 8, 375, 6.4, 4.5, 10),
    ("5", "searching, EO/IR", 3, 375, 6.9, 16.0, 10),
    ("6", "searching, acoustic", 3, 30, 6.9, 16.0, 2),
    ("7", "slow weaving, acoustic", 8, 30, 6.4, 4.5, 2),
]
OLD_IDS = {"1": "A1", "2": "A2", "3": "A3", "4": "D1", "5": "D2", "6": "E1", "7": "E2"}
SCAN = np.arange(1.75, 5.26, 0.25)


def ring_scenario(a: float, da: float, pe: float = 2.0, kernel: str = "gaussian") -> Scenario:
    return Scenario(r0=D_RHO, R=R_RHO, v=1.0, sigma=np.sqrt(2.0 / pe), lam0=da, rho=1.0,
                    sensors=ring_sensors(K, a), kernel=kernel, outer="reflect")


def entry(theta: float) -> np.ndarray:
    return R_RHO * np.array([np.cos(theta), np.sin(theta)])


def u_straight(a: float, da: float, theta: float = MID) -> float:
    return float(np.exp(-da * straight_exposure(a, theta)))


def u_pde(a: float, da: float, pe: float, theta: float = MID) -> float:
    return float(solve(ring_scenario(a, da, pe), nr=400, ntheta=264)(entry(theta))[0])


def step_size(tau: float) -> float:
    """At least five steps per correlation time; the Brownian-limit runs (tau far below
    any step) use the standard step, where the exact OU update is already Brownian."""
    return 5e-3 if tau < 1e-4 else min(5e-3, tau / 5.0)


def ou(a, da, sv, tau, n=20_000, seed=0, theta=MID, events=False, w_min=1e-30):
    dt = step_size(tau)
    return simulate_u_ou(entry(theta), ring_scenario(a, da), sigma_v=sv, tau=tau, dt=dt,
                         n_paths=n, seed=seed, events=events, w_min=w_min)


def ou_flight_time(sv, tau, n=20_000, seed=0, eps=1e-4):
    """Mean time to the response line: with a uniform hazard eps, u = E exp(-eps T)."""
    res = simulate_u_ou(entry(MID), ring_scenario(3.0, eps, kernel="uniform"), sigma_v=sv,
                        tau=tau, dt=step_size(tau), n_paths=n, seed=seed)
    return -np.log(res.estimate) / eps


def write(rows, name):
    with open(ROOT / "results" / name, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"saved results/{name}", flush=True)


def part_a():
    rows = []
    for name, (pe, a) in TYPES.items():
        u_b, u_s = u_pde(a, 1.0, pe), u_straight(a, 1.0)
        print(f"{name}: ring {a}, Brownian {u_b:.4f}, straight {u_s:.4f}", flush=True)
        for i, tau in enumerate(TAUS):
            sv = np.sqrt(1.0 / (pe * tau))                     # D' = 1 / Pe held fixed
            t0 = time.time()
            res = ou(a, 1.0, sv, tau, seed=100 + i)
            rows.append({"type": name, "Pe": pe, "Da": 1.0, "ring_radius": a, "tau": tau,
                         "sigma_v": sv, "persistence_length": sv * tau,
                         "u_ou": res.estimate, "half_width": res.half_width,
                         "u_brownian": u_b, "u_straight": u_s,
                         "ratio_to_brownian": res.estimate / u_b, "timed_out": res.timed_out})
            print(f"  tau' {tau:6.2f}  l' {sv * tau:6.3f}  u {res.estimate:.4f} +- "
                  f"{res.half_width:.4f}  ({time.time() - t0:.0f} s)", flush=True)
    write(rows, "ou_persistence_sweep.csv")


def _refine(scan, vals):
    """Vertex of the parabola through the best scanned point and its two neighbours."""
    i = int(np.clip(np.argmin(vals), 1, len(scan) - 2))
    x, y = scan[i - 1:i + 2], np.asarray(vals[i - 1:i + 2])
    c2, c1, _ = np.polyfit(x, y, 2)
    return float(np.clip(-c1 / (2 * c2), x[0], x[2])) if c2 > 0 else float(scan[np.argmin(vals)])


def part_b():
    with open(ROOT / "results" / "real_world_mapping.csv") as f:
        old = {r["id"]: {k: (float(x) if k not in ("id", "drone", "sensor", "method") else x)
                         for k, x in r.items()} for r in csv.DictReader(f)}
    rows, scan_rows = [], []
    for sid, label, v, rho, sv, tau, t_det in SCENARIOS:
        t0 = time.time()
        svp, taup, da = sv / v, tau * v / rho, rho / (t_det * v)
        pe = v * rho / (sv**2 * tau)
        rec = old[OLD_IDS[sid]]
        a_b = rec["best_ring_radius_m"] / rho
        # scan for the best ring under correlated maneuvers (common random numbers)
        vals = [ou(a, da, svp, taup, seed=11).estimate for a in SCAN]
        for a, val in zip(SCAN, vals):
            scan_rows.append({"id": sid, "ring_radius": a, "ring_radius_m": a * rho, "u_ou": val})
        a_o = _refine(SCAN, vals)
        # final values: fresh seed, more paths, same seed across the three rings
        n = 50_000
        fin = {key: ou(a, da, svp, taup, n=n, seed=12) for key, a in
               (("ou_ring", a_o), ("brownian_ring", a_b), ("straight_ring", A_STRAIGHT))}
        side = ou(a_b, da, svp, taup, n=n, seed=13, theta=0.0)       # entry over a sensor
        t_ou = ou_flight_time(svp, taup, seed=14)
        rows.append({
            "id": sid, "label": label, "Pe": pe, "Da": da, "tau": taup, "sigma_v": svp,
            "persistence_length": svp * taup, "persistence_length_m": sv * tau,
            "brownian_ring": a_b, "brownian_ring_m": a_b * rho,
            "u_brownian_at_brownian_ring": rec["drone_chance_best_ring"],
            "u_brownian_at_straight_ring": rec["drone_chance_straight_line_ring"],
            "u_ou_at_brownian_ring": fin["brownian_ring"].estimate,
            "hw_ou_at_brownian_ring": fin["brownian_ring"].half_width,
            "u_ou_at_straight_ring": fin["straight_ring"].estimate,
            "hw_ou_at_straight_ring": fin["straight_ring"].half_width,
            "ou_ring": a_o, "ou_ring_m": a_o * rho,
            "u_ou_at_ou_ring": fin["ou_ring"].estimate,
            "hw_ou_at_ou_ring": fin["ou_ring"].half_width,
            "u_ou_brownian_ring_sensor_entry": side.estimate,
            "u_straight_flight_at_brownian_ring": u_straight(a_b, da),
            "u_straight_flight_at_straight_ring": u_straight(A_STRAIGHT, da),
            "flight_time_brownian_s": mean_flight_time(1.0 / pe) * rho / v,
            "flight_time_ou_s": t_ou * rho / v,
            "flight_time_straight_s": (R_RHO - D_RHO) * rho / v,
        })
        r = rows[-1]
        print(f"{sid}: Pe {pe:.3g} Da {da:.3g} l' {svp * taup:.3g} | Brownian ring {a_b:.2f}: "
              f"Brownian {r['u_brownian_at_brownian_ring']:.4g}, OU {r['u_ou_at_brownian_ring']:.4g}"
              f" | OU ring {a_o:.2f}: OU {r['u_ou_at_ou_ring']:.4g} | straight ring OU "
              f"{r['u_ou_at_straight_ring']:.4g} | T {r['flight_time_brownian_s']:.0f}/"
              f"{r['flight_time_ou_s']:.0f} s ({time.time() - t0:.0f} s)", flush=True)
    write(rows, "ou_scenarios.csv")
    write(scan_rows, "ou_scenario_scan.csv")


def part_c():
    """Weights versus detections drawn as events, against the PDE and closed form."""
    rows = []
    cases = [("straight flight", None, 2.598, 1.0, 0.0, 1.0),
             ("Brownian limit, mixed", 2.0, 3.254, 1.0, np.sqrt(0.5 / 1e-6), 1e-6),
             ("Brownian limit, mixed, straight-line ring", 2.0, A_STRAIGHT, 1.0,
              np.sqrt(0.5 / 1e-6), 1e-6),
             ("Brownian limit, wandering", 0.5, 4.027, 1.0, np.sqrt(2.0 / 1e-6), 1e-6),
             ("correlated, sigma_v' = 1, tau' = 0.27", None, 883.5 / 300, 3.75, 1.0, 10 * 8 / 300)]
    for i, (name, pe, a, da, sv, tau) in enumerate(cases):
        if sv == 0.0:
            ref, ref_name = u_straight(a, da), "closed form"
        elif pe is not None:
            ref, ref_name = u_pde(a, da, pe), "PDE"
        else:
            ref, ref_name = np.nan, "none"
        wts = ou(a, da, sv, tau, n=100_000, seed=200 + i)
        evs = ou(a, da, sv, tau, n=100_000, seed=300 + i, events=True)
        rows.append({"case": name, "ring_radius": a, "Da": da, "reference": ref,
                     "reference_method": ref_name,
                     "u_weights": wts.estimate, "hw_weights": wts.half_width,
                     "u_events": evs.estimate, "hw_events": evs.half_width,
                     "pd_events": 1.0 - evs.estimate,
                     "z_weights": wts.z_score(ref) if np.isfinite(ref) else np.nan,
                     "z_events": evs.z_score(ref) if np.isfinite(ref) else
                     (wts.estimate - evs.estimate) / np.hypot(wts.std_error, evs.std_error)})
        print(f"{name}: ref {ref:.4f} ({ref_name}) | weights {wts.estimate:.4f} +- "
              f"{wts.half_width:.4f} | events {evs.estimate:.4f} +- {evs.half_width:.4f}",
              flush=True)
    write(rows, "ou_event_check.csv")


def part_d():
    """Does maneuvering still help (or hurt) the UAV when maneuvers have memory?"""
    with open(ROOT / "results" / "regime_map.csv") as f:
        grid = [{k: float(x) for k, x in r.items()} for r in csv.DictReader(f)]
    cases = [(0.1, 1.292), (0.351, 0.774), (0.658, 1.292), (2.31, 0.278)]
    rows = []
    for j, (pe, da) in enumerate(cases):
        rec = min(grid, key=lambda r: abs(r["Pe"] - pe) + abs(r["Da"] - da))
        pe, da = rec["Pe"], rec["Da"]
        scn = Scenario(r0=0.5, R=5.0, v=1.0, sigma=1.0, lam0=da, rho=1.0,
                       sensors=ring_sensors(6, 2.5), kernel="gaussian", outer="reflect")
        for i, tau in enumerate((0.1, 1.0, 10.0)):
            sv = np.sqrt(1.0 / (pe * tau))
            best = None
            for theta in (0.0, np.pi / 6):
                res = simulate_u_ou(5.0 * np.array([np.cos(theta), np.sin(theta)]), scn,
                                    sigma_v=sv, tau=tau, dt=step_size(tau), n_paths=20_000,
                                    seed=400 + 10 * j + i, w_min=1e-30)
                if best is None or res.estimate > best.estimate:
                    best, best_theta = res, theta
            rows.append({"Pe": pe, "Da": da, "tau": tau, "sigma_v": sv,
                         "persistence_length": sv * tau, "u_ou_worst": best.estimate,
                         "half_width": best.half_width, "worst_entry_angle": best_theta,
                         "u_brownian_worst": rec["u_worst_random"],
                         "u_straight_worst": rec["u_worst_straight"],
                         "delta_brownian": rec["delta"],
                         "delta_ou": best.estimate - rec["u_worst_straight"]})
            print(f"Pe {pe:.3g} Da {da:.3g} tau' {tau:5.1f}: OU {best.estimate:.4f} +- "
                  f"{best.half_width:.4f} | Brownian {rec['u_worst_random']:.4f} | straight "
                  f"{rec['u_worst_straight']:.4f}", flush=True)
    write(rows, "ou_regime_check.csv")


def part_e():
    """Best ring under correlated maneuvers against the persistence length l' at fixed D."""
    rows, scan_rows = [], []
    radii = {"wandering": np.arange(2.0, 4.51, 0.25), "mixed": np.arange(2.0, 4.01, 0.2)}
    for name in ("wandering", "mixed"):
        pe, a_b = TYPES[name]
        for i, ell in enumerate((0.1, 0.2, 0.5, 1.0, 2.0, 5.0)):
            t0 = time.time()
            tau = pe * ell**2                      # l' = sigma_v' tau' with sigma_v'^2 tau' = 1/Pe
            sv = ell / tau
            vals = [ou(a, 1.0, sv, tau, seed=500 + i).estimate for a in radii[name]]
            for a, val in zip(radii[name], vals):
                scan_rows.append({"type": name, "persistence_length": ell, "ring_radius": a,
                                  "u_ou": val})
            a_o = _refine(radii[name], vals)
            fin = {key: ou(a, 1.0, sv, tau, n=40_000, seed=600 + i) for key, a in
                   (("ou", a_o), ("brownian", a_b), ("straight", A_STRAIGHT))}
            rows.append({"type": name, "Pe": pe, "persistence_length": ell, "tau": tau,
                         "sigma_v": sv, "ou_ring": a_o, "brownian_ring": a_b,
                         "straight_ring": A_STRAIGHT,
                         "shift": (a_o - A_STRAIGHT) / (a_b - A_STRAIGHT),
                         "u_ou_at_ou_ring": fin["ou"].estimate,
                         "u_ou_at_brownian_ring": fin["brownian"].estimate,
                         "u_ou_at_straight_ring": fin["straight"].estimate,
                         "hw": fin["ou"].half_width})
            r = rows[-1]
            print(f"{name} l' {ell:4.1f} (tau' {tau:.3g}): best ring {a_o:.2f} (shift "
                  f"{r['shift']:.2f}) u {r['u_ou_at_ou_ring']:.4f} | Brownian ring "
                  f"{r['u_ou_at_brownian_ring']:.4f} | straight ring "
                  f"{r['u_ou_at_straight_ring']:.4f} ({time.time() - t0:.0f} s)", flush=True)
    write(rows, "ou_best_ring_sweep.csv")
    write(scan_rows, "ou_best_ring_scan.csv")


def part_f():
    rows = []
    for name, (pe, a) in TYPES.items():
        u_b = u_pde(a, 1.0, pe)
        for i, tau in enumerate((0.0025, 0.005)):
            sv = np.sqrt(1.0 / (pe * tau))
            t0 = time.time()
            res = ou(a, 1.0, sv, tau, seed=700 + i)
            rows.append({"type": name, "Pe": pe, "ring_radius": a, "tau": tau, "sigma_v": sv,
                         "persistence_length": sv * tau, "u_ou": res.estimate,
                         "half_width": res.half_width, "u_brownian": u_b,
                         "ratio_to_brownian": res.estimate / u_b})
            print(f"{name} tau' {tau}: l' {sv * tau:.3f} u {res.estimate:.4f} +- "
                  f"{res.half_width:.4f} (Brownian {u_b:.4f}) ({time.time() - t0:.0f} s)",
                  flush=True)
    write(rows, "ou_brownian_limit.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["A", "B", "C", "D", "E", "F"], action="append")
    parts = ap.parse_args().part or ["A", "B", "C", "D", "E", "F"]
    for p in parts:
        {"A": part_a, "B": part_b, "C": part_c, "D": part_d, "E": part_e, "F": part_f}[p]()
