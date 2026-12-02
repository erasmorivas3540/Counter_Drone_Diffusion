"""UAVs with no random drift: detection probabilities, and the best ring when part of
the traffic flies straight.

Setting of Section 6: six sensors on a ring of radius a, response line d = 2, area edge
R = 6.5, Da = 1, lengths in footprints. Four UAV types:

    straight     no random part (sigma = 0): flies straight in at speed v;
    directed     Pe = 20;   mixed  Pe = 2;   wandering  Pe = 0.5   (Brownian, as before).

For each ring radius the script records the probability of detection Pd = 1 - u
for each type, both when the UAV picks its best entry point (worst case for the
defender, the paper's criterion) and when it enters at a uniformly random point.

Mixed traffic: if a share f of the UAVs fly straight and the rest are of one Brownian
type, the share detected at ring a is f Pd_straight(a) + (1 - f) Pd_type(a). The script
finds the ring that maximizes it for f = 0, 0.1, ..., 1, and the minimax-regret ring:
the radius whose largest shortfall from any type's own best ring is smallest.

Run:  PYTHONPATH=src python experiments/straight_mix.py           (about 5 minutes)
      PYTHONPATH=src python experiments/straight_mix.py --reuse   (reuse the saved curves)
Writes results/straight_mix_curves.csv, results/straight_mix_best.csv,
results/straight_mix_regret.csv and results/straight_mix_table.csv (each type's detection
probability at each type's own best ring and at the minimax-regret ring).
"""
from __future__ import annotations

import csv
import sys
import time
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize_scalar

sys.path.insert(0, str(Path(__file__).resolve().parent))
from real_world_mapping import D_RHO, K, R_RHO, straight_exposure  # noqa: E402
from q3_best_ring import ROOT  # noqa: E402

from cdd import Scenario, ring_sensors, solve  # noqa: E402

DA = 1.0
BROWNIAN = {"directed": 20.0, "mixed": 2.0, "wandering": 0.5}
RADII = np.round(np.arange(1.5, 5.501, 0.05), 3)
SHARES = np.round(np.arange(0.0, 1.0001, 0.1), 2)


def straight_u(a: float) -> tuple[float, float]:
    """Straight flight: (u at the best entry = midway between sensors, u averaged over entry)."""
    th = np.linspace(0.0, np.pi / K, 241)                       # one symmetric sector
    u = np.exp(-DA * np.array([straight_exposure(a, t) for t in th]))
    avg = np.trapezoid(u, th) / (np.pi / K)
    return float(np.exp(-DA * straight_exposure(a, np.pi / K))), float(avg)


def brownian_u(a: float, pe: float) -> tuple[float, float]:
    scn = Scenario(r0=D_RHO, R=R_RHO, v=1.0, sigma=np.sqrt(2.0 / pe), lam0=DA, rho=1.0,
                   sensors=ring_sensors(K, a), kernel="gaussian", outer="reflect")
    edge = solve(scn, nr=400, ntheta=264).u[-1]
    return float(edge.max()), float(edge.mean())


def curves():
    rows = []
    t0 = time.time()
    for a in RADII:
        row = {"ring_radius": a}
        row["u_worst_straight"], row["u_avg_straight"] = straight_u(a)
        for name, pe in BROWNIAN.items():
            row[f"u_worst_{name}"], row[f"u_avg_{name}"] = brownian_u(a, pe)
        rows.append(row)
        print(f"a = {a:.2f}: " + ", ".join(f"{k[8:]} {v:.4f}" for k, v in row.items()
                                           if k.startswith("u_worst")) +
              f"  ({time.time() - t0:.0f} s)", flush=True)
    return rows


def best_of(spline: CubicSpline) -> tuple[float, float]:
    """Radius and value of the largest detection probability on the scanned range."""
    grid = np.linspace(RADII[0], RADII[-1], 4001)
    i = int(np.argmax(spline(grid)))
    lo, hi = grid[max(i - 1, 0)], grid[min(i + 1, grid.size - 1)]
    res = minimize_scalar(lambda x: -float(spline(x)), bounds=(lo, hi), method="bounded",
                          options={"xatol": 1e-6})
    return float(res.x), float(-res.fun)


def write(rows, name):
    with open(ROOT / "results" / name, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"saved results/{name}")


def main(reuse: bool = False):
    path = ROOT / "results" / "straight_mix_curves.csv"
    if reuse and path.exists():
        with open(path) as f:
            rows = [{k: float(x) for k, x in r.items()} for r in csv.DictReader(f)]
        assert np.allclose([r["ring_radius"] for r in rows], RADII)
    else:
        rows = curves()
        write(rows, "straight_mix_curves.csv")
    types = ["straight", *BROWNIAN]
    pd = {(t, kind): CubicSpline(RADII, [1.0 - r[f"u_{kind}_{t}"] for r in rows])
          for t in types for kind in ("worst", "avg")}

    best = []
    for kind in ("worst", "avg"):
        own = {t: best_of(pd[(t, kind)]) for t in types}
        for partner in BROWNIAN:
            for f in SHARES:
                mix = CubicSpline(RADII, f * pd[("straight", kind)](RADII)
                                  + (1 - f) * pd[(partner, kind)](RADII))
                a, val = best_of(mix)
                best.append({"entry": kind, "partner": partner, "share_straight": f,
                             "best_ring": a, "pd_mix": val,
                             "pd_straight": float(pd[("straight", kind)](a)),
                             "pd_partner": float(pd[(partner, kind)](a)),
                             "partner_own_best_ring": own[partner][0],
                             "partner_own_best_pd": own[partner][1],
                             "straight_own_best_ring": own["straight"][0],
                             "straight_own_best_pd": own["straight"][1]})
                print(f"{kind:5s} {partner:9s} f = {f:.1f}: ring {a:.3f}, Pd mix {val:.4f}, "
                      f"straight {best[-1]['pd_straight']:.4f}, {partner} "
                      f"{best[-1]['pd_partner']:.4f}")
    write(best, "straight_mix_best.csv")

    regret = []
    grid = np.linspace(RADII[0], RADII[-1], 4001)
    for kind in ("worst", "avg"):
        own = {t: best_of(pd[(t, kind)]) for t in types}
        loss = np.array([own[t][1] - pd[(t, kind)](grid) for t in types])
        worst = loss.max(axis=0)
        i = int(np.argmin(worst))
        rec = {"entry": kind, "minimax_ring": float(grid[i]), "max_regret": float(worst[i]),
               "binding": "+".join(t for t, l in zip(types, loss[:, i]) if l > worst[i] - 1e-3)}
        for t in types:
            rec[f"own_best_ring_{t}"] = own[t][0]
            rec[f"own_best_pd_{t}"] = own[t][1]
            rec[f"pd_{t}_at_minimax"] = float(pd[(t, kind)](grid[i]))
            rec[f"regret_{t}"] = float(own[t][1] - pd[(t, kind)](grid[i]))
        regret.append(rec)
        print(f"{kind}: minimax-regret ring {grid[i]:.3f}, largest shortfall {worst[i]:.4f} "
              f"({rec['binding']})")
    write(regret, "straight_mix_regret.csv")

    table = []
    for kind, rec in zip(("worst", "avg"), regret):
        rings = [(f"best for {t}", rec[f"own_best_ring_{t}"]) for t in types]
        rings.append(("minimax regret", rec["minimax_ring"]))
        for label, a in rings:
            row = {"entry": kind, "ring": label, "ring_radius": a}
            for t in types:
                row[f"pd_{t}"] = float(pd[(t, kind)](a))
            table.append(row)
    write(table, "straight_mix_table.csv")


if __name__ == "__main__":
    main(reuse="--reuse" in sys.argv)
