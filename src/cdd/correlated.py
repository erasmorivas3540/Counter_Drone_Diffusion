"""Correlated maneuvers: the UAV's maneuver velocity is an Ornstein-Uhlenbeck process.

Motion:
    dX = (-v X/|X| + U) dt
    dU = -U/tau dt + sigma_v sqrt(2/tau) dW

U is the maneuver velocity: Gaussian with spread sigma_v in each component, forgetting
its past over the correlation time tau (Singer's maneuver model). Over times much
longer than tau the position spreads like Brownian motion with D = sigma_v^2 tau per
component (Uhlenbeck and Ornstein 1930), which is the model of cdd.montecarlo and
cdd.pde. Over shorter times the UAV flies nearly straight. So, at a fixed D:

    tau -> 0         recovers Brownian motion with drift (the main model);
    sigma_v -> 0     recovers straight flight at speed v (the straight-line model).

Steps use the exact joint Gaussian law of U and of its integral over the step, so the
maneuver part has no time-step error at any tau; the pull toward the site uses an
explicit step. Detection and the outer edge follow cdd.montecarlo.simulate_u: trapezoid
hazard and mirror reflection at R (the radial part of U is reversed, a specular bounce).
Arrival inside a step is caught by testing the straight chord between the step's ends
against the site disk; the hazard is then charged only up to the point where the chord
crosses the site edge. A Brownian-bridge test that uses the diffusion left inside the
step catches the remaining crossings, charged half the step's hazard as in simulate_u;
it matters only when tau is much shorter than the step, where the path is Brownian on
the step's scale.

Two estimators:
    weights (default): each path carries its survival chance exp(-integral of kappa);
    events:            each path draws an exponential threshold and is detected when the
                       accumulated hazard passes it, so the estimate is the share of
                       paths that arrive undetected. Same mean, larger variance; it checks
                       the weight bookkeeping against detections simulated as events.
"""
from __future__ import annotations

import numpy as np

from .model import Scenario
from .montecarlo import MCResult


def ou_step_moments(h: float, sigma_v: float, tau: float) -> tuple[float, float, float, float]:
    """Per-component law of one OU step of length h, given the velocity U_n at its start.

    U_{n+1} = e U_n + xi1 and (integral of U over the step) = m U_n + xi2, where
    (xi1, xi2) is Gaussian with Var xi1 = sigma_v^2 (1 - e^2),
    Var xi2 = sigma_v^2 tau^2 (2x - 3 + 4e - e^2) and Cov = sigma_v^2 tau (1 - e)^2,
    x = h / tau, e = exp(-x), m = tau (1 - e). Returns e, m and the Cholesky factors
    a, b, c with xi1 = a Z1, xi2 = b Z1 + c Z2 for independent standard normals Z1, Z2.
    """
    x = h / tau
    e = np.exp(-x)
    m = -tau * np.expm1(-x)                               # tau (1 - e^{-x})
    A = sigma_v**2 * (-np.expm1(-2.0 * x))
    if x < 1e-2:                                          # avoid cancellation
        g = x**3 * (2.0 / 3.0 - x / 2.0 + 7.0 * x**2 / 30.0 - x**3 / 12.0)
    else:
        g = 2.0 * x - 3.0 + 4.0 * e - e * e
    B = sigma_v**2 * tau**2 * g
    C = sigma_v**2 * tau * np.expm1(-x) ** 2
    a = np.sqrt(A)
    b = C / a if a > 0 else 0.0
    c = np.sqrt(max(B - b * b, 0.0))
    return e, m, a, b, c


def _chord_hits_disk(p_old: np.ndarray, p_new: np.ndarray, r0: float) -> np.ndarray:
    """True where the straight segment from p_old to p_new comes within r0 of the origin."""
    d = p_new - p_old
    dd = (d * d).sum(axis=1)
    t = np.clip(-(p_old * d).sum(axis=1) / np.maximum(dd, 1e-300), 0.0, 1.0)
    closest = p_old + t[:, None] * d
    return (closest * closest).sum(axis=1) <= r0 * r0


def simulate_u_ou(x0, scn: Scenario, sigma_v: float, tau: float, dt: float = 5e-3,
                  n_paths: int = 20_000, seed: int = 0, t_max: float | None = None,
                  w_min: float = 1e-12, events: bool = False,
                  start: str = "stationary") -> MCResult:
    """Estimate u(x0), the chance of reaching the site undetected, under OU maneuvers.

    scn supplies the geometry, the closing speed v and the sensors; scn.sigma is not
    used (the maneuvers are set by sigma_v and tau). start = "stationary" draws the
    initial maneuver velocity from its long-run law N(0, sigma_v^2 I); "zero" starts it
    at 0. Paths still travelling at t_max count as not arriving (MCResult.timed_out).
    """
    if tau <= 0 or sigma_v < 0:
        raise ValueError("need tau > 0 and sigma_v >= 0")
    if start not in ("stationary", "zero"):
        raise ValueError("start must be 'stationary' or 'zero'")
    rng = np.random.default_rng(seed)
    x0 = np.asarray(x0, dtype=float).reshape(2)
    if np.hypot(x0[0], x0[1]) <= scn.r0:
        return MCResult(1.0, 0.0, n_paths, 0.0)
    if t_max is None:
        travel = (scn.R - scn.r0) / scn.v if scn.v > 0 else scn.R**2 / max(sigma_v**2 * tau, 1e-12)
        t_max = 5.0 * travel + 20.0
    reflect = scn.outer == "reflect"
    e, m, a, b, c = ou_step_moments(dt, sigma_v, tau)
    d_bridge = (b * b + c * c) / (2.0 * dt)               # diffusion left inside a step
    bridge = d_bridge > 1e-12

    pos = np.tile(x0, (n_paths, 1))
    vel = (sigma_v * rng.standard_normal((n_paths, 2)) if start == "stationary"
           else np.zeros((n_paths, 2)))
    r_old = np.hypot(pos[:, 0], pos[:, 1])
    hazard = np.zeros(n_paths)                            # accumulated integral of kappa
    thresh = rng.exponential(size=n_paths) if events else None
    k_old = scn.detection_rate(pos)
    total = total_sq = 0.0
    for _ in range(int(np.ceil(t_max / dt))):
        n = hazard.size
        if n == 0:
            break
        z1 = rng.standard_normal((n, 2))
        z2 = rng.standard_normal((n, 2))
        p_new = (pos * (1.0 - scn.v * dt / r_old)[:, None]
                 + m * vel + b * z1 + c * z2)
        v_new = e * vel + a * z1
        r_new = np.hypot(p_new[:, 0], p_new[:, 1])
        keep = np.ones(n, dtype=bool)

        left = r_new > scn.R
        if left.any():
            if reflect:
                mirrored = 2.0 * scn.R - r_new[left]
                p_new[left] *= (mirrored / r_new[left])[:, None]
                r_new[left] = mirrored
                nrm = p_new[left] / r_new[left][:, None]
                vr = (v_new[left] * nrm).sum(axis=1)
                v_new[left] -= (2.0 * np.maximum(vr, 0.0))[:, None] * nrm
            else:
                keep &= ~left

        k_new = scn.detection_rate(p_new)
        step = 0.5 * (k_old + k_new) * dt
        crossed = ((r_new <= scn.r0) | _chord_hits_disk(pos, p_new, scn.r0)) & keep
        hit = crossed.copy()
        if bridge:
            gap = (r_old - scn.r0) * np.maximum(r_new - scn.r0, 0.0)
            hit |= rng.random(n) < np.exp(-gap / (d_bridge * dt))
        hit &= keep
        if hit.any():
            h_arr = hazard[hit] + 0.5 * step[hit]           # bridge hits: half-step refund
            chord = crossed[hit]
            if chord.any():                                 # chord hits: charge the hazard
                p0 = pos[hit][chord]                        # up to the crossing point only
                seg = p_new[hit][chord] - p0
                qa = (seg * seg).sum(axis=1)
                qb = 2.0 * (p0 * seg).sum(axis=1)
                qc = (p0 * p0).sum(axis=1) - scn.r0**2
                root = np.sqrt(np.maximum(qb * qb - 4.0 * qa * qc, 0.0))
                frac = np.clip((-qb - root) / np.maximum(2.0 * qa, 1e-300), 0.0, 1.0)
                k_cross = scn.detection_rate(p0 + frac[:, None] * seg)
                h_arr[chord] = (hazard[hit][chord]
                                + 0.5 * (k_old[hit][chord] + k_cross) * frac * dt)
            done = (h_arr <= thresh[hit]).astype(float) if events else np.exp(-h_arr)
            total += float(done.sum())
            total_sq += float((done**2).sum())

        hazard = hazard + step
        alive = hazard <= thresh if events else np.exp(-hazard) >= w_min
        keep &= ~hit & alive
        pos, vel, r_old, k_old, hazard = (p_new[keep], v_new[keep], r_new[keep],
                                          k_new[keep], hazard[keep])
        if events:
            thresh = thresh[keep]

    mean = total / n_paths
    var = max(total_sq - n_paths * mean**2, 0.0) / (n_paths - 1)
    return MCResult(estimate=mean, half_width=float(1.96 * np.sqrt(var / n_paths)),
                    n_paths=n_paths, timed_out=hazard.size / n_paths)
