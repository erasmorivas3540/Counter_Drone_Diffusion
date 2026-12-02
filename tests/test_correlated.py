"""Correlated-maneuver simulator (cdd.correlated): its two limits and its bookkeeping.

sigma_v -> 0 must give straight flight exactly; tau far below the time step must give the
Brownian model (checked against the PDE on the rung 5 case); and detections drawn as
events must agree with the survival-weight estimate.
"""
from dataclasses import replace

import numpy as np
import pytest
from conftest import Z_MAX, on_circle
from test_properties import straight_line_u

from cdd import solve
from cdd.correlated import ou_step_moments, simulate_u_ou


def test_step_moments_limits():
    sv, tau = 1.3, 0.2
    e, m, a, b, c = ou_step_moments(1e4 * tau, sv, tau)      # long step: Brownian
    h = 1e4 * tau
    assert e == pytest.approx(0.0, abs=1e-300) and a == pytest.approx(sv)
    assert b * b + c * c == pytest.approx(2 * sv**2 * tau * h - 3 * sv**2 * tau**2, rel=1e-12)
    e, m, a, b, c = ou_step_moments(1e-6 * tau, sv, tau)     # short step: straight
    assert m == pytest.approx(1e-6 * tau, rel=1e-6)
    assert b * b + c * c == pytest.approx(2.0 / 3.0 * sv**2 * (1e-6 * tau)**3 / tau, rel=1e-5)


def test_step_moments_series_branch_is_continuous():
    sv, tau = 0.7, 1.0
    lo = ou_step_moments(tau * (1e-2 - 1e-9), sv, tau)
    hi = ou_step_moments(tau * (1e-2 + 1e-9), sv, tau)
    assert np.allclose(lo, hi, rtol=1e-6, atol=0.0)


def test_step_moments_match_a_fine_simulation():
    """The joint law of (U at the end of a step, distance moved) against 2,000 substeps."""
    h, sv, tau = 0.05, 1.3, 0.2
    e, m, a, b, c = ou_step_moments(h, sv, tau)
    rng = np.random.default_rng(1)
    n, sub = 100_000, 2_000
    dt = h / sub
    u, dist = np.zeros(n), np.zeros(n)
    f, s = np.exp(-dt / tau), sv * np.sqrt(1 - np.exp(-2 * dt / tau))
    for _ in range(sub):
        new = u * f + s * rng.standard_normal(n)
        dist += 0.5 * (u + new) * dt
        u = new
    assert u.var() == pytest.approx(a * a, rel=0.02)
    assert dist.var() == pytest.approx(b * b + c * c, rel=0.02)
    assert np.cov(u, dist)[0, 1] == pytest.approx(a * b, rel=0.02)


def test_straight_flight_limit(ring_scenario):
    """sigma_v = 0: the maneuver velocity stays 0 and the UAV flies straight in. The last
    step is charged only up to the site edge, so the error is second order in the step."""
    no_noise = replace(ring_scenario, sigma=0.0)
    for angle in (0.0, np.pi / 8, np.pi / 4):
        exact = straight_line_u(no_noise, 4.5, angle)
        err = [simulate_u_ou(on_circle(4.5, angle), ring_scenario, sigma_v=0.0, tau=1.0,
                             dt=dt, n_paths=2).estimate - exact for dt in (1e-2, 5e-3)]
        assert abs(err[1]) < 1e-6
        assert 3.0 < err[0] / err[1] < 5.0


def test_starting_inside_site_returns_one(ring_scenario):
    assert simulate_u_ou([0.1, 0.1], ring_scenario, sigma_v=1.0, tau=0.5).estimate == 1.0


def test_input_checks(ring_scenario):
    with pytest.raises(ValueError):
        simulate_u_ou([3.0, 0.0], ring_scenario, sigma_v=1.0, tau=0.0)
    with pytest.raises(ValueError):
        simulate_u_ou([3.0, 0.0], ring_scenario, sigma_v=1.0, tau=1.0, start="moving")


@pytest.fixture(scope="module")
def pde(ring_scenario):
    return solve(ring_scenario, nr=200, ntheta=256)


@pytest.mark.slow
@pytest.mark.parametrize("angle, seed", [(0.0, 0), (np.pi / 4, 1)])
def test_brownian_limit_matches_pde(ring_scenario, pde, angle, seed):
    """tau far below the step, sigma_v^2 tau = D: the steps are Brownian increments."""
    tau = 1e-6
    sv = np.sqrt(ring_scenario.D / tau)
    x = on_circle(4.5, angle)
    res = simulate_u_ou(x, ring_scenario, sigma_v=sv, tau=tau, dt=1e-2, n_paths=50_000,
                        seed=seed)
    assert res.timed_out < 1e-3
    assert abs(res.z_score(float(pde(x)[0]))) < Z_MAX, (res, float(pde(x)[0]))


@pytest.mark.slow
def test_detections_as_events_match_pde(ring_scenario, pde):
    tau = 1e-6
    sv = np.sqrt(ring_scenario.D / tau)
    x = on_circle(4.5, np.pi / 4)
    res = simulate_u_ou(x, ring_scenario, sigma_v=sv, tau=tau, dt=1e-2, n_paths=50_000,
                        seed=5, events=True)
    assert abs(res.z_score(float(pde(x)[0]))) < Z_MAX, (res, float(pde(x)[0]))


@pytest.mark.slow
def test_persistence_lowers_the_chance_here(ring_scenario, pde):
    """At fixed D, a correlation time of 0.3 (straight legs of 0.39 footprints) makes the
    UAV easier to catch than the Brownian model says on this case."""
    tau = 0.3
    sv = np.sqrt(ring_scenario.D / tau)
    x = on_circle(4.5, np.pi / 4)
    res = simulate_u_ou(x, ring_scenario, sigma_v=sv, tau=tau, dt=5e-3, n_paths=20_000,
                        seed=3)
    assert res.estimate + res.half_width < float(pde(x)[0]) - 0.02
