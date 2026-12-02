"""Camera-ready figures for the manuscript (Military Operations Research style).

Redraws every figure in the paper from the saved results, so no solver is rerun:
grayscale only (MOR prints in black and white), no titles (captions live in the paper),
300 dpi, one PDF and one PNG per figure, and the vehicle is called a UAV throughout.

    fig01_model_schematic   geometry, ring of sensors, straight and Brownian paths (new)
    fig02_validation        Monte Carlo z-scores, grid convergence, time-step bias
    fig03_regime_map        Q1 regime map and the straight-line shortcut error
    fig04_equal_time        Q2 equal-mean-time comparison
    fig05_gap_test          switching lines for layouts that share a sensor gap
    fig06_best_ring         best ring radius and the cost of straight-line planning
    fig07_adjoint_search    gradient-search layouts and every start against the ring
    fig08_switching         UAV's chance against sensor switching speed
    fig09_redundancy        sensors needed to offset downtime, Da = 1
    fig10_redundancy_da10   the same at Da = 10 (log scale)
    fig11_memory            correlated maneuvers: the UAV's chance and the best ring against
                            the persistence length

Run:  python experiments/paper_figures.py          (about 10 seconds)
Reads results/*.csv and results/validation.json; writes figures/paper/.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402,F401
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Circle  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = ROOT / "figures" / "paper"

plt.rcParams.update({
    "font.family": "serif", "mathtext.fontset": "cm", "font.size": 9,
    "axes.labelsize": 9, "legend.fontsize": 7.5, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.linewidth": 0.7, "lines.linewidth": 1.2, "savefig.dpi": 300,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.03, "legend.frameon": False,
})

# The three UAV types used in Sections 7-8 (Pe = v rho / D).
TYPES = {0.5: dict(name="wandering (Pe = 0.5)", marker="o", ls="-", color="0.0", mfc="0.0"),
         2.0: dict(name="mixed (Pe = 2)", marker="s", ls="--", color="0.35", mfc="white"),
         20.0: dict(name="directed (Pe = 20)", marker="^", ls=":", color="0.55", mfc="0.55")}


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png")
    plt.close(fig)
    print("wrote", OUT / name)


def log_axes(ax, xlabel=True, ylabel=True):
    ax.set_xscale("log")
    ax.set_yscale("log")
    if xlabel:
        ax.set_xlabel(r"Péclet number Pe  (more directed $\rightarrow$)")
    if ylabel:
        ax.set_ylabel("detection number Da")


# --------------------------------------------------------------------------- figure 1
def brownian_path(R=6.5, d=2.0, D=0.3, theta0=np.pi / 6, dt=1e-2, seed=0, tmax=40.0):
    """Brownian motion with unit drift toward the origin, reflecting at R, stopped at r = d."""
    rng = np.random.default_rng(seed)
    x = np.array([R * np.cos(theta0), R * np.sin(theta0)])
    pts, t = [x.copy()], 0.0
    while t < tmax:
        r = np.hypot(*x)
        x = x - x / r * dt + np.sqrt(2 * D * dt) * rng.standard_normal(2)
        r = np.hypot(*x)
        if r > R:                                  # mirror back inside the outer edge
            x *= (2 * R - r) / r
        t += dt
        pts.append(x.copy())
        if np.hypot(*x) <= d:
            break
    return np.array(pts), t


def fig_schematic():
    R, d, a, K = 6.5, 2.0, 3.25, 6
    theta0 = np.pi / K
    # pick a reproducible path that is visibly random but stays readable
    for seed in range(500):
        path, t = brownian_path(R=R, d=d, theta0=theta0, seed=seed)
        ang = np.unwrap(np.arctan2(path[:, 1], path[:, 0]))
        if 4.8 < t < 7.0 and 0.35 < np.ptp(ang) < 0.8 and np.hypot(*path[-1]) <= d:
            break
    fig, ax = plt.subplots(figsize=(5.9, 4.4))
    ax.add_patch(Circle((0, 0), R, fill=False, lw=1.6, color="k"))
    ax.add_patch(Circle((0, 0), d, facecolor="0.85", edgecolor="k", lw=1.0))
    ax.plot(0, 0, marker="*", ms=9, color="k")
    s = a * np.exp(2j * np.pi * np.arange(K) / K)
    for z in s:
        ax.add_patch(Circle((z.real, z.imag), 1.0, fill=False, lw=0.7, color="0.45"))
        ax.add_patch(Circle((z.real, z.imag), 2.0, fill=False, lw=0.6, color="0.6", ls=(0, (2, 2))))
        ax.plot(z.real, z.imag, "o", ms=5, color="k")
    ax.add_patch(Circle((0, 0), a, fill=False, lw=0.6, color="0.3", ls=(0, (6, 3))))
    e = R * np.exp(1j * theta0)
    ax.plot([e.real, d * np.cos(theta0)], [e.imag, d * np.sin(theta0)], color="k", lw=1.3,
            ls=(0, (5, 2)))
    ax.plot(path[:, 0], path[:, 1], color="0.25", lw=0.7)
    ax.plot(e.real, e.imag, marker="D", ms=6, color="k", zorder=5)
    kw = dict(fontsize=8, ha="left", va="center")
    ax.annotate("UAV's best entry point\n(midway between sensors)", xy=(e.real, e.imag),
                xytext=(4.4, 7.1), arrowprops=dict(arrowstyle="-", lw=0.6), **kw)
    ax.annotate("straight-line path", xy=(4.0 * np.cos(theta0), 4.0 * np.sin(theta0)),
                xytext=(7.2, 1.0), arrowprops=dict(arrowstyle="-", lw=0.6), **kw)
    mid = path[np.argmin(np.abs(np.hypot(path[:, 0], path[:, 1]) - 5.0))]
    ax.annotate("Brownian path\n(drift toward the site)", xy=(mid[0], mid[1]), xytext=(7.2, 3.6),
                arrowprops=dict(arrowstyle="-", lw=0.6), **kw)
    ax.annotate(r"outer edge $r = R$ (reflecting)", xy=(R * np.cos(-0.9), R * np.sin(-0.9)),
                xytext=(4.6, -6.9), arrowprops=dict(arrowstyle="-", lw=0.6), **kw)
    ax.annotate("arrival region $r \\leq r_0$\n(site and response zone)", xy=(-0.9, -1.2),
                xytext=(-10.0, -6.6), arrowprops=dict(arrowstyle="-", lw=0.6), **kw)
    ax.annotate(r"sensor $s_j$, footprints $\rho$ and $2\rho$", xy=(s[3].real, s[3].imag),
                xytext=(-10.2, 2.9), arrowprops=dict(arrowstyle="-", lw=0.6), **kw)
    ax.annotate("ring of radius $a$", xy=(a * np.cos(2.2), a * np.sin(2.2)), xytext=(-10.0, 5.9),
                arrowprops=dict(arrowstyle="-", lw=0.6), **kw)
    ax.set_xlim(-10.3, 11.6)
    ax.set_ylim(-7.6, 7.6)
    ax.set_aspect("equal")
    ax.axis("off")
    save(fig, "fig01_model_schematic")


# --------------------------------------------------------------------------- figure 2
def fig_validation():
    v = json.loads((RES / "validation.json").read_text())
    fig, axs = plt.subplots(1, 3, figsize=(6.8, 2.4), gridspec_kw=dict(wspace=0.55))
    ax = axs[0]
    labels, zs = [], []
    for rung, tag in (("rung1", "1"), ("rung2", "2"), ("rung3", "3"), ("rung5", "5")):
        for i, c in enumerate(v[rung]):
            labels.append(f"{tag}{'abc'[i]}")
            zs.append(c["z"])
    x = np.arange(len(zs))
    ax.axhspan(-1.96, 1.96, color="0.88", lw=0)
    ax.axhline(0, color="0.5", lw=0.6)
    ax.plot(x, zs, "o", color="k", ms=4)
    ax.set_xticks(x, labels, rotation=90)
    ax.set_ylim(-3, 3)
    ax.set_xlabel("rung and case")
    ax.set_ylabel(r"$z$ (reference $-$ Monte Carlo)")
    ax.set_title("(a) Monte Carlo against exact", fontsize=8.5)
    ax = axs[1]
    r4 = v["rung4"]
    nr = np.array(r4["nr"], float)
    ax.loglog(nr, r4["central"], "o-", color="k", ms=3.5, label=f"central ({r4['central_order']:.2f})")
    ax.loglog(nr, r4["upwind"], "s--", color="0.45", mfc="white", ms=3.5, label=f"upwind ({r4['upwind_order']:.2f})")
    ax.loglog(nr, 0.5 * r4["central"][0] * (nr / nr[0]) ** -2, color="0.7", lw=0.6)
    ax.loglog(nr, 0.5 * r4["upwind"][0] * (nr / nr[0]) ** -1, color="0.7", lw=0.6)
    ax.set_xlabel("radial grid points $n_r$")
    ax.set_ylabel("maximum error")
    ax.legend(loc="lower left", title="scheme (order)", title_fontsize=7)
    ax.set_xticks([25, 50, 100, 200, 400, 800], ["25", "50", "100", "200", "400", "800"])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_title("(b) PDE grid convergence", fontsize=8.5)
    ax = axs[2]
    sb = v["step_bias"]
    dt = np.array(sb["dt"])
    ax.errorbar(dt, sb["plain"], yerr=sb["plain_hw"], fmt="s--", color="0.45", mfc="white", ms=3.5,
                capsize=2, label="plain Euler")
    ax.errorbar(dt, sb["corrected"], yerr=sb["corrected_hw"], fmt="o-", color="k", ms=3.5, capsize=2,
                label="with corrections")
    ax.axhline(0, color="0.5", lw=0.6)
    ax.set_xscale("log")
    ax.set_xlabel(r"time step $\Delta t$")
    ax.set_ylabel("estimate $-$ exact")
    ax.legend(loc="lower left")
    ax.set_title("(c) simulator time-step bias", fontsize=8.5)
    save(fig, "fig02_validation")


# --------------------------------------------------------------------------- figures 3-5
def grid(df, col):
    pes, das = np.sort(df.Pe.unique()), np.sort(df.Da.unique())
    z = df.pivot_table(index="Pe", columns="Da", values=col).loc[pes, das].to_numpy()
    return pes, das, z


def delta_panel(ax, pes, das, delta, fig, label):
    """Grayscale map of a signed difference: darkness = size, hatching = negative."""
    vmax = max(delta.max(), 1e-9)
    shade = np.where(delta >= 0, delta / vmax, -delta / max(-delta.min(), 1e-9) * 0.45)
    m = ax.pcolormesh(pes, das, shade.T, cmap="Greys", vmin=0, vmax=1, shading="nearest")
    if delta.min() < 0:
        ax.contourf(pes, das, delta.T, levels=[delta.min() - 1, 0], colors="none", hatches=["////"])
        plt.rcParams["hatch.color"] = "0.35"
    ax.contour(pes, das, delta.T, levels=[0.0], colors="k", linewidths=1.6)
    log_axes(ax)
    cb = fig.colorbar(m, ax=ax, pad=0.02)
    ticks = [0, 0.25, 0.5, 0.75, 1.0]
    cb.set_ticks(ticks, labels=[f"{t * vmax:+.2f}" for t in ticks])
    cb.set_label(label)
    return cb


def fig_regime_map():
    df = pd.read_csv(RES / "regime_map.csv")
    pes, das, delta = grid(df, "delta")
    _, _, ratio = grid(df, "ratio")
    fig, axs = plt.subplots(1, 2, figsize=(6.8, 2.8), gridspec_kw=dict(wspace=0.38))
    delta_panel(axs[0], pes, das, delta, fig, r"$u_{\rm random} - u_{\rm straight}$")
    axs[0].text(0.03, 0.96, "(a)", transform=axs[0].transAxes, va="top",
                bbox=dict(fc="white", ec="none", pad=1))
    ax = axs[1]
    lr = np.clip(np.log10(ratio), 0, 2)
    m = ax.pcolormesh(pes, das, lr.T, cmap="Greys", vmin=0, vmax=2, shading="nearest")
    ax.contour(pes, das, ratio.T, levels=[1.1], colors="k", linewidths=1.2, linestyles="--")
    log_axes(ax, ylabel=False)
    cb = fig.colorbar(m, ax=ax, pad=0.02)
    cb.set_ticks(np.log10([1, 3, 10, 30, 100]), labels=["1", "3", "10", "30", r"$\geq$100"])
    cb.set_label(r"$u_{\rm random}\,/\,u_{\rm straight}$")
    ax.text(0.03, 0.96, "(b)", transform=ax.transAxes, va="top", bbox=dict(fc="white", ec="none", pad=1))
    save(fig, "fig03_regime_map")


def fig_equal_time():
    df = pd.read_csv(RES / "regime_equal_time.csv")
    pes, das, d_eq = grid(df, "delta_equal_time")
    fig, ax = plt.subplots(figsize=(3.6, 2.8))
    delta_panel(ax, pes, das, d_eq, fig, r"$u_{\rm random} - u_{\rm straight}$ (equal mean time)")
    save(fig, "fig04_equal_time")


def fig_gap_test():
    df = pd.read_csv(RES / "regime_gap_test.csv")
    styles = {4: "-", 5: (0, (6, 2, 1, 2)), 6: "--", 8: ":"}
    grays = {4: "0.0", 5: "0.3", 6: "0.3", 8: "0.0"}
    fig, axs = plt.subplots(1, 3, figsize=(6.8, 2.5), sharey=True, gridspec_kw=dict(wspace=0.12))
    for ax, (gap, gg) in zip(axs, df.groupby("gap")):
        for K, gk in gg.groupby("K"):
            pes, das, delta = grid(gk, "delta")
            cs = ax.contour(pes, das, delta.T, levels=[0.0], colors=grays[K], linewidths=1.3,
                            linestyles=[styles[K]])
            ax.plot([], [], color=grays[K], ls=styles[K], lw=1.3,
                    label=f"K = {K}, a = {gk.ring_radius.iloc[0]:.2f}")
            del cs
        log_axes(ax, xlabel=False, ylabel=(ax is axs[0]))
        ax.set_xlabel("Péclet number Pe" if ax is axs[1] else "Pe")
        ax.set_xlim(pes.min(), pes.max())
        ax.set_ylim(das.min(), das.max())
        ax.set_title(f"gap between neighbors {gap:g}" + r"$\,\rho$", fontsize=8.5)
        last = "$10^{2}$" if ax is axs[-1] else ""
        ax.set_xticks([0.1, 1, 10, 100], ["$10^{-1}$", "$10^{0}$", "$10^{1}$", last])
        ax.legend(loc="lower right" if gap > 3 else "upper left", handlelength=2.6)
    save(fig, "fig05_gap_test")


# --------------------------------------------------------------------------- figures 6-7
def fig_best_ring():
    df = pd.read_csv(RES / "q3_best_ring.csv")
    fig, axs = plt.subplots(2, 3, figsize=(6.8, 4.2), sharex=True,
                            gridspec_kw=dict(hspace=0.12, wspace=0.32))
    for j, d in enumerate((1.0, 2.0, 3.0)):
        sub = df[df.response_distance == d]
        top, bot = axs[0, j], axs[1, j]
        for pe, st in TYPES.items():
            s = sub[sub.Pe == pe].sort_values("K")
            top.plot(s.K, s.best_radius, ls=st["ls"], marker=st["marker"], color=st["color"],
                     mfc=st["mfc"], ms=4, label=st["name"])
            bot.plot(s.K, s.cost_of_straight_choice, ls=st["ls"], marker=st["marker"],
                     color=st["color"], mfc=st["mfc"], ms=4)
        s = sub[sub.Pe == 0.5].sort_values("K")
        top.plot(s.K, s.straight_line_radius, color="k", lw=0.8, marker="x", ms=4,
                 label="straight-line plan")
        top.axhline(d, color="0.6", lw=0.6)
        top.set_title(f"response distance d = {d:g}", fontsize=9)
        bot.set_xlabel("number of sensors K")
        top.set_ylim(0, 5.6)
        bot.set_ylim(0, 0.19)
        if j == 0:
            top.set_ylabel("best ring radius $a^*$")
            bot.set_ylabel("cost of straight-line plan")
            top.legend(loc="upper left", fontsize=6.5, handlelength=2.4)
    save(fig, "fig06_best_ring")


def parse_xy(text):
    return np.array([[float(v) for v in p.split(",")] for p in text.split()])


def fig_adjoint():
    starts = pd.read_csv(RES / "q3_adjoint_search.csv")
    best = pd.read_csv(RES / "q3_adjoint_best.csv")
    fig = plt.figure(figsize=(6.6, 4.4))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 0.85], hspace=0.35, wspace=0.1)
    for j, (pe, st) in enumerate(TYPES.items()):
        ax = fig.add_subplot(gs[0, j])
        row = best[best.Pe == pe].iloc[0]
        xy = parse_xy(row.sensors_xy)
        ring_r = float(np.mean(np.hypot(xy[:, 0], xy[:, 1])))
        ax.add_patch(Circle((0, 0), 6.5, fill=False, lw=1.0, color="k"))
        ax.add_patch(Circle((0, 0), 2.0, facecolor="0.85", edgecolor="k", lw=0.7))
        ax.add_patch(Circle((0, 0), ring_r, fill=False, lw=0.6, color="0.4", ls=(0, (4, 3))))
        ax.plot(xy[:, 0], xy[:, 1], "o", color="k", ms=4.5)
        ax.set_aspect("equal")
        ax.set_xlim(-6.8, 6.8)
        ax.set_ylim(-6.8, 6.8)
        ax.axis("off")
        ax.set_title(f"{st['name']}\nbest found u = {row.u_adjoint_best:.4f}", fontsize=8)
    ax = fig.add_subplot(gs[1, :])
    ax.axhspan(-5, 5, color="0.88", lw=0)
    ax.axhline(0, color="0.5", lw=0.6)
    rng = np.random.default_rng(1)
    for j, (pe, st) in enumerate(TYPES.items()):
        ring_u = float(best[best.Pe == pe].u_best_ring.iloc[0])
        s = starts[starts.Pe == pe]
        diff = (s.u_fine.to_numpy() - ring_u) * 1e4
        rand = s.start.str.startswith("random").to_numpy()
        x = j + 0.18 * rng.uniform(-1, 1, len(diff))
        ax.plot(x[rand], diff[rand], "o", color="k", ms=3, mfc="white", label="random start" if j == 0 else None)
        ax.plot(x[~rand], diff[~rand], "s", color="k", ms=3.2, label="ring or family start" if j == 0 else None)
    ax.set_xticks(range(3), [st["name"] for st in TYPES.values()])
    ax.set_ylabel(r"$u$ found $-$ best ring  ($\times 10^{-4}$)")
    ax.set_ylim(-6, 6)
    ax.legend(loc="upper right", ncols=2)
    ax.text(0.01, 0.95, "shaded: grid accuracy", transform=ax.transAxes, va="top", fontsize=7, color="0.3")
    save(fig, "fig07_adjoint_search")


# --------------------------------------------------------------------------- figures 8-10
def fig_switching():
    df = pd.read_csv(RES / "q4_downtime_switching.csv")
    fig, axs = plt.subplots(1, 3, figsize=(6.8, 2.5), gridspec_kw=dict(wspace=0.3))
    for ax, (pe, st) in zip(axs, TYPES.items()):
        s = df[df.Pe == pe]
        for p, fmt, mfc in ((0.9, "o-", "k"), (0.7, "s-", "white")):
            q = s[s.availability == p].sort_values("gamma_T")
            ax.errorbar(q.gamma_T, q.u, yerr=q.ci_half_width, fmt=fmt, color="k", mfc=mfc, ms=3.5,
                        lw=0.9, capsize=1.5, label=f"availability p = {p}")
            ax.axhline(q.u_frozen_limit.iloc[0], color="0.4", lw=0.8, ls="--")
            ax.axhline(q.u_fast_limit.iloc[0], color="0.4", lw=0.8, ls=":")
        ax.set_xscale("log")
        ax.set_xlabel(r"$\gamma T$ (switching rate $\times$ flight time)" if ax is axs[1] else r"$\gamma T$")
        ax.set_title(st["name"], fontsize=8.5)
        if ax is axs[0]:
            ax.set_ylabel("UAV's chance (midpoint entry)")
            ax.plot([], [], color="0.4", ls="--", lw=0.8, label="long-outage limit")
            ax.plot([], [], color="0.4", ls=":", lw=0.8, label="brief-outage limit")
            fig.legend(loc="lower center", bbox_to_anchor=(0.5, 0.98), ncols=4, fontsize=7)
    save(fig, "fig08_switching")


def redundancy(csv, name, log=False, kmax=None):
    df = pd.read_csv(RES / csv)
    fig, axs = plt.subplots(2, 3, figsize=(6.8, 4.3), sharex=True,
                            gridspec_kw=dict(hspace=0.12, wspace=0.3))
    lines = [("u_always_on", "always on", "-", "o", "k"),
             ("u_fast", "brief outages", ":", "x", "k"),
             ("u_unaware", "long outages, unaware UAV", "--", "s", "white"),
             ("u_aware", "long outages, aware UAV", (0, (6, 2, 1, 2)), "^", "0.5")]
    for i, p in enumerate((0.9, 0.7)):
        for j, (pe, st) in enumerate(TYPES.items()):
            ax = axs[i, j]
            s = df[(df.Pe == pe) & (df.availability == p)].sort_values("K")
            target = float(s[s.K == 6].u_always_on.iloc[0])
            ax.axhline(target, color="0.6", lw=0.7)
            for col, lab, ls, mk, mfc in lines:
                ax.plot(s.K, s[col], ls=ls, marker=mk, color="k", mfc=mfc, ms=3.5, lw=0.9, label=lab)
            if log:
                ax.set_yscale("log")
            if i == 0:
                ax.set_title(st["name"], fontsize=8.5)
            if i == 1:
                ax.set_xlabel("number of sensors K")
            if j == 0:
                ax.set_ylabel(f"UAV's best chance, p = {p}")
            if kmax:
                ax.set_xlim(5.7, kmax + 0.3)
    handles, labels = axs[0, 0].get_legend_handles_labels()
    handles.append(plt.Line2D([], [], color="0.6", lw=0.7))
    labels.append("six sensors, always on")
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.985), ncols=3, fontsize=7)
    save(fig, name)


# --------------------------------------------------------------------------- figure 11
def fig_memory():
    sweep = pd.concat([pd.read_csv(RES / "ou_persistence_sweep.csv"),
                       pd.read_csv(RES / "ou_brownian_limit.csv")], ignore_index=True)
    rings = pd.read_csv(RES / "ou_best_ring_sweep.csv")
    scen = pd.read_csv(RES / "ou_scenarios.csv")
    scen = scen[scen.id.astype(int) >= 3]                    # 1-2: rings coincide, chance ~0
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.8, 2.7), gridspec_kw=dict(wspace=0.3))
    for pe, st in TYPES.items():
        g = sweep[sweep.Pe == pe].sort_values("persistence_length")
        ax1.plot(g.persistence_length, g.u_ou / g.u_brownian, ls=st["ls"], marker=st["marker"],
                 color=st["color"], mfc=st["mfc"], ms=3.5, label=st["name"])
        g = rings[rings.Pe == pe].sort_values("persistence_length")
        if len(g):
            ax2.plot(g.persistence_length, g["shift"], ls=st["ls"], marker=st["marker"],
                     color=st["color"], mfc=st["mfc"], ms=3.5, label=st["name"])
    for _, r in scen.iterrows():
        x, off = r.persistence_length, ((-9, -9) if int(r.id) == 3 else (3, 2))
        ax1.plot(x, r.u_ou_at_brownian_ring / r.u_brownian_at_brownian_ring, "kD", ms=3.5,
                 mfc="white")
        ax1.annotate(str(int(r.id)), (x, r.u_ou_at_brownian_ring / r.u_brownian_at_brownian_ring),
                     textcoords="offset points", xytext=off, fontsize=7)
        a_s = rings.straight_ring.iloc[0]                    # same straight-line ring
        if abs(r.brownian_ring - a_s) < 1e-6:                # directed: Brownian ring = straight
            continue
        sh = (r.ou_ring - a_s) / (r.brownian_ring - a_s)
        ax2.plot(x, sh, "kD", ms=3.5, mfc="white")
        ax2.annotate(str(int(r.id)), (x, sh), textcoords="offset points", xytext=(3, 2),
                     fontsize=7)
    ax1.plot([], [], "kD", ms=3.5, mfc="white", ls="none", label="scenarios")
    ax1.axhline(1.0, color="0.6", lw=0.6)
    ax2.axhline(1.0, color="0.6", lw=0.6)
    ax2.axhline(0.0, color="0.6", lw=0.6)
    for ax in (ax1, ax2):
        ax.set_xscale("log")
        ax.set_xlabel(r"persistence length $\ell/\rho=\sigma_v\tau_c/\rho$")
    ax1.set_ylabel("UAV's chance / Brownian value")
    ax1.set_ylim(0, 1.2)
    ax2.set_ylabel("best ring: straight-line (0) to Brownian (1)")
    ax2.set_ylim(-0.1, 1.15)
    ax1.legend(loc="lower left", fontsize=6.5, handlelength=2.4)
    ax1.text(0.02, 0.97, "(a)", transform=ax1.transAxes, va="top", fontsize=9)
    ax2.text(0.02, 0.97, "(b)", transform=ax2.transAxes, va="top", fontsize=9)
    save(fig, "fig11_memory")


def main():
    fig_schematic()
    fig_validation()
    fig_regime_map()
    fig_equal_time()
    fig_gap_test()
    fig_best_ring()
    fig_adjoint()
    fig_switching()
    redundancy("q4_redundancy.csv", "fig09_redundancy")
    redundancy("q4_redundancy_da10.csv", "fig10_redundancy_da10", log=True, kmax=10)
    fig_memory()


if __name__ == "__main__":
    main()
