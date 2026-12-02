"""Maneuver persistence of real UAV flights: the Python twin of ulog_persistence.js.

Reads PX4 ULog files with pyulog and applies exactly the method of ulog_persistence.js
(see that file's header): airborne, valid-position horizontal velocity resampled to 0.2 s;
segments of one flight-mode class (pilot-flown or mission) lasting at least 60 s; segment mean
removed; pooled velocity autocorrelation; sigma_v, tau_c (integral to the first zero) and the
persistence length l = sigma_v * tau_c. The JavaScript version, checked against this one on
the same files, analyzed the public PX4 logs inside a web browser, where they could be read
but not saved.

Run:  python -I experiments/flight_logs/flight_persistence.py FILE.ulg [FILE.ulg ...]
      (writes results/flight_persistence_github.csv when given --out)
"""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import numpy as np
from pyulog import ULog

PILOT = {0, 1, 2, 6, 10, 15}      # Manual, Altitude, Position, Position slow, Acro, Stabilized
MISSION = {3}
DT, MIN_SEG, MAX_LAG = 0.2, 60.0, 60.0


def load(path):
    topics = ["vehicle_local_position", "vehicle_land_detected", "vehicle_status",
              "vehicle_gps_position", "sensor_gps"]
    u = ULog(str(path), topics)
    d = {x.name: x.data for x in u.data_list if x.multi_id == 0}
    return d


def step(t_src, v_src, t):
    if len(t_src) == 0:
        return np.full_like(t, np.nan)
    idx = np.searchsorted(t_src, t, side="right") - 1
    return np.asarray(v_src)[np.clip(idx, 0, None)]


def analyze(d):
    lp = d["vehicle_local_position"]
    t = lp["timestamp"] / 1e6
    ld, st = d.get("vehicle_land_detected"), d.get("vehicle_status")
    xyv = lp.get("xy_valid", np.ones_like(t))
    vxyv = lp.get("v_xy_valid", np.ones_like(t))
    grid = np.arange(t[0], t[-1], DT)
    grid = grid[grid < t[-1]]
    j = np.searchsorted(t, grid, side="right") - 1
    j = np.clip(j, 0, len(t) - 2)
    t0, t1 = t[j], t[j + 1]
    w = (grid - t0) / (t1 - t0)
    ok = (t1 - t0 <= 1.0) & (xyv[j] > 0) & (xyv[j + 1] > 0) & (vxyv[j] > 0) & (vxyv[j + 1] > 0)
    if ld is not None:
        ok &= step(ld["timestamp"] / 1e6, ld["landed"], grid) == 0
    nav = step(st["timestamp"] / 1e6, st["nav_state"], grid) if st is not None else np.full(grid.shape, -1)
    cls = np.where(np.isin(nav, list(PILOT)), 1, np.where(np.isin(nav, list(MISSION)), 2, 0))
    lerp = lambda a: a[j] + w * (a[j + 1] - a[j])  # noqa: E731
    vx, vy, x, y = lerp(lp["vx"]), lerp(lp["vy"]), lerp(lp["x"]), lerp(lp["y"])
    ok &= np.isfinite(vx) & np.isfinite(vy) & (cls > 0)

    segs, start = [], None
    for i in range(len(grid) + 1):
        same = i < len(grid) and ok[i] and start is not None and cls[i] == cls[start]
        if same:
            continue
        if start is not None and (i - start) * DT >= MIN_SEG:
            segs.append((start, i))
        start = i if (i < len(grid) and ok[i]) else None

    gps = d.get("sensor_gps", d.get("vehicle_gps_position"))
    out = {"gps_3d_fraction": float(np.mean(gps["fix_type"] >= 3)) if gps is not None else 0.0}
    max_lag = int(round(MAX_LAG / DT))
    for code, name in ((1, "pilot"), (2, "mission")):
        ss = [(a, b) for a, b in segs if cls[a] == code]
        if not ss:
            continue
        num, msd, cnt = np.zeros(max_lag + 1), np.zeros(max_lag + 1), np.zeros(max_lag + 1)
        n = sum_u2 = drift_sq = path = extent = 0.0
        speeds = []
        for a, b in ss:
            mx, my = vx[a:b].mean(), vy[a:b].mean()
            ux, uy = vx[a:b] - mx, vy[a:b] - my
            px, py = x[a:b], y[a:b]
            m = b - a
            drift_sq += (mx ** 2 + my ** 2) * m
            for k in range(min(max_lag + 1, m)):
                num[k] += np.dot(ux[:m - k], ux[k:]) + np.dot(uy[:m - k], uy[k:])
                dx = px[k:] - px[:m - k] - mx * k * DT
                dy = py[k:] - py[:m - k] - my * k * DT
                msd[k] += np.sum(dx ** 2 + dy ** 2)
                cnt[k] += m - k
            sum_u2 += np.sum(ux**2 + uy**2)
            n += m
            speeds.extend(np.hypot(vx[a:b], vy[a:b]))
            extent = max(extent, np.ptp(x[a:b]), np.ptp(y[a:b]))
            path += np.sum(np.hypot(np.diff(x[a:b]), np.diff(y[a:b])))
        with np.errstate(invalid="ignore", divide="ignore"):
            C = num / cnt / (num[0] / cnt[0])
        tau, efold = 0.0, None
        for k in range(1, max_lag + 1):
            if not np.isfinite(C[k]):
                break
            if efold is None and C[k] < math.exp(-1):
                efold = k * DT
            if C[k] <= 0:
                tau += 0.5 * C[k - 1] * DT * C[k - 1] / (C[k - 1] - C[k])
                break
            tau += 0.5 * (C[k - 1] + C[k]) * DT
        sig = math.sqrt(sum_u2 / n / 2)
        speeds = np.sort(speeds)
        out[name] = {"seconds": n * DT, "segments": len(ss), "sigma_v": sig, "tau_c": tau,
                     "tau_efold": efold, "ell": sig * tau, "D": sig * sig * tau,
                     "drift_speed_rms": math.sqrt(drift_sq / n),
                     "speed_median": speeds[len(speeds) // 2], "extent_m": extent, "path_m": path,
                     "cov": num / np.maximum(cnt, 1), "msd": msd / np.maximum(cnt, 1), "cnt": cnt}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--out")
    args = ap.parse_args()
    rows = []
    for f in args.files:
        res = analyze(load(f))
        gps = res.pop("gps_3d_fraction")
        for cls, r in res.items():
            r["gps_3d_fraction"] = gps
            r = {k: v for k, v in r.items() if k not in ("cov", "msd", "cnt")}
            rows.append({"log": Path(f).parent.name + "/" + Path(f).name, "class": cls, **r})
            print(f"{rows[-1]['log']:<45} {cls:<8} {r['seconds']:6.0f} s  sigma_v {r['sigma_v']:5.2f} m/s"
                  f"  tau_c {r['tau_c']:5.2f} s  l {r['ell']:6.1f} m  median speed {r['speed_median']:4.1f}"
                  f"  extent {r['extent_m']:5.0f} m")
    if args.out and rows:
        with open(args.out, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
