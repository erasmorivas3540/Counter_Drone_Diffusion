# Maneuver statistics from real UAV flight logs

The correlated-maneuver model of the paper has two motion parameters besides the closing
speed: the maneuver spread `sigma_v` and correlation time `tau_c`, which give the long-run
spread `D = sigma_v^2 tau_c` and the persistence (straight-leg) length `l = sigma_v tau_c`.
This folder measures them from PX4 autopilot flight logs (ULog files).

## Method (`ulog_persistence.js`, `flight_persistence.py`)

1. Horizontal velocity from `vehicle_local_position` is kept while the vehicle is airborne
   (`vehicle_land_detected.landed` false) with valid horizontal position and velocity estimates,
   and resampled to a 0.2 s grid; gaps over 1 s split the record.
2. The record is cut into segments of one flight-mode class (from `vehicle_status.nav_state`)
   lasting at least 60 s: **pilot-flown** (Manual, Altitude, Position, Position slow, Acro,
   Stabilized) or **mission** (Mission). Other modes (offboard, return, land, loiter) are dropped.
3. Each segment's mean velocity (its net drift) is removed; the rest is the maneuver velocity `u`.
   Pooled over a flight's segments of one class:
   `sigma_v^2 = <|u|^2> / 2` (per component), `C(k) = <u(t).u(t + k dt)> / <|u|^2>`,
   `tau_c` = integral of `C` from 0 to its first zero, `l = sigma_v tau_c`, `D = sigma_v^2 tau_c`.
   For an Ornstein-Uhlenbeck maneuver velocity `C(t) = exp(-t / tau_c)`, so these are exactly
   the model's parameters.

The JavaScript and Python versions agree to 4e-8 (relative, including the per-lag curves) on
the 20 logs of the public GitHub dataset `Mercy2Green/UAV-Flight-Datatset`, used only for this
cross-check (`python -I flight_persistence.py FILE.ulg ...`, with `MIN_SEG` lowered to 30 s
because those flights are short).

## Data: PX4 Flight Review public logs (CC BY 4.0)

Public logs uploaded to <https://review.px4.io> are released under CC BY 4.0. On 1 December 2026
we took 38 candidate logs from the 1,500 most recent public uploads: flights of 6 to 19 minutes
whose listed modes were pilot-controlled or included a mission.

- `results/flight_screening_px4.csv` lists all 38 with the screening outcome. Each candidate was
  first sampled by HTTP range requests (the first 0.6 MB for the format definitions, then three
  0.3 MB slices at 30, 50 and 70% of the file, re-synchronized on message boundaries) to check
  for a GPS fix, flight mode, airborne state and movement. Excluded: no GPS fix (indoor or bench
  runs), landed or hovering in every sample, offboard (companion-computer) control, a position
  estimate missing in most samples, or a duplicate of another log. The smallest qualifying files
  were then read in full until a download budget of about 0.5 GB (screening included) was spent;
  six qualifying files were left unread for that reason, and one apparent repeat of an included
  mission was skipped.
- `results/flight_persistence_px4.csv` (and `.json`, full precision) gives the results for the
  12 flights read in full: 9 with pilot-flown segments (60.5 min) and 6 with mission segments
  (36.7 min). Log IDs are the Flight Review IDs; each log can be viewed at
  `https://review.px4.io/plot_app?log=<ID>` and downloaded from `https://review.px4.io/download?log=<ID>`.

The public logs were read inside a web browser (the analysis environment could not reach the
PX4 servers directly), parsed there by `ulog_persistence.js`, and never saved; only the
per-flight summaries above were kept. To reproduce with Python, download the logs listed in
`flight_persistence_px4.csv` and run

    python -I experiments/flight_logs/flight_persistence.py LOG1.ulg LOG2.ulg ... --out results/my_run.csv

## Summary

| Class | Flights | sigma_v (m/s) | tau_c (s) | l (m) |
|---|---|---|---|---|
| pilot-flown | 8 | 0.6-1.8 | 1.3-6.2 | 1.0-8.2 (median 2.1) |
| pilot-flown, aggressive (d2176c30) | 1 | 6.4 | 4.5 | 28 |
| mission | 5 | 2.6-7.1 | 7.5-15.8 | 29-109 |
| mission, short and slow (be0c7ba0, 83 s) | 1 | 1.9 | 2.8 | 5.3 |

These flights were not trying to evade anyone: they show how small rotorcraft are actually flown,
not how an evading UAV would fly. The paper's scenarios (Section 9) use the medians of the
pilot-flown flights for a direct approach (sigma_v 1.0 m/s, tau_c 3.2 s), the most agile flight
for weaving (6.4 m/s, 4.5 s), and the survey flight with the longest legs for searching
(6.9 m/s, 16 s).
