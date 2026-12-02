# Real-world scenarios mapped onto the model

Six sensors on a ring; response line at 2 footprints (2ρ), area edge at 6.5ρ. The time to an actionable detection is assumed; speeds and ranges are sourced and the maneuver statistics (σ_v, τ) are measured from PX4 flight logs.

| ID | Drone | Sensor | v (m/s) | ρ (m) | Pe | Da | Best ring (m) | Straight-line ring (m) | Drone's chance | With straight-line ring | Flight time (s) | Long outage if > (s) | Brief if < (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A1 | quadcopter, direct approach | short-range radar, open terrain | 15 | 1000 | 4.7e+03 | 13 | 2453 | 2453 | 0.000 | 0.000 | 300 | 300 | 10 |
| A2 | quadcopter, direct approach | short-range radar, heavy clutter | 15 | 1000 | 4.7e+03 | 1.1 | 2453 | 2453 | 0.235 | 0.235 | 300 | 300 | 10 |
| A3 | quadcopter, weaving | short-range radar, heavy clutter | 10 | 1000 | 54 | 1.7 | 2453 | 2453 | 0.114 | 0.114 | 450 | 450 | 15 |
| D1 | quadcopter, slow weaving | EO/IR camera network | 8 | 375 | 16 | 4.7 | 994 | 920 | 0.004 | 0.005 | 211 | 211 | 7 |
| D2 | quadcopter, searching | EO/IR camera network | 3 | 375 | 1.5 | 12 | 1163 | 920 | 0.002 | 0.003 | 556 | 556 | 19 |
| E1 | quadcopter, searching | acoustic array | 3 | 30 | 0.12 | 5 | 130 | 74 | 0.283 | 0.464 | 15 | 15 | 0 |
| E2 | quadcopter, slow weaving | acoustic array | 8 | 30 | 1.3 | 1.9 | 102 | 74 | 0.172 | 0.230 | 17 | 17 | 1 |
