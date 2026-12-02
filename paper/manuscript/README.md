# Manuscript: Military Operations Research (MORS)

**Status (Dec 1, 2026): full draft, revised twice.** 38 pages double spaced: 34 pages from the
title page to the end of the references, then 4 pages of appendices (the 2024 MOR policy counts
illustrations and references but not appendices toward the 35-page limit). Build with
`latexmk -pdf main.tex`. Figures come from `figures/paper/`, made by
`python experiments/paper_figures.py` (grayscale, 300 dpi, PDF + PNG, UAV wording, no titles).

Terminology: the vehicle is called a **UAV** throughout and its motion is described as
**Brownian motion with drift**. The two attack-drone scenarios in `results/real_world_mapping.*`
(B1, C1) are not used; the paper's seven scenarios renumber A1, A2, A3, D1, D2, E1, E2 as 1-7.

## Second revision of Dec 1, 2026: sourced sensor ranges and measured maneuvers

- New Section 9.2, "Maneuver Statistics from Flight Logs", with Table 5: sigma_v, tau_c and the
  persistence length measured in 12 public PX4 flight logs (`experiments/flight_logs/`,
  `results/flight_persistence_px4.*`, `results/flight_screening_px4.csv`). Pilot-flown legs are
  1-8 m (28 m in one aggressive flight); mission legs 29-109 m.
- Sensor footprints now sourced: cameras rho = 375 m (half the 750 m assessment range of a
  wide-area EO/IR imager, Birch and Woo 2017, Sandia SAND2017-0921), acoustic arrays rho = 30 m
  (half the ~60 m range in Ghouli 2026; the old 60 m was the range itself, not half of it).
- The seven scenarios now use the measured maneuver statistics (direct: pilot-flown medians; weaving:
  the most agile flight; searching: the survey with the longest legs); only detection times remain
  assumed. Tables 6-7, the Section 9 text, the design rules, Figure 4 diamonds, the memory section,
  the discussion, the abstract, the conclusion and the statement of contribution were updated. The
  conclusions keep their shape: radar = straight-line planning, cameras = wider (Brownian) ring,
  acoustic arrays facing agile or searching UAVs = near straight-line planning.
- Scenarios B1 and C1 (attack drones) removed from `experiments/real_world_mapping.py`.

## Revision of Dec 1, 2026

- New Section 8, "When Maneuvers Have Memory" (Q5): every motion-dependent answer is rechecked with
  an Ornstein-Uhlenbeck maneuver velocity at the same long-run spread D (`src/cdd/correlated.py`,
  `experiments/ou_velocity_check.py`, Figure 4). The persistence length l = sigma_v tau_c decides
  whether the Brownian answers carry over. Main consequences for the paper: the Brownian model
  overstates the UAV's chance and the benefit of maneuvering, and the Brownian ring is a good plan
  only while l < rho/2 (radar, cameras), not for the acoustic scenarios 6-7, where the best ring is
  close to the straight-line ring. Section 9, the design rules, the abstract and the conclusion
  were revised to match.
- New Section 6.2, "When Some UAVs Fly Straight": detection probability for each UAV type at each
  type's best ring, the best ring for mixed traffic, and the minimax-regret ring
  (`experiments/straight_mix.py`, Table 2).
- Related work: new subsection on UAV motion models (Singer; Li and Jilkov; Smith et al. 2022;
  Wan et al. 2013; Xie et al. 2013; Roy et al. 2022; Codling et al. 2008).
- Detections simulated as Poisson events agree with the survival-weight estimates (Section 4).
- To stay within 35 pages: dropped the validation, equal-time, gap-test, adjoint-search and
  switching figures and the symbols, search, radius, floor and branch-and-bound tables (their
  numbers are in the text or in the repository), and tightened the prose.

## Checking the numbers

`python paper/manuscript/check_numbers.py` (from the repo root) recomputes every number quoted in
the paper from `results/` and prints PASS/FAIL per claim (413 checks, all passing as of Dec 1, 2026).
Theory-section numbers come from `experiments/theory_checks/` (listed at the end of that output).

## Still to do before submission

- [ ] Fill in acknowledgments, department, email (title page), and check the AI-use statement
      against the current MORS policy (`sections/11_back_matter.tex`)
- [ ] Confirm the chosen application areas (Homeland Security and Defense; Unmanned Systems) and OR
      methods (Stochastic Processes; Simulation; Nonlinear Programming) against the current Table 1
- [x] Source the EO/IR camera footprint (now 375 m, Birch and Woo 2017) and the acoustic one (now
      30 m, half of Ghouli's 60 m)
- [x] Estimate sigma_v and tau_c from real UAV tracks (12 PX4 flight logs, Section 9.2). Still open:
      tracks of UAVs that are actually evading sensors (red-team trials) would test the weaving and
      searching inputs, which come from non-evasive flights
- [ ] Re-run the interval-arithmetic local-optimality certificate for the K = 6 hexagon from
      published code if it is to be cited as proved (currently reported only as perturbation evidence)
- [ ] Add access dates and years for the DSIAC, Kongsberg, and DJI web sources (`references.bib`)
- [ ] Commit and push the new code and results so the repository matches the paper
- [ ] After acceptance: convert to Microsoft Word, remove track changes, upload figure files separately

## MOR requirements (2024 editorial policy: "Submissions should range from 10 to 35 pages (double
## spaced, 12-point font), including illustrations and references but excluding appendices")

- [x] 10-35 pages, double spaced, 12-point font, illustrations and references included, appendices
      excluded (34 pages before the appendices)
- [x] All figures grayscale, 300 dpi, each a separate camera-ready file, numbered and captioned
- [x] No footnotes (the one former note now sits in the caption of Table 4)
- [x] Headings: major sections capitalized and bold; subsections bold Title Case
- [x] Equations numbered sequentially
- [x] Acronyms defined on first use (UAV, UAS, PDE, EO/IR)
- [x] References: author-year in text; alphabetical list; author, year, title, journal, volume, number, pages (apalike)
- [x] Disclaimer before references
- [x] Separate statement of the major contribution (`statement_of_contribution.tex`)
- [x] Application area(s) and OR method(s) from the policy's Table 1 (confirm at submission)
- [ ] Unclassified; release statement if appropriate; not under review elsewhere
- [ ] Submission: ScholarOne, https://mc04.manuscriptcentral.com/mor_journal (Word or PDF for review)
- [ ] AI-assistance disclosure checked against MORS policy
- [ ] Single-blind review (author names stay on the manuscript)

## Where each number comes from

| Section | Results files |
|---|---|
| 4 Methods and validation | `results/validation.md`, `validation.json`, `ou_event_check.csv`, test suite (66 checks) |
| 5 Randomness (Q1, Q2) | `results/regime_map.csv`, `regime_spotcheck.csv`, `regime_equal_time.csv`, `regime_layouts.csv`, `regime_gap_test.csv` |
| 6 Placement (Q3) | `results/q3_best_ring.csv`, `q3_sensitivity.csv`, `q3_layout_comparison.md`, `q3_adjoint_*.csv`, `bnb_K4_*.json`, `straight_mix_*.csv`; theory from `experiments/theory_checks/` |
| 7 Downtime (Q4) | `results/q4_downtime_limits.csv`, `q4_downtime_switching.csv`, `q4_redundancy*.csv` |
| 8 Memory (Q5) | `results/ou_persistence_sweep.csv`, `ou_brownian_limit.csv`, `ou_best_ring_sweep.csv`, `ou_best_ring_scan.csv`, `ou_regime_check.csv`, `ou_scenarios.csv`, `ou_scenario_scan.csv` |
| 9 Real world | `results/real_world_mapping.*`, `real_world_sensitivity.*` (rows A1-A3, D1-D2, E1-E2), `ou_scenarios.csv` |
