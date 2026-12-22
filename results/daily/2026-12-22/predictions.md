# 2026-12-22 predictions (written before the training run and the test run)

Capability: `Behaviour.lit_plan` + `J["leg_lit"]` (lit crosswalks at night), planner `avlab.lights`.
City: Oakland, no AVs, calibrated drivers, `sight_ped` 30 m, 608 crosswalks. Budget: K = 60 lit crosswalks (about 10 %).

Training: 48 dark copies, 600 s after 120 s warm-up, seed 22. It gives strikes per crosswalk, traffic per crosswalk, and the plans.
Test: fresh seed 23, 4 arms x 48 copies x 600 s in one compiled program: dark; crash plan (top 60 by training strikes);
traffic plan (top 60 by estimated vehicle passages x pedestrian rate); random plan (4 draws of 60, 12 copies each).

- H1 (primary): RR = strikes per vehicle-km, crash plan / random plan, is below 1. Exact conditional Poisson test, two-sided
  p < 0.05. Expected RR about 0.6. Expected random-arm strikes about 220 (yesterday's dark city had 249 in 48 copies).
  Needed per arm for power 0.8 at RR 0.6: 2 (1.96 + 0.84)^2 / (log 0.6)^2 = 60. Power is above 0.95.
- S1: crash plan / traffic plan differs from 1. Guess: below 1. Power is low unless the plans differ a lot.
- S2: random plan / dark is below 1. Guess 0.9; underpowered, reported for its interval.
  S1 and S2 are Holm-corrected together.
- Descriptive, no test: the crash plan's sites hold a smaller share of strikes in the dark test copies than in training
  (regression to the mean).

## Second experiment (written after the Oakland test, before the Squirrel Hill test)

In the Oakland training run, crosswalks reached by traffic with no signal or stop sign took 213 of 237 strikes. That gives a
rule that needs no crash data: score = vehicle passages x (uncontrolled speed)^2 x pedestrian rate, light the top 10 %.
On the Oakland training strikes (in-sample) it covers 53 %. The rule is now tested in Squirrel Hill, which it has not seen.

Pilot (8 dark copies x 300 s, seed 25): 4 strikes. It supplies the traffic counts for the rule and the sample size.
Test: seed 26, 2 arms x 72 copies x 600 s: rule plan (38 of 385 crosswalks), random plan (6 draws of 38, 12 copies each).

- H2: RR = strikes per vehicle-km, rule / random, is below 1. Exact conditional Poisson test, two-sided p < 0.05.
  Expected RR 0.5 with about 65 random-arm strikes; se(log RR) about 0.22, power about 0.89.
H1 and H2 are separate questions on separate data; both p-values are also Holm-corrected as a pair.
