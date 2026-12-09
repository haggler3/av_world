# 2026-12-09 pre-registration: speed adaptation in fog (`Behaviour.fog_adapt`)

Written before the main run. A probe was seen first (4 copies per arm, Oakland, 300 s, seed 5): crashes 0 (clear), 2 (fog,
both pedestrian), 1 (half), 0 (full); mean speed 18.2 km/h (fog) against 17.6 km/h (full).

Setup: Oakland, all-human calibrated drivers (`examples._common.calibrated`), 120 s warm-up, 600 s measured, seed 9 (not the
probe's, not 2026-12-08's seed 8). Four arms of 48 copies in one compiled run: clear (sight 0); fog = sight 40 m with
fog_adapt c = 0; half = 40 m, c = 0.5; full = 40 m, c = 1. Exposure t = vehicle-hours, k = crashes of every type.

Model: v_sd = b (sqrt(1 + 2 s / b) - 1) is the speed that stops within sight s after 1 s at the driver's comfortable braking b
(1.5 to 2.5 m/s^2 for humans; at s = 40 m, v_sd = 34 to 43 km/h).
Correction written after launch and before any result was seen: a first draft said 22 to 29 km/h (an arithmetic slip).
At 34 to 43 km/h the cap binds only on faster links and for drivers with low b, so a small effect is possible and H1 may fail. v0' = v0 - c max(v0 - v_sd, 0).

**H1 (primary).** RR = lambda_full / lambda_fog < 1. Exact conditional Poisson test, two-sided p < 0.05 and RR < 1.
Power: on 2026-12-08, 40 m fog gave 66 crashes in 48 copies and clear gave 20. If full adaptation brings the rate back to
near clear, RR is about 0.35; we expect RR about 0.4. With k_fog about 66 and k_full about 26, the standard error of log RR is
about sqrt(1/66 + 1/26) = 0.23 and log 0.4 = -0.92, a z of 4, power above 0.95. For RR = 0.6 power is about 0.75.

**Secondary (Holm over 3, same test).** (a) half vs fog: RR < 1 (prediction: significant). (b) full vs clear: prediction NOT
significant (full adaptation removes most of the excess). (c) full vs fog per vehicle-km instead of per vehicle-hour:
prediction significant, RR below 1.

**Descriptive.** Mean speed cost of full adaptation under 10 % (probe 3 %); the drop is mostly in pedestrian strikes.

Success = H1 meets its bar, the result file reproduces the prose, and the default-off regression (per-copy counters identical
for a fixed seed) and speed check (t1/t0 <= 1.05) pass.
