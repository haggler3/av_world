# Predictions, 2026-12-24 (written before the run)

Change under test: `avlab.seqtest`, a sequential test of two crash rates that may be checked after every simulated minute.

Contrast: Oakland at night (`sight_ped` 30 m, human drivers only). Arm A: a 40 km/h limit that each driver obeys with probability
c = 0.5 (`vsl` 11.1 m/s, `vsl_comply` 0.5). Arm B: posted limits. Outcome: pedestrian strikes per vehicle-km.
Seed 41, 64 copies per arm, 120 s warm-up, 600 s measured, one look every 60 s (10 looks). The run always goes to 600 s, so that the
sequential answer can be compared with the fixed one.

**H1 (primary).** RR = rate(A) / rate(B) < 1. Test: exact conditional Poisson test on all strikes at 600 s. Bar: RR < 1 and
two-sided p < 0.05. Expected RR 0.73: full compliance gave 0.47 (2026-12-23), and partial compliance acted linearly (2026-12-14).
Expected strikes in B: 242 / 48 x 64 = 320. Power at 0.73: 0.94 (Monte Carlo, 2000 runs).

**S1.** The sequential test reaches e >= 20 for RR < 1 at or before look 10. Power at 0.73: 0.76. Expected share of the exposure used: 0.67.

**S2.** On random halves of arm B (no difference by construction, 2000 splits) the sequential test rejects in at most 5 %, and
checking p < 0.05 at every look rejects in more than 10 %.

S1 is one test at its own 5 % level (Ville's inequality). S2 is a descriptive check without a p-value.
What would count against the tool: strikes per copy with variance / mean well above 1, or S2 above 5 %.
