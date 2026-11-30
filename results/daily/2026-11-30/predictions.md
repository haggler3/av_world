# 2026-11-30 pre-registration (written before the full run)

System under test: careful IDM policy behind `avlab.reflex` defaults (2.0 s delayed view with constant-velocity
prediction + 10 m zero-delay reflex), on the scripted 7-parameter lane of `avlab.falsify`.
Failure: AV contact (gap <= 0) in a scenario the reference driver (0.75 s reaction, 7.6 m/s^2, run from the AV's state at
each hazard) avoids.

Probe (seed 0 / 1, used to set the design): random 12 failures in 1024, CEM 155 in 1024.

**H1.** With an equal budget of 1024 simulations per search (CEM: 8 generations of 128, elite 10 %, smoothing 0.7),
CEM finds more avoidable failures than uniform random sampling. Per seed outcome: number of failures among the 1024
simulated scenarios. 30 paired seeds (CEM keys 1000+s, random keys 2000+s). Test: two-sided Wilcoxon signed-rank on the
30 paired counts, bar p < 0.05, direction CEM > random. Pooled ratio of failure counts with a seed-bootstrap 95 % interval.
Power: the probe effect is ~13x with ~12 failures per random run; a sign test alone has power ~1 at n = 30 for any
P(CEM > random) >= 0.8.

**Secondary (Holm over 2):**
- S1: distinct failures (greedy, unit-cube distance >= 0.15) per seed, CEM vs random, Wilcoxon. Prediction uncertain:
  CEM concentrates its samples, so it may find fewer distinct failures than random. Direction not predicted.
- S2: seeds with at least one failure, McNemar-style exact binomial on discordant seeds. Prediction: CEM >= random.

**Sanity (descriptive, no test):** the same CEM on a clean-sensor IDM AV (no delay, no reflex) finds 0 avoidable failures
in each of 30 seeds (probe: 0 in 1024). If it finds any, the reference model or the scenario code is suspect, and the
failures will be inspected before any claim.
