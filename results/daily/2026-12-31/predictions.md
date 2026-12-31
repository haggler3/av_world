# Predictions, 2026-12-31 (written before the run)

Change under test: `Behaviour.mid_hide` (pedestrians who cross between the junctions step out from between parked cars and see an approaching car only within
D metres; a car farther away is not waited for).

Setting: Oakland by day, `mid_rate` 300 per km of street per hour. Eight arms in one program: open kerb; D = 10, 15, 20, 30, 45 m; open kerb and D = 15 m
with emergency braking (AEB) in every human-driven car and van, which sees a pedestrian within 40 m once they have stepped out. Two batches (seeds 111 and 112)
of 8 copies per arm, pooled: 16 copies per arm, 120 s warm-up, 480 s measured. One look.

Outcome: mid-block pedestrian strikes per crossing.

Seen before writing this: a pilot (seed 110, 3 copies per arm, 180 s) with strikes 5 (open), 34, 24, 19, 2, 4 (D = 10, 15, 20, 30, 45 m), 0 (open, AEB) and 2 (D = 15 m, AEB)
in about 2750 crossings each. It is not pooled with the run.

**H1 (primary).** AEB in every car more than makes up for the parked cars: RR = rate(D 15 m, AEB) / rate(open kerb, no AEB) < 1. Exact conditional Poisson
test, bar RR < 1 and two-sided p < 0.05. Expected RR 0.4 with about 110 strikes in the open arm; simulated power 1.00 at RR 0.4, 0.90 at 0.6, 0.67 at 0.7.
(Corrected while the run was going, before any result: the first version said 0.96 at 0.6, a guess typed before the power script had printed.)

**Secondary, Holm-corrected pair, same test, two-sided.** S1: D 20 m / open > 1. S2: D 30 m / D 20 m < 1.

Descriptive, no test: the other doses; the ratio of ratios (AEB effect at D 15 m over AEB effect at an open kerb).

What is built in: a pedestrian who waits for fewer cars is struck at least as often, so the direction of S1 and S2 follows from the rule; the distance at which the
excess ends does not. H1 is not built in. What would count against the reading: variance / mean of the count per copy well above 1.
