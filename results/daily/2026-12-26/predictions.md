# Predictions, 2026-12-26 (written before the run)

Change under test: `Behaviour.mid_rate`, pedestrians who cross between the junctions, and `Behaviour.mid_margin`, how tight a gap they take.

Setting: Oakland, human drivers, 300 attempts per km of link per hour, margin 0. Four arms in one compiled program, seed 61,
24 copies per arm, 120 s warm-up, 480 s measured. base: day, posted limits. limit: 30 km/h on every link, everyone obeys.
aeb: half the cars and vans have emergency braking that sees pedestrians within 40 m. night: drivers see pedestrians within 30 m.

What was seen before writing this (seeds 59 and 60, not part of the result): in the last quick run 18, 10, 10 and 14 strikes in
base, limit, aeb and night (8 copies, 180 s). Two earlier pilots compared day and night: 27 against 31 strikes at margin 0,
62 against 76 at margin -1. The first plan (H1: night is more dangerous) was dropped because of them. Night is descriptive.

**H1 (primary).** Mid-block strikes per crossing, RR = limit / base < 1. Exact conditional Poisson test, bar: RR < 1 and two-sided
p < 0.05. Expected RR 0.6: at the same time gap a slower car is nearer, but it needs less road, v t_react + v^2 / 18, to stop.
Expected strikes in base: about 18 x 3 x 480 / 180 = 144. At RR 0.6 the standard error of log RR is 0.14, so the power is about 0.95;
at RR 0.7 it is about 0.74.

**S1 (one secondary, no Holm correction needed).** aeb / base < 1, same test. Expected 0.6.

Descriptive, no claim: night / base, crosswalk strikes, mean speed, impact speed.

What would count against H1's reading: strikes per copy with variance / mean well above 1, or a different number of crossings per arm.
