# 2026-12-17 predictions (written before the full run)

Capability: `Behaviour.gap_wait` (default 0 = off). A fogged human driver who must yield accepts a gap only after standing
at the line for `gap_wait` seconds. Experiment: `python -m avlab.foglook`, Oakland, one compiled program, three arms of 48
copies, seed 17, 120 s warm-up, 600 s measured. All arms: sight 30 m, `sight_gap` 1. Arms: no look (`gap_wait` 0),
look 3 s, look 6 s.

Junction crashes k = angle + left-turn. Rate lambda = k / x per vehicle-km x. Exposure is distance because the quick probe
(8 copies, 300 s) showed the wait lowers city speed by 16 % (3 s) and 30 % (6 s), and a slower city has fewer crashes
per hour for reasons unrelated to gap choice.

**H1**: RR = lambda(look 3 s) / lambda(no look) < 1 for junction crashes. Exact conditional Poisson test, two-sided p < 0.05.

Power: the 2026-12-16 fog+gap arm had 135 junction crashes in the same design, so k_0 is about 130. Expected RR 0.6
(probe: 0.58 per km, from 5 vs 10). Need k >= 2 (1.96 + 0.84)^2 / (log 0.6)^2 = 60 per arm; with k_0 ~ 130 and
k_3 ~ 80 the power is above 0.9.

Secondary (Holm over 2): S1 all crashes per km, look 3 s vs no look (expect < 1); S2 junction crashes per km, look 6 s vs
look 3 s (expect < 1, a dose response). Reported, not tested: rates per vehicle-hour; speed cost.

Physics prior against H1: at the moment of acceptance a car just beyond sight still arrives in sight / v = 2.7 s at
40 km/h, whatever the wait. If H1 holds, the mechanism is entering from rest, or slower traffic around the junction.
