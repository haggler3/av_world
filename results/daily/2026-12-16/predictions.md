# 2026-12-16 predictions (written before the full run)

Change: `Behaviour.sight_gap` (default 0 = off). With it on, a fogged human driver judging a gap at a junction counts a
car as arriving only if the car is within `sight` metres of the junction.

Arms, one compiled program, Oakland, 48 copies each, 120 s warm-up, 600 s measured, seed 16:
clear (sight 0), fog (sight 30 m, sight_gap 0), fog+gap (sight 30 m, sight_gap 1).

**H1.** Junction crossing crashes k = angle + left-turn. The rate ratio
RR = lambda(fog+gap) / lambda(fog), lambda = k / vehicle-hours, is above 1.
Test: exact conditional Poisson, k_gap ~ Binomial(n, t_gap / (t_gap + t_fog)) under RR = 1. Bar: RR > 1 and two-sided p < 0.05.

Sample size and power. The 2026-12-08 fog run had 3 left-turn and 0 angle crashes in 1246 veh-h at 30 m sight
(2.4 per 1000 veh-h). 48 copies x 600 s give about 2300 veh-h per arm, so k_fog is about 6. The quick probe
(4 copies, 300 s) gave 4 vs 0. Expected RR = 4: k_gap about 24, SE(log RR) = sqrt(1/6 + 1/24) = 0.46,
z = log 4 / 0.46 = 3.0, power about 0.86.

Secondary (Holm over 2): S1 all crashes, fog+gap vs fog, RR > 1; S2 junction crashes, fog vs clear (expected near 1,
because before today fog did not touch gap acceptance).
