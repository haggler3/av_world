# 2026-12-21 predictions (written before the full run)

Capability: `Behaviour.sight_ped` (default 0 = off). At night a human driver sees a pedestrian on a crosswalk only within
`sight_ped` metres; cars, signals and stop lines stay visible (headlights, lamps). AVs are unaffected.

Probe (8 copies per arm, 300 s, seed 1, not part of the test): half-AV Oakland, pedestrian strikes 1 (day), 20 (30 m),
121 (15 m); AV pedestrian strikes 0, 0, 1.

Experiment: Oakland, calibrated drivers, one compiled program, seed 21, 120 s warm-up, 600 s measured, 48 copies per arm.
Arms: `day mixed` (p_av 0.5, sight_ped 0), `night human` (p_av 0, sight_ped 30 m), `night mixed` (p_av 0.5, sight_ped 30 m).

k_H = pedestrian strikes by human-driven vehicles (pedestrian - av_pedestrian), x_H = human vehicle-km (veh_m - av_veh_m).

- **H1 (spillover)**: RR = (k_H/x_H)[night mixed] / (k_H/x_H)[night human] < 1. An AV that stops for a pedestrian it sees
  also stops the human behind it, who sees the AV. Exact conditional Poisson test, two-sided p < 0.05. Expected RR 0.75.
  Power: expected k about 240 (mixed) and 450 (human); SE(log RR) about sqrt(1/240 + 1/450) = 0.08, z = 0.29/0.08 = 3.6,
  power above 0.9 at RR 0.75 and about 0.8 at RR 0.8.
- Secondary (Holm over 2):
  - S1: night / day human pedestrian strikes per human km in the mixed city, RR > 1.
  - S2: AV / human pedestrian strikes per km at night (mixed city), RR < 1.
