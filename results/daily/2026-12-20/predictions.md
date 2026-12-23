# 2026-12-20 predictions (written before the full run)

Capability: `xnet.sim.step(diag=True)` returns `in_other` (the car on the other side of a hit junction conflict point) and
`ss_other` (the car a lane changer cut into); `avlab.crashlog` fills `other*` for junction and lane-change rows.
The non-diag step is unchanged.

Setting: Oakland, calibrated drivers, `p_av` 0.5 (rule-based AV), human sight 20 m with `sight_gap` on (fogged humans judge
junction gaps only against cars within 20 m; AVs see as usual). 96 copies, seed 20, 120 s warm-up, 600 s measured.
Probe (8 copies, 300 s, sight 30 m): 4 junction rows, all with a party, all reciprocal; 2 junction crashes.

Junction pairs are deduplicated (one pair per crash, from the lower slot's row). $x_A, x_H$ = AV and human vehicle-hours.

**H1**: humans' junction-crash partners are AVs less often than exposure predicts:
$\mathrm{RR} = (n_{HA}/x_A) / (2 n_{HH}/x_H) < 1$, where $n_{HA}$ = mixed pairs (each has one human row whose partner is
an AV) and $2 n_{HH}$ = human rows whose partner is human. Exact conditional Poisson test, two-sided $p < 0.05$ and RR < 1.
Expected RR about 0.5 (the AV is not fogged, so a mixed crash needs one human error; a human pair can come from either
driver's error). With about 35 pairs per arm, $k \gtrsim 2 (2.8)^2 / (\log 0.5)^2 = 33$: power about 0.8.
Caveat registered now: the two rows of a human pair are not independent; a copy-level bootstrap (2000 resamples) interval
for log RR is reported as a check, and H1 is only called met if that interval also excludes 0.

Secondary (Holm over 2):
- S1: junction-crash involvement per vehicle-hour, AV / human < 1 (exact conditional Poisson).
- S2: AV-AV pairs vs random pairing of involvements: with $a$ = AV share of involvements and $m$ pairs,
  $n_{AA} \sim \mathrm{Binomial}(m, a^2)$; predicted fewer than expected (two-sided binomial test).
Descriptive: lane-change pair table (expected too few to test).

Added before the full run: the `--quick` run (8 copies, 300 s, sight 20 m) gave pairs HH 14, HA 5, AA 0 and RR 0.22
(0.07 to 0.57). The full run below uses 96 copies; the hypothesis and bar above are unchanged.
