# 2026-12-19 predictions (written before the main run)

Capability: `xnet.sim.step(diag=True)` returns the other party of a junction conflict (`j_other`, the vehicle on the
other side of the hit conflict point) and of a lane-change crash (`lc_other`, the car cut into). The plain and RL steps
are unchanged (the new arrays are computed only inside `if diag:`). `avlab.crashlog` fills `other*` for junction and
lane-change rows. Tool: `avlab.whojunc`.

Setting: Oakland, calibrated drivers, `p_av` = 0.7 (rule-based AVs), human sight 30 m with `sight_gap` = 1 (fogged
humans judge junction gaps only within 30 m; AVs see as usual), 2 x 96 copies (seeds 19 and 20), 120 s warm-up,
600 s measured. Sizing probes (8 copies, 300 s, seed 99): p_av 0.5 gave pairs HH/HA/AA = 2/1/0; p_av 0.7 gave 1/2/0.
About 3 pairs per probe -> ~140 pairs expected in the main run; with q (AV share of crash ends) about 0.3, the expected
AA count under random mixing is about 13.

Each junction crash is one unordered pair. n_HH, n_HA, n_AA are pair counts. q = (2 n_AA + n_HA) / (2n).

H1 (primary): the AVs meet each other in junction crashes less often than random mixing predicts:
M = n_AA / E[n_AA | n, nA] < 1. Test: exact conditional (Levene / Hardy-Weinberg) test of n_HA given n and nA,
two-sided, bar p < 0.05. Expected M near 0 (the AV box-entry barrier checks every occupied conflict point, so two AVs
should almost never collide). Power: if E[n_AA] = 13 and the true M is 0.3, P(two-sided p < 0.05) is above 0.95; if
E[n_AA] falls under 4 the test is underpowered and H1 is reported as not met.

Secondary (Holm over 2):
- S1: among AV-human lane-change crashes, share with a human lane changer > 1/2 (exact binomial). Lane-change
  crashes were 0 in every probe, so S1 is likely untestable (n = 0 -> p = 1).
- S2: junction-crash involvement per vehicle-hour, AV / human < 1 (exact conditional Poisson test). Expected ~0.2.

Falsified if: M >= 1 or p >= 0.05 for H1.
