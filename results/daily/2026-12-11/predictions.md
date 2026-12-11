# 2026-12-11 predictions (written before the full run)

Capability: `avlab.linkmask`, link masks chosen by rule (speed-limit pool, random links up to a length, a set matched in
length to another set), usable as `J["link_fog"]` or `J["link_patch"]`; `avlab.fogbank.run(mask=...)` takes any mask.

Seen before writing this: a 4-copy quick run (seed 5, 300 s, nothing to learn from it), and the clear arm of the
2026-12-10 run (seed 10) re-split by today's regions: 13 crashes in 592.8 veh-h on the 16 fast links, 14 crashes in
1595.3 veh-h on today's 40 km/h mask. The 2026-12-10 post hoc split (fast fogged links 4.64x, 40 km/h fogged links 0.70x)
motivated the test.

Setup: Oakland, calibrated all-human drivers. One fog bank (sight 40 m, no speed adaptation) covering
Ff = all 16 links with a limit above 45 km/h (56 and 64 km/h, 1676 m) and Fs = random 40 km/h links (mask seed 1) with
11x that length (158 links, 18425 m). Clear arm and bank arm, 96 copies each, one compiled program, seed 11 (new),
120 s warm-up, 600 s measured. Crash events from `avlab.crashlog`.

**H1.** RR(Ff) = lambda_bank(Ff) / lambda_clear(Ff) > 1, two-sided exact conditional Poisson p < 0.05.
Expected RR about 3. Power: about 13 clear crashes on Ff (seed 10), SE(log RR) ~ sqrt(1/13 + 1/39) = 0.32, z ~ 3.4,
power about 0.93. (k >= 2 (2.8)^2 / (log 3)^2 = 13 per arm, met.)

**Secondary** (Holm over 2):
- S1: interaction RRR = RR(Ff) / RR(Fs) > 1, exact conditional (noncentral hypergeometric) test. Expected about 3.5,
  power only about 0.7 (stated in advance: a miss here is not evidence of no interaction).
- S2: RR on the 10 fast links that were *not* fogged on 2026-12-10 > 1 (out-of-sample links).

**Descriptive:** RR(Fs) between 0.6 and 1.6; most of the fast-link excess is pedestrian strikes.

**Success** = H1 meets its bar and the new tests pass. No `xnet/` change today.
