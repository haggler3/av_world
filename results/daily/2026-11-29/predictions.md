# 2026-11-29 pre-registration: a track hold for the reflex sensor (avlab.reflexhold)

Written before any full run. Setup as 2026-11-27/28 (Oakland, keys 43000+i, half AVs, friction 1.0, envelope off, IDM policy,
2.0 s delayed long-range view with constant-velocity prediction, 10 m reflex, 120 s warm-up, 600 s measured).
The reflex misses 15 % of steps in bursts of mean 1.0 s (the 2026-11-28 cell `fb`, 25 AV crashes / 586.2 AV-h, saved).
lambda = AV crashes per AV-hour.

New cells:
- h10: the same faulty reflex with a 1.0 s track hold (coast the last reading at constant velocity), 32 copies (keys 43000-43031)
- h04: the same with a 0.4 s hold, 16 copies (keys 43000-43015)

**H1**: RR = lambda_h10 / lambda_fb < 1. Exact conditional Poisson test, two-sided p < 0.05.
Expected RR about 0.35 (most 1 s bursts are bridged, so the rate falls toward the perfect-reflex cell, 7 / 587.1 AV-h).
Power: fb arm fixed at 25 crashes; h10 has twice the exposure (about 1170 AV-h), so at RR 0.35 about 17 crashes;
SE(log RR) ~ sqrt(1/25 + 1/17) = 0.31, |log 0.35| / 0.31 = 3.4, power ~ 0.93 (0.8 down to RR ~0.45).

Secondary, Holm over m = 2:
- S1: lambda_h10 / lambda_rf10 (perfect reflex), expected near 1 (two-sided test; a non-rejection is not proof of equality).
- S2: lambda_h04 / lambda_fb < 1, expected about 0.6 (a 0.4 s hold bridges only short bursts).
Descriptive: AV speed and hard brakes per AV-hour (a stale track can make the AV brake for a leader that has left).

Success: H1 meets its bar as written. Check: hold_s = 0 reproduces avlab.reflexfault exactly (unit test).
