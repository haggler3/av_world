# 2026-12-08 pre-registration: limited sight for human drivers (`Behaviour.sight`)

Written before the main run. A probe was seen first (4 copies per level, Oakland, 600 s, seed 5): crashes per 1000
vehicle-hours 3.5 (clear), 3.4 (80 m), 28.6 (40 m), 743 (20 m), 3658 (10 m).

Setup: Oakland, all-human calibrated drivers (`examples._common.calibrated`), 120 s warm-up, 600 s measured, seed 8 (not
the probe's). Arms: sight 0 (off) and 40 m with 48 copies each; 120, 80, 60, 30, 25, 20 m with 16 copies each.
Exposure t = vehicle-hours, k = crashes of every type; rate lambda = k / t.

**H1 (primary).** At 40 m sight the crash rate ratio RR = lambda_40 / lambda_clear is above 1.
Test: exact conditional Poisson test, k_40 ~ Binomial(k_40 + k_clear, t_40 / (t_40 + t_clear)) under RR = 1, two-sided
p < 0.05, and RR > 1. Power: the probe suggests RR about 5; the bar is set for RR = 3. With the clear rate near 3.5 per 1000
vehicle-hours and about 3,300 vehicle-hours per 48-copy arm, k_clear is about 12 and k_40 about 36 or more;
k >= 2 (1.96 + 0.84)^2 / (log 3)^2 = 13 per arm, so power is about 0.8 at RR = 3 and higher at RR = 5.

**Secondary (Holm over the 6 other sight levels, each vs the clear arm, same test).** Prediction: RR is significant (Holm)
at 30, 25 and 20 m and not significant at 120 and 80 m; 60 m is a guess (not significant).

**Secondary, descriptive.** Mean speed of human drivers does not fall by more than 5 % at 40 m (drivers in the model do not
slow for fog), and rear-end crashes are the most common added type at 40 m.

Success = H1 meets its bar, the result file reproduces the prose, and the default-off regression and the speed check passed
(they did: per-copy counters identical, speed ratio 1.023 pooled over 3 interleaved pairs of 5 runs).
