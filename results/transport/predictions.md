# Pre-registration: do relative effects measured in a riskier world transport to the calibrated one?

Written 2026-12-11 before the main run. A pilot (8 copies x 300 s per cell, seed 101, not part of the test) motivated it:
fog at 40 m multiplied crashes ~3-4x in calibrated Oakland but only ~1.1x in the `avlab.paired.STRESS` world
(1,290 crashes per 1,000 vehicle-hours). Scaling only the calibrated mistake rates (x0.2, x5) barely moved the base rate,
so the ladder interpolates toward STRESS instead.

**Worlds** (base-rate ladder, all-human Oakland): every STRESS knob k set to calib_k + f (stress_k - calib_k), f in {0, 0.1, 0.3, 1}.
**Interventions**, each against the same world without it: fog (`sight=40`) and faster desired speeds (`v0_scale=1.25`).
**Design:** 96 copies per arm at f=0, 32 at f=0.1 and 0.3, 16 at f=1; 120 s warm-up, 600 s counted; seed 2027 (fresh).
**Effect:** RR = rate(intervention) / rate(none), exact conditional Poisson interval. log RR variance 1/k1 + 1/k0 (0.5 added to zero counts).

| id | hypothesis | test | supported if |
|---|---|---|---|
| H1 | the fog RR differs across the four worlds | Cochran's Q on log RR, 3 df | Holm-adjusted p < 0.05 |
| H2 | the fog RR is smaller in the STRESS world (f=1) than in the calibrated world (f=0) | z on log RR(f=1) - log RR(f=0), one-sided | Holm-adjusted p < 0.05 |
| H3 | the desired-speed RR differs across the four worlds | Cochran's Q, 3 df | Holm-adjusted p < 0.05 |
| D1 | (descriptive) the base rate rises with f | - | reported |

Holm over H1-H3. Whatever the outcome, every RR with its interval is reported. If H1 and H3 both fail, relative effects
transport across base rates in this simulator for these interventions and the paper says so.
