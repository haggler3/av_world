# 2026-12-23 predictions (written after quick runs and pilots, before the two test runs)

All runs: no AVs, calibrated drivers, `sight_ped` 30 m (night), 600 s after a 120 s warm-up. `xnet/` is not changed.

Pilots seen before writing this. Oakland, 8 copies x 240 s: 19 strikes at posted limits, 0 with a 30 km/h city limit.
Oakland, 6 copies x 120 s: 10 strikes and 3.8 expected deaths (posted), 7 and 0.08 (40 km/h cap). Boston, 8 dark copies x 240 s:
12 strikes. Boston quick run, 6 copies x 120 s: 1 strike (raw), 4 (EB), 2 (SPF). None of these copies is used below.

## Idea 1: empirical Bayes lighting plans from a short record (`avlab.lightseb`)

The SPF is fitted on Oakland and Squirrel Hill. City of the test: Boston, 926 crosswalks, K = 93 lights.
History: 64 dark copies, seed 31. Each copy is one record (about 4 strikes). Test: seed 32, 3 arms x 64 copies: raw plan, EB plan
(copy i uses the plan from record i) and the SPF plan (uses no strikes).

- H1 (primary): strikes per vehicle-km, EB / raw, is below 1. Exact conditional Poisson test, two-sided p < 0.05.
  Expected RR 0.70. Needed per arm for power 0.8: 2 (1.96 + 0.84)^2 / (log 0.70)^2 = 123 strikes. The pilot rate gives about 190
  in the raw arm. Yesterday's rule without crash data failed in a new city, so H1 can fail.
- S1: EB / SPF differs from 1. Guess: below 1, about 0.9; underpowered.

## Idea 2: which strikes kill (`avlab.severity`)

Risk of death at impact speed v (Hussain et al. 2019): P(v) = 1 / (1 + exp(-ln(1.11) (v - 57))), v in km/h.
Oakland, seed 33, 3 arms x 48 copies: posted limits (16 of 622 links are at 56 to 64 km/h, the rest at 40), a 40 km/h cap,
a 30 km/h cap. The 40 km/h cap changes only those 16 links.

- H2 (primary): expected deaths per vehicle-km, cap40 / posted, is below 1. Permutation of copies, two-sided p < 0.05.
  Expected RR 0.1. At 230 strikes with mean risk 0.2 the posted arm has about 45 expected deaths; power is near 1.
- S2: strikes per vehicle-km, cap40 / posted, differs from 1. Guess 0.7. Permutation of copies.
- S3: the deaths ratio divided by the strikes ratio is below 1 (the cap makes strikes milder, and does more than prevent them). Bootstrap.
- S4: expected deaths per vehicle-km, cap30 / cap40, is below 1. Permutation of copies.

H1 and H2 are separate questions on separate data; both p-values are also Holm-corrected as a pair. Holm over S1 to S4.
Descriptive, no test: city speed in each arm; the share of later strikes covered by each plan against record length.

## Replication of S1 (written after the results of both test runs, before its own run)

S1 came out at 0.65 (0.47 to 0.91), p 0.009. That does not fit the dark history copies: there the EB plans built from one record cover
64.0 % of the strikes in the other 63 records and the SPF plan covers 64.0 %. Equal cover predicts RR near 1.
Rerun: seed 34, the same plans, 2 arms x 128 copies (each record's EB plan twice). R1: strikes per vehicle-km, EB / SPF.
Prediction: the interval contains 1 and the estimate is between 0.85 and 1.15. S1 is called a finding only if this run repeats it
(two-sided p < 0.05, same direction).
