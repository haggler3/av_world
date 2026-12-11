# Do relative effects transport across base rates? (pre-registered 2026-12-11)

Pre-registration: `predictions.md` (committed in a8a513b before the run). Code: `avlab/transport.py`. Run: 23 min on 4 CPU cores.

| world | base rate / 1000 veh-h | fog RR (95 %) | speed x1.25 RR (95 %) |
|---|---|---|---|
| f = 0 (calibrated) | 6.8 | 3.02 (2.19-4.23) | 2.29 (1.63-3.26) |
| f = 0.1 | 116 | 1.31 (1.12-1.52) | 1.28 (1.10-1.50) |
| f = 0.3 | 342 | 1.17 (1.07-1.28) | 1.17 (1.07-1.28) |
| f = 1 (stress) | 1,007 | 1.12 (1.04-1.20) | 1.13 (1.05-1.21) |

* **H1 supported:** the fog RR differs across worlds (Cochran Q 37.6, Holm p 7e-8).
* **H2 supported:** it is smaller in the stress world (ratio of RRs 0.37, z -6.0, Holm p 3e-9).
* **H3 supported:** the desired-speed RR differs across worlds (Q 18.1, Holm p 4e-4).

The excess (extra crashes per 1,000 vehicle-hours) rises nine-fold along the ladder, so neither the ratio nor the difference is
invariant. Amplifying every human risk to make crashes frequent changes the answer, and buys only ~1.5x in detection time because
the effect it detects shrinks. Paper: `paper/tmlr/main.pdf`, Section 7 and Figure 8.
