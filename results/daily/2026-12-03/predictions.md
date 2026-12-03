# Pre-registration 2026-12-03 (written before the experiment runs)
Change: `avlab.pfail`, an estimator of the failure PROBABILITY p of a falsification scenario family (not only a search for
examples). Cross-entropy importance sampling with a Beta-product proposal (mixed with 10 % uniform), fitted on weighted
elites of the smooth score over S=3 stages of 256 simulations, then 256 final draws give an unbiased estimate
p_hat = mean(1[fail] / q(theta)). Same 1024-simulation budget as `avlab.falsify`.
Truth: 262144 uniform draws, 1022 failures, p = 0.00390 (results/falsify/pfail_truth.json, run before any estimator code).
H1 (primary): at 1024 simulations the CE-IS estimator has a smaller mean squared error than plain Monte Carlo
  (p_hat = failures/1024). Direction: MSE ratio MC / IS > 1. Expected ratio 3-10.
Test: 60 paired replications (same seed index; keys differ by method), per-replication squared errors, two-sided Wilcoxon signed-rank, bar p < 0.05.
Power: plain MC has about 4 failures per 1024 (relative sd ~50 %); an IS relative sd of 25 % or lower would give a >0.9 chance
  of a paired difference at 60 reps.
Secondary (Holm, m=2): (a) bias: mean of (p_hat / truth - 1) of CE-IS is within +-15 % (|mean| < 2 SE and CI contains 0);
  (b) 95 % normal interval from the weighted sample covers truth in at least 90 % of 60 replications.
Success = H1 meets its bar. Null results are kept.
Addendum (before the 60-rep run): a 6-rep quick run (seeds 3000+, results/falsify/pfail_quick.json) already showed the default
config WORSE than Monte Carlo (MSE ratio 0.17). Probes on other seeds (9000+, 24 reps) of five variants gave MSE/p^2 of 0.45-2.5
against 0.25 for Monte Carlo. H1 stays as written and is run on the default config; I now expect it to FAIL. A tuned variant
(lam 0.3, 3 x 192, final 448, rho 0.15, alpha 0.5) is also run and reported descriptively, without a test.
