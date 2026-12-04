# Pre-registration 2026-12-04 (written before the full run; a 2-seed quick run only checked that the code executes)
Change: avlab.failmap = (a) uniform Monte Carlo map of the lane falsifier (failure rate with Wilson interval, k-means modes, rate by
fifth of each parameter); (b) mode_search, a cluster-guided search (256 uniform draws, then 3 rounds of 256 draws from k-means clusters of
the failures found so far, cluster chosen with probability ~ 1/(1+size), 10 % uniform). Budget 1024 simulations per seed, as in 2026-12-02.
H1 (primary): mode_search finds MORE avoidable failures per 1024 simulations than restart CEM (cem2, R=4, n=64, G=4, smooth score),
  30 paired seeds (mode_search key 3000+s; cem2 key 1000+s). Direction: ratio of totals > 1. Expected ratio 2-5 (local sampling around known failures).
Test: two-sided Wilcoxon signed-rank on per-seed counts, p < 0.05. Power: cem2 median 6 per seed (saved falsify2.json), a ratio of 2 is a paired
  shift of ~6 with per-seed sd ~4: power > 0.9 at 30 seeds.
Secondary (Holm, m=2): distinct failures (radius 0.15) guided vs cem2; share of ground-truth mode centres covered (radius 0.2).
Known weakness stated in advance: the ground-truth map may show one broad mode (k=1), in which case coverage is uninformative and yield measures exploitation only.
Success = H1 meets its bar.
