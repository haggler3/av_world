# 2026-12-01 pre-registration (written before the full run)

Change: `avlab.falsify` gets a plateau-free score (`smooth_score`) and a restart search (`cem_restarts`). `xnet/` untouched.
Probe (10 seeds, keys 1000+s, used to choose R=4, G=2): median distinct failures plain CEM 1.0, smooth R=1 1.0, smooth R=4,G=2 2.5.

**H1.** At equal budget (1024 simulations per search, 128 per generation), the restart search (R=4 restarts x G=2 generations,
smooth score) finds more distinct avoidable failures (greedy, unit-cube distance >= 0.15) per seed than the plain CEM of
2026-11-30 (R=1, G=8, old score). 40 paired seeds, keys 5000+s (fresh; not the probe keys). Two-sided Wilcoxon signed-rank,
bar p < 0.05, direction restarts > plain. Expected paired median difference about +1.5; with 40 seeds the exact Wilcoxon has
power > 0.8 for a shift of that size when the per-seed SD is ~3.

**Secondary (Holm over 3, family-wise 0.05):**
- S1: distinct failures, restarts vs uniform random (same budget). Uncertain; probe suggests parity (random median ~4).
- S2: seeds with at least one failure, restarts vs plain CEM (exact binomial on discordant seeds). Prediction restarts > plain.
- S3: distinct failures, smooth R=1,G=8 vs plain CEM (does the score alone help?). Prediction: no (probe 1.0 vs 1.0).
Sanity: a clean-sensor AV (no delay, no reflex) gets 0 failures under the restart search in every seed.
