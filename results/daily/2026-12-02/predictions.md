# Pre-registration 2026-12-02 (written before the run)
Change: avlab.falsify gains `cem2` (restarts R and a smooth score) so the search can be compared with random sampling.
Smooth score: s = min AV gap if the reference driver avoids, else 50 - ref_min_gap (ref_min_gap <= 0), so near-avoidable cases rank first.
H1 (primary): CEM with R=4 restarts of (n=64, G=4) AND the smooth score finds MORE avoidable failures than random sampling
  per 1024 simulations (30 paired seeds, seeds 1000+s / 2000+s as before). Direction: ratio of total failures > 1.
Test: two-sided Wilcoxon signed-rank on per-seed failure counts, bar p < 0.05. Expected effect: ratio ~1.5-3.
Power: random median 4, per-seed sd ~3 in the saved run (results/falsify/falsify.json); paired shift of 3 gives power > 0.8 at 30 seeds.
Secondary (Holm, m=2): restarts only vs random; smooth score only vs random (same test).
Sanity: clean-sensor AV must give 0 failures for the H1 variant.
Success = H1 meets its bar. A null result is kept.
