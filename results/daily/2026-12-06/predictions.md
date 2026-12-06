# Pre-registered predictions, 2026-12-06 (written before the full run)

Seen before writing: a quick probe (N = 8192, 4 delays) gave a no-reflex onset of 0.58 s at step 0.2 and 0.52 s at step 0.05
(bootstrap 95 % 0.55-0.61 and 0.50-0.58). The full run uses a different N (65,536) and a wider delay grid (0.3-1.5 s).

H1 (step size). No-reflex onset delay (rate crosses 0.1 %), N = 65,536 shared scenarios: onset(0.2 s) > onset(0.1 s) > onset(0.05 s),
and the 95 % intervals of onset(0.2) and onset(0.05) do not overlap. The 0.75 s reference reaction time stays above all of them
(a smooth IDM AV can beat a 0.75 s reactor), so the 2026-12-05 prediction [0.60, 0.90] s is again rejected, now for a reason that
is not a grid effect.
H2 (dose curve, delay 1.5 s, no step change vs 0.05 s): failure rate falls monotonically with reflex range 0, 2, ..., 16 m, and
the range that brings it below 0.1 % is <= 12 m at both steps.
H3 (nesting, Holm over the 8 consecutive range pairs, step 0.2): failures at the larger range are a subset of failures at the
smaller range: for every pair the share of larger-range failures that are NOT failures at the smaller range is < 10 %.
