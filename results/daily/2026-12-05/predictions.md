# Pre-registration 2026-12-05 (written before the full run; a 32k-point probe of five cells only checked that the code runs)
Change: avlab.latbudget = the lane falsifier's failure rate over a grid of perception delay x reflex range, on ONE shared set of
N scenarios (paired), with a bootstrap onset delay d* (delay at which the rate crosses 0.1 %, linear in delay) per reflex range.
H1 (primary): with reflex range 0 m, the 95 % bootstrap interval of the onset delay d* lies inside [0.60, 0.90] s, i.e. the AV stack
  starts to fail when its delay exceeds the avoidability reference's reaction time (0.75 s; falsify.REF_REACT).
  Reason: the reference sees the hazard instantly and reacts after 0.75 s; an AV whose view is older than that cannot be "avoidable-safe".
  A miss (d* far below, e.g. 0.3 s, because of the 0.2 s step and the compensation error; or far above) falsifies it.
Grid: delay in {0.5,0.6,0.7,0.75,0.8,0.9,1.0,1.25,1.5,2.0} s x range in {0,5,10} m, N = 131072 shared scenarios, bootstrap 400 resamples.
Test/bar: bootstrap interval of d* inside [0.60, 0.90]. Power: at delay 0.9 the probe rate was ~2 %, so ~2600 failures; at 0.1 % the
  threshold is resolved by ~130 failures: the interval on d* is expected to be < 0.1 s wide.
Secondary (Holm, m=2): S1 nesting at delay 2.0: share of scenarios failing with the 10 m reflex that also fail with no reflex
  > 0.9 (exact one-sided binomial). S2 at delay 2.0, scenarios failing with range 5 but not 10 vs the reverse (exact sign test, two-sided): range 10 fails less.
Known weakness: if no cell shows a rate above 0.1 % for range 10 (reflex fixes everything), d* is undefined for that range and is reported as "not reached".
Success = H1 meets its bar.
