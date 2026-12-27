# Predictions, 2026-12-27 (written before the run)

Change under test: `Behaviour.mid_judge`. 0: a pedestrian who crosses between the junctions judges a gap by time (a car must be farther
than v g). 1: by distance (farther than `mid_vref` g with mid_vref = 10 m/s = 36 km/h, whatever the car's speed v).

Setting: Oakland by day, human drivers, 300 attempts per km of link per hour, margin 0. Four arms in one compiled program: judge by time or
distance, posted limits or 30 km/h on every street. Two batches (seeds 73 and 74) of 20 copies per arm, pooled: 40 copies per arm,
120 s warm-up, 480 s measured. One look, no early stop.

Seen before writing this: a quick run (seed 71, 8 copies, 180 s) with 13, 8, 21 and 9 strikes in time_posted, time_30, dist_posted, dist_30,
and yesterday's run (seed 61), where the limit gave RR 0.73 for time judges.

**H1 (primary).** The limit protects distance judges more. RR = strikes per crossing at 30 km/h over posted limits.
RRR = RR_dist / RR_time < 1. Test: Wald z on log RRR with variance sum 1/k over the four counts (Poisson). Bar: RRR < 1 and two-sided p < 0.05.
Expected RRR 0.65. Expected counts, from yesterday's 170 and 124 at 24 copies: about 280, 205, 460, 220, so the standard error is 0.125 and
the power is about 0.93 (0.80 at RRR 0.70).

**Secondary, Holm-corrected pair, exact conditional Poisson tests.** S1: dist_30 / dist_posted < 1. S2: dist_posted / time_posted > 1.

Descriptive: the limit for time judges (a repeat of yesterday's H1 on new seeds), distance against time at 30 km/h, impact speed.

The direction is partly built in: at 40 km/h a distance judge accepts a shorter time gap by design. The size is not, because drivers brake.
What would count against the reading: variance / mean of strikes per copy well above 1, or crossings that differ a lot between arms.
