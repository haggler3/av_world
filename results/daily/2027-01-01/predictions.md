# Predictions, 2027-01-01 (written before the run)

Change under test: `Behaviour.clear_plan` with `J["link_clear"]` (streets cleared of parked cars; elsewhere a pedestrian who crosses between the
junctions sees an approaching car only within `mid_hide` = 15 m).

Setting: Oakland by day, `mid_rate` 300 per km of street per hour. Budget: 20 % of the 67.8 km of street on which people cross. Six arms in one program: parked cars
everywhere; random streets cleared (4 draws); the streets with the most strikes in one training copy (a short record, 8 minutes of one city); the streets
that the most vehicles pass; the streets with the most strikes in all 16 training copies; every street clear. Plans come from seed 120. Test: seeds 121 and 122, 12 copies per
arm each, pooled: 24 copies per arm, 120 s warm-up, 480 s measured. One look.

Outcome: mid-block pedestrian strikes per crossing.

Seen before writing this: a pilot (seeds 118 and 119, 4 test copies per arm, 180 s, 10 % budget) and the training run (455 strikes). Two choices were made from them. The
first primary rule was vehicles times speed squared at a 10 % budget; it held 24 % of the training strikes against 24 % for the plain vehicle count, so the
simpler rule replaced it. At 10 % the expected effect was too small for the time available, so the budget became 20 %. Neither seed is pooled with the test.

**H1 (primary).** Clearing by traffic beats clearing at random: RR = rate(flow) / rate(random) < 1. Exact conditional Poisson test, bar RR < 1 and two-sided
p < 0.05. The flow plan held 45 % of the training strikes and random plans hold about 20 %; an open kerb removes 76 % of strikes. Expected
RR = (1 - 0.76 x 0.45) / (1 - 0.76 x 0.20) = 0.78. Simulated power 0.98 there, 0.82 if the flow plan holds 38 %.

**Secondary, Holm-corrected pair, same test, two-sided.** S1: flow / parked < 1 (expected 0.66, power 1.00). S2: flow / short record < 1 (expected 0.88,
power about 0.5, so a null result there says little).

Descriptive, no test: random, short record, full record and every street clear against parked; flow against the full record; the share of strikes each plan holds in
training and in fresh copies.

What is built in: clearing a street lowers strikes there. Whether traffic finds the streets that matter is not. What would count against the
reading: variance / mean of the count per copy well above 1.
