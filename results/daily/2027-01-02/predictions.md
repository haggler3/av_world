# Predictions, 2027-01-02 (written before the run)

Change under test: `Behaviour.walk_plan` with `J["link_walk"]` (people cross more often on some streets than on others) and `avlab.walkdemand`, which makes
the weights from the shops and places to eat in Overture Maps.

Setting: Oakland by day, `mid_rate` 300 per km of street per hour on average, half of it spread evenly and half following the shops. Parked cars hide approaching
traffic beyond 15 m (`mid_hide`). A city clears parked cars from 20 % of the street length. Five arms in one program: no clearing; random streets (4 draws); most
traffic q; most people w; largest product q w. Traffic comes from seed 130. The rules see the true w, so this is the best case for a city that counts people.
Test: seeds 131 to 136, pooled. Copies per arm: flow 192, both 192, random 48, walk 48, parked 24. 120 s warm-up, 480 s measured. One look.

Outcome: mid-block pedestrian strikes per crossing.

Seen before writing this: the training run (seed 130) and a pilot with parked cars everywhere (seeds 127 and 128), together 1406 strikes. Share of those strikes on the
streets of each plan: both 0.51, flow 0.44, walk 0.40, random 0.18 to 0.26 (mean 0.21). The pilot set the sample size. None of these seeds is pooled with the test.

**H1 (primary).** Traffic times people beats traffic alone: RR = rate(both) / rate(flow) < 1. Exact conditional Poisson test, bar RR < 1 and two-sided p < 0.05.
Clearing a street removes about 75 % of its strikes, so the expected RR is (1 - 0.75 x 0.51) / (1 - 0.75 x 0.44) = 0.93. That is a small effect. With about
3000 strikes per arm the standard error of log RR is about 0.026 and the power is about 0.8.

**Secondary, Holm-corrected pair, same test, two-sided.** S1: flow / random < 1 (expected 0.79, power 1.00): the traffic rule of 2027-01-01 still works when people
cross near shops. S2: walk / random < 1 (expected 0.83, power 0.97).

Descriptive, no test: each plan against no clearing; walk against flow; both against walk; the share of strikes each plan holds in training and in fresh copies.

What is built in: clearing a street lowers strikes there, and more people crossing gives more strikes there. How much the product adds to a car count is not.
What would count against the reading: variance / mean of the count per copy well above 1.
