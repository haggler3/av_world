# Predictions, 2026-12-30 (written before the run)

Change under test: `Behaviour.aeb_confirm` and `aeb_window` (emergency braking, AEB, acts only on something detected in at least m of the last n steps
of 0.2 s) and `Behaviour.aeb_false_s` (how long one false detection lasts).

Setting: Oakland at night (`sight_ped` 30 m). Half of the human-driven cars and vans have AEB that sees up to 40 m, misses half of its frames
independently, and has 180 false detections per hour of driving. Followers need 0.7 to 1.5 s to notice hard braking (`react_lead` 1). Five arms in one program:
raw (no memory), mem (1 s memory), conf_mem (2 detections in 3 steps, then a 1 s memory), mem_long and conf_mem_long (the last two with false
detections that last 1 s). In every arm a detection counts only from the step in which the pedestrian stepped out and was in range. Two batches (seeds 101 and 102)
of 16 copies per arm, pooled: 32 copies per arm, 120 s warm-up, 600 s measured. One look.

Outcome: pedestrian strikes by cars with AEB plus rear-end crashes in which a car with AEB is struck, per km those cars drive.

Seen before writing this: the 2026-12-29 result (64 copies per arm: 54 such crashes without a memory, 73 with one) and one pilot (seed 100, 4 copies per arm, 180 s:
0 or 1 crash in every arm, so it says nothing). The pilot is not pooled with the run.

**H1 (primary).** Confirmation with a memory beats the better of yesterday's two designs: RR = rate(conf_mem) / rate(raw) < 1. Exact conditional Poisson test,
bar RR < 1 and two-sided p < 0.05. Expected about 4 against 27 (RR 0.15), simulated power 0.99; it is 0.87 at RR 0.3 and 0.50 at RR 0.5.

**Secondary, Holm-corrected pair, same test, two-sided.** Rear-end crashes in which a car with AEB is struck, per km. S1: conf_mem / mem < 1.
S2: conf_mem_long / conf_mem > 1, so confirmation fails against false detections that last.

Descriptive, no test: strikes conf_mem / mem (the cost of waiting, too few strikes to test), and conf_mem_long / mem_long.

What is built in: with a false detection in 1 % of the steps, two in three steps are about 50 times rarer than one, so the direction of S1 follows from the rule.
Not built in: how many pedestrians the wait costs, and so H1. What would count against the reading: variance / mean of the count per copy well above 1.
