# Predictions, 2026-12-29 (written before the run)

Change under test: `Behaviour.react_lead` (a human driver notices that the vehicle ahead brakes harder than 3 m/s^2 only after their own reaction time,
0.7 to 1.5 s) and `Behaviour.aeb_false` (false alarms per hour of driving in cars with emergency braking, AEB; the memory `aeb_hold_s` prolongs them).

Setting: Oakland at night (`sight_ped` 30 m). Half of the human-driven cars and vans have AEB that sees up to 40 m and misses half of its 0.2 s frames.
Three arms in one compiled program, each with 180 false alarms per hour of driving: raw_false (no memory), mem_false (1 s memory),
mem_false_instant (1 s memory, followers without a reaction time). Two batches (seeds 91 and 92) of 32 copies per arm, pooled: 64 copies per
arm, 120 s warm-up, 600 s measured. One look. Outcome: rear-end crashes in which a car with AEB is struck, per km that cars with AEB drive.

Seen before writing this: pilots (seeds 90, 93, 94 and 95, with 20, 60 and 120 alarms per hour). Without a reaction time: one rear-end crash of any kind in about
26,000 alarms held for 1 s, so the question could not be asked with the old simulator. With it: 5 struck in 21,500 alarms with the memory, 2 in 21,300 without, 0 in 21,700
with the memory and no reaction time. The pilots are not pooled with the run. The plan was changed after the pilots: a fourth arm without false
alarms was dropped and the alarm rate raised to 180 per hour, to give H1 more crashes.

**H1 (primary).** The memory makes false alarms dangerous: RR = rate(mem_false) / rate(raw_false) > 1. Exact conditional Poisson test, bar RR > 1 and
two-sided p < 0.05. Expected about 45 against 18 crashes (RR 2.5), power about 0.9; at RR 2 it is about 0.7.

**Secondary, Holm-corrected pair, same test, two-sided.** S1: mem_false / mem_false_instant > 1, so the reaction time matters. S2: pedestrian strikes by
cars with AEB, mem_false / raw_false < 1, so the memory still protects pedestrians while false alarms go on.

Descriptive, no test: the false-alarm rate per 1000 km at which the memory adds as many rear-end crashes as it prevents pedestrian strikes.

180 alarms per hour is far above any real system. It is chosen for counts. The break-even assumes that crashes grow in proportion to alarms.
The direction of S1 is built in. The direction of H1 is partly built in, since a longer brake takes more speed off. The sizes are not.
What would count against the reading: variance / mean of the count per copy well above 1.
