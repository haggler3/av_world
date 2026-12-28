# Predictions, 2026-12-28 (written before the run)

Change under test: `Behaviour.aeb_miss` (share of frames in which emergency braking fails to detect a pedestrian), `aeb_miss_s` (length of one
miss-or-see spell, 0 = one draw for good) and `aeb_hold_s` (a pedestrian detected within this many seconds still counts as seen).

Setting: Oakland at night (`sight_ped` 30 m), every human-driven car and van has AEB that sees up to 40 m, `aeb_miss` 0.5 in every arm with misses.
Seven arms in one compiled program: none, perfect, persistent, second (1 s spells), flicker (0.2 s spells), second_mem and flicker_mem (the
same with a 1 s memory). Two batches (seeds 81 and 82) of 24 copies per arm, pooled: 48 copies per arm, 120 s warm-up, 600 s measured. One look.
Outcome: pedestrian strikes by cars and vans per km they drive.

Seen before writing this: a pilot (seed 80, 10 copies, 600 s) with strikes none 33, perfect 0, persistent 30, second 26, flicker 21, second_mem 11,
flicker_mem 2. The pilot is not pooled with the run.

**H1 (primary).** Memory repairs flicker: RR = rate(flicker_mem) / rate(flicker) < 1. Exact conditional Poisson test, bar RR < 1 and two-sided
p < 0.05. Expected about 100 strikes in flicker and 10 to 25 in flicker_mem. Power above 0.99 at RR 0.25, and 0.8 needs only 33 strikes per arm at RR 0.5.

**Secondary, Holm-corrected pair, same test, two-sided.** S1: persistent / flicker, without memory. The pilot says 1.4; at about 100 and 140
strikes the power is about 0.75, so a null here would be weak evidence. S2: second_mem / second < 1 (pilot 0.41).

The direction of H1 is partly built in: with independent frames a 1 s memory leaves a miss share of 0.5^6 = 0.016. The size in strikes is not,
because braking may start late. A memory cannot change `persistent`, by construction, so that arm is not run twice.
What would count against the reading: variance / mean of strikes per copy well above 1, or driven km that differ a lot between arms.
