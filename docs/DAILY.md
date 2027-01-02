# Daily research log

One entry per day, newest first. Each entry: the ideas kept, the pseudocode, the result, the figures, and what to try next. The
search behind each day's choice (candidates, probes, scores) is in `results/daily/<date>/search.json`.

## Foundations backlog (one per day, see `.claude/skills/daily-research/SKILL.md`)

Changes that add a capability. Several earlier ideas were dropped because one of these was missing.

1. ~~**Per-crash event log**~~ (done 2026-11-19: `avlab.crashlog`, one row per vehicle that becomes a wreck, with time, place,
   impact speed, role and link, plus vehicle-seconds per link; read-only over `xnet.sim.step(diag=True)`, no `xnet/` change).
   Other party of rear-end crashes done 2026-12-18 (`other*` columns, `avlab.whohit`). Still open: the other party of
   junction and lane-change crashes (the conflict index is not in `diag`).
2. ~~**Friction that varies by street**~~ (done 2026-11-18: `xnet.sim.patch_links` + `Behaviour.patch_friction`; patchy ice at mean 0.7 gave 3.3x the crashes of uniform 0.7).
3. **Visibility (rain, night)**: a per-copy sight distance that limits what drivers and AVs observe. AV half done 2026-11-23
   (`avlab.visibility`, the AV's leader is hidden beyond sight, optional phantom obstacle at the sight edge; no `xnet/` change).
   Human half done 2026-12-08 (`Behaviour.sight`, default off: leader, stop line / signal, crosswalk and parked van hidden
   beyond sight). Drivers who slow in fog done 2026-12-09 (`Behaviour.fog_adapt`, default off). Fog per street done 2026-12-10 (`J["link_fog"]`, `avlab.fogbank`); masks by rule (speed class, matched length) 2026-12-11 (`avlab.linkmask`). Sight at junction gap acceptance done 2026-12-16 (`Behaviour.sight_gap`); a wait before accepting a gap in fog 2026-12-17 (`Behaviour.gap_wait`). Still open: a driver on a clear link seeing into a bank. Per-street speed limits done 2026-12-12 (`avlab.linkmask.set_limit`). Per-copy limits done 2026-12-13 (`Behaviour.vsl` with `J["link_vsl"]`, a fog-triggered variable limit). Partial compliance done 2026-12-14 (`Behaviour.vsl_comply`). Compliance tied to driver speed done 2026-12-15 (`Behaviour.vsl_comply_fast`). Still open: compliance tied to `aggr`. Night (pedestrians seen late, cars seen by their lights) done 2026-12-21 (`Behaviour.sight_ped`); street lights per crosswalk done 2026-12-22 (`Behaviour.lit_plan`).
4. ~~**AV sensor noise**~~ (done 2026-11-20, second run: `avlab.sensornoise`, range / speed error and missed detections on the leader,
   per step, fixed seed; the envelope absorbs it). ~~Correlated misses~~ (done 2026-11-21: `avlab.tracker`, memory in the policy slot through `aux`, Markov misses and a hold tracker). ~~Latency~~ (done 2026-11-22: `avlab.latency`, a ring of delayed leader observations plus constant-velocity prediction). Backlog 4 is closed. Short-range zero-delay fusion added 2026-11-27 (`avlab.reflex`); its faults (bursty misses, range noise) 2026-11-28 (`avlab.reflexfault`).
5. **A speed benchmark** (timing tool `avlab.speedcheck` added 2026-11-18; still to do: the failing test) in `tests/` that fails when 200 steps of 16 Oakland copies get more than 5 % slower.
6. **Seeds on every AVBench row**: the leaderboard with 95 % intervals from several random streams.
7. **A scenario generator** (failure map and cluster-guided search done 2026-12-04, `avlab.failmap`; restarts done 2026-12-02, 2.4x random; lane-level part done 2026-11-30: `avlab.falsify`, a 7-parameter lane scenario, an avoidability
   reference driver and a cross-entropy search; plain CEM did not beat random sampling per run). Finer-step budget done 2026-12-06 (`avlab.latfine`). Still open: a search that
   does not collapse (restarts, a mixture, or a failure classifier), and city-level behaviour parameters.
8. ~~**Sequential tests**~~ (done 2026-12-24: `avlab.seqtest`, stops a comparison of two crash rates when the counts have decided). Still open:
   a stratified version (by street or crash type), a version for paired worlds (`crn`), use in AVBench.
9. ~~**Emergency braking in human-driven cars**~~ (done 2026-12-25: `Behaviour.p_aeb`, `Behaviour.aeb_ped`, `avlab.aeb`). Missed detections and a track memory done
   2026-12-28 (`Behaviour.aeb_miss`, `aeb_miss_s`, `aeb_hold_s`, `avlab.aebmiss`). ~~False alarms~~ done 2026-12-29 (`Behaviour.aeb_false`, `avlab.aebfalse`). Confirmation in m of n steps and false detections that last done 2026-12-30 (`Behaviour.aeb_confirm`, `aeb_window`, `aeb_false_s`, `avlab.aebconfirm`). Still open: false detections tied to a place, a reaction delay (about 1 s of slack at 47 km/h, so a short one does nothing).
10. ~~**Pedestrians away from the junctions**~~ (done 2026-12-26: `Behaviour.mid_rate`, `Behaviour.mid_margin`, `avlab.midblock`). Still open:
   ~~pedestrians who judge distance instead of time~~ (done 2026-12-27: `Behaviour.mid_judge`, `avlab.midjudge`), both halves of a two-way street in one walk, gaps misjudged in the dark,
   ~~parked cars that hide them~~ (done 2026-12-31: `Behaviour.mid_hide`, `avlab.midhide`), ~~parked cars per street~~ (done 2027-01-01: `Behaviour.clear_plan`, `avlab.clearkerb`), ~~crossings where people walk instead of evenly along every street~~ (done 2027-01-02: `Behaviour.walk_plan`, `avlab.walkdemand`, Oakland only),
   walking weights for the other cities and from bus stops, weights fitted to counted crossings.

11. **A reaction time for human followers** (added 2026-12-29: `Behaviour.react_lead`, default off; only hard braking of the leader has to be noticed). Still open: rear-end
   calibration with it on, the earlier rear-end results rerun with it (AV share, fog, friction), a reaction time to lane changes.

## What to try next (running list)

000000000000000000000000000. **People cross where the shops are** (2027-01-02): clearing parked cars by people x traffic had 0.91x (0.87 to 0.96) the strikes of clearing by traffic alone, and traffic alone still beat
   random streets (0.76x, 0.71 to 0.82). Next: weights with an error (a city never knows them exactly); the same rules in a city they have not seen; a share of shop crossings (`SHOPS`) from counts;
   bus stops; a 30 km/h limit on shop streets.

00000000000000000000000000. **Which streets to clear of parked cars** (2027-01-01): clearing the 20 % of street length with the most traffic had 0.84x (0.74 to 0.95) the strikes of clearing random streets, and
   0.84x (0.74 to 0.95) those of a plan from a short crash record. Next: the traffic rule in a city it has not seen; a 30 km/h limit against cleared streets; ~~`mid_rate` per street from shops and stops~~ (shops done 2027-01-02); a budget curve
   10 to 50 %; drivers who go faster where the parked cars are gone.

0000000000000000000000000. **Parked cars** (2026-12-31): pedestrians who see only 15 m past parked cars were struck 4.2x (3.4 to 5.3) as often as at an open kerb; with emergency braking in every
   car 0.094x (0.044 to 0.18). Next: the same with AEB that misses frames and has to confirm (`aeb_miss`, `aeb_confirm`), since a short view leaves little time for a second look; ~~parked cars per
   street, then which kerbs to clear first~~ (done 2027-01-01); pedestrians who stop at the edge of the parked cars to look; a 30 km/h limit against clear kerbs.

000000000000000000000000. **Confirming a detection** (2026-12-30): 2 detections in 3 steps before braking, then a 1 s memory, had 0.42x (0.20 to 0.82) the strikes plus crashes from
   behind of acting on every detection; false detections that last 1 s pass the rule (5.9x, 2.8 to 14.6). Next: a curve over `aeb_confirm` and `aeb_false_s`; false detections tied to a place;
   rear-end calibration with `react_lead` on; a speed test that counts compiled operations, since today's timing pairs differed by up to 15 % on the same program.

00000000000000000000000. **False alarms and the driver behind** (2026-12-29): a 1 s memory in AEB made false alarms 9.4x (4.5 to 22.6) as likely per km to end in a rear-end crash, and only
   because followers now need time to react (`Behaviour.react_lead`). Next: ~~confirm a detection in m of n frames before braking~~ (done 2026-12-30); calibrate rear-end crashes with `react_lead` on;
   phantom braking of AVs (`p_ghost`) with human followers who need time.

0000000000000000000000. **Missed pedestrians in AEB** (2026-12-28): at the same half of frames missed, a 1 s memory cut strikes to 0.013x (0.0003 to 0.074) when
   misses last one frame and to 0.48x (0.34 to 0.69) when they last 1 s. Next: ~~false alarms, which a memory prolongs~~ (done 2026-12-29), against misses at a fixed detector
   curve; a dose curve over `aeb_hold_s` and `aeb_miss_s`; the same misses on the AV's view of pedestrians.

000000000000000000000. **Judging a gap by distance** (2026-12-27): a 30 km/h limit cut strikes to 0.42x (0.34 to 0.51) for pedestrians who judge distance and
   0.72x (0.60 to 0.87) for those who judge time. Next: a dose curve over `mid_vref` (25 to 50 km/h) and `mid_judge`; the same contrast where only some
   drivers obey the limit; a source for how much people misjudge speed in the dark.

00000000000000000000. **Crossing between junctions** (2026-12-26): 30 km/h everywhere had 0.73x (0.58 to 0.93) the strikes per crossing, AEB in half the
   cars 0.43x, night 0.97x. Real mid-block deaths happen mostly in the dark, so the model misses something. Next: ~~pedestrians who judge by distance~~ (done 2026-12-27) and
   misjudge in the dark; a city with 56 to 72 km/h arterials; `avlab.crashlog` rows that tell mid-block strikes from crosswalk ones; policies on AVBench with `mid_rate`.

0000000000000000000. **Emergency braking** (2026-12-25): half a fleet with AEB that sees pedestrians in the dark had 0.46x (0.36 to 0.58) the night
   strikes of the same fleet with blind AEB. The sensor was perfect. Next: ~~miss rate~~ (done 2026-12-28) and delay dose curves with `p_dart`; AEB share against
   AV share; rear-end crashes with distracted drivers.

000000000000000000. **Stop when decided** (2026-12-24): `avlab.seqtest` decided a contrast after 8 of 10 minutes. Next: AVBench rows compared with it
   (stop a driver pair when it is decided); a sequential test on paired worlds (`crn`), which should need fewer crashes; a tuned prior
   (`TAU`) for small effects; a speed test in `tests/` that counts compiled operations.

00000000000000000. **Short records and severity** (2026-12-23): with 3 strikes on record an empirical Bayes plan had 0.41x (0.30 to 0.56) the
   strikes of the raw plan in unseen Boston (0.55 with the EB arm rerun; the map did the work, the 3 strikes added nothing); a 40 km/h cap on 16 links cut expected deaths to 0.087x (0.055 to 0.127) in Oakland. Next: ~~the
   cap with partial compliance~~ (done 2026-12-24: 0.78x the strikes at half compliance); lights ranked by expected deaths; an SPF fitted on one city, tested on four; a sight
   distance per driver; lights that move as strikes arrive (a bandit).

0000000000000000. **Street lights** (2026-12-22): lighting the 60 crosswalks with the most past strikes cut strikes to 0.28x a
   random plan (0.20 to 0.38); a rule without crash data failed in a new city (1.29, 0.92 to 1.83). Next: ~~the plan from
   realistic data (1 to 5 strikes city-wide) against an empirical Bayes ranking~~ (done 2026-12-23); a budget curve K = 10 to 200; the rule
   without its traffic term in a third area; ~~pedestrian fatality risk from impact speed on the crash log~~ (done 2026-12-23, `avlab.severity`).

000000000000000. **Night** (2026-12-21): with pedestrians seen only within 30 m, a half-AV city cut its human drivers'
   pedestrian strike rate to 0.79x (0.62 to 0.99, p 0.040), on fewer strikes than planned. Next: replicate on a new seed
   with 96 copies; a `sight_ped` dose curve 15 to 60 m (calibrate to the dark/light pedestrian risk of clock-change
   studies, Sullivan and Flannagan, *Accid. Anal. Prev.* 2002); ~~lit crosswalks
   by link mask~~ (done 2026-12-22, `Behaviour.lit_plan`); split strikes by whether the human's leader was an AV (`avlab.crashlog`).

00000000000000. **Who hits whom** (2026-12-18): in fogged half-AV Oakland humans struck AVs in 85 % of mixed rear-ends,
   but AVs were rear-ended at 0.58x the human rate per hour. Next: the pair split on a clear day with 4x copies; the other
   party for junction and lane-change crashes; struck rate by AV share 0.1 to 0.9.

0000000000000. **Look twice in fog** (2026-12-17): a 3 s wait cut junction crashes per km to 0.68x (0.49 to 0.93) but slowed
   the city 24 % and all crashes per km rose 1.19x (1.01 to 1.40, Holm n.s.), with pedestrian strikes 121 to 166. Next: where
   the extra pedestrian strikes happen (`avlab.crashlog`); a wait only when sight < $v\,t_\text{crit}$; AVs as fogged cross traffic.

~~000000000000.~~ (cautious gap rule done 2026-12-17 as `gap_wait`) **Fog hides cross traffic at junctions** (2026-12-16): junction crashes 10.4x (5.86 to 20.0) when fogged
   drivers judge gaps only within 30 m. Next: a cautious gap rule in fog (wait or creep when the visible stretch is shorter
   than $v\,t_\text{crit}$); a junction-crash sight dose curve 20 to 80 m; AVs as cross traffic in a half-AV fogged city.

00000000000. **The fastest drivers ignore the fog limit** (2026-12-15): 2.67x (1.55 to 4.77) the fast-link crashes of a random
   quarter ignoring it. Next: estimate the speed exponent $b$ with $c$ = 0.5 and 0.9 under both rules; ignoring tied to `aggr`;
   a transition zone upstream of the bank; a vsl dose curve 30 to 56 km/h.

0000000000. **Partial compliance with the fog limit** (2026-12-14): crash rate on fast fogged links fell linearly with the
   share who obey (155, 78.9, 39.7, 0 per 1000 veh-h at c = 0, 0.5, 0.75, 1); no extra cost from mixed speeds (S2 0.51,
   0.30 to 0.84). Next: tie ignoring to `v0f` / `aggr`; a transition zone upstream of the bank; a vsl dose curve 30 to 56 km/h.

~~000000000.~~ (partial compliance done 2026-12-14) **Fog-triggered speed limit** (2026-12-13): a 40 km/h limit in the fogged copies cut fog crashes on fast links
   61 to 1 (0.015x, 0.0004 to 0.089) at no measurable speed cost. Next: partial compliance (a share of drivers ignores the
   limit) and a vsl dose curve 30 to 56 km/h; a transition zone upstream of the bank; speed limit x AV share with per-copy
   limits; why the fogged 40 km/h links had 14 VSL-arm crashes against 4 (rerun on a new seed before believing it).

~~00000000.~~ (per-copy limit done 2026-12-13) **Speed limits per street** (2026-12-12): raising 158 links from 40 to 56 km/h made fog triple their crash rate
   (3.21, 2.49 to 4.16); lowering the 16 fast links to 40 km/h left 3 fog-bank crashes against 106. Next: a default-off per-copy
   limit in `xnet/` (fog-triggered variable limit inside one program); S2 with 4x the copies; absolute excess as outcome; speed
   limit x AV share with `set_limit` (item 5 below).

0000000. **Fog on fast streets** (2026-12-11): pre-registered, fog raised crashes 7.58x (4.25 to 14.7) on 56-64 km/h links
   and 1.27x (0.55 to 2.96) on 40 km/h links. Next: the same masks with `fog_adapt`; a city with more fast links to separate
   speed from corridor (Fifth Avenue carries most of it); raise the limit on a matched set of 40 km/h links (`avlab.linkmask`).

000000. **Fog banks** (2026-12-10): fog on half the streets doubled crashes on those streets (2.03x, 1.28 to 3.29), and
   post hoc almost all of it was on 56 to 64 km/h links (4.64x) with none on 40 km/h links (0.70x). Next: a pre-registered
   test, fast links only vs an equal length of 40 km/h links; re-split the 2026-12-08 uniform-fog crashes by link speed;
   fog banks with `fog_adapt` (does adaptation erase the fast-link excess?); a half-AV city in a fog bank.

00000. **Fog speed adaptation** (2026-12-09): slowing toward the sight-stopping speed cut 40 m fog crashes to 0.18x
   (0.08 to 0.34) at 2.9 % speed. Next: the same at 20 and 30 m sight, where the cap is far below the limit; a per-driver
   compliance $c \sim$ Beta (most drivers under-adapt); fog banks per street with `xnet.sim.patch_links`; a half-AV city in fog.

0000. ~~Speed adaptation~~ (done 2026-12-09). **Fog** (2026-12-08): drivers keep their speed in fog, which real drivers do only in part (Broughton et al. 2007). Add a
   default-off speed adaptation (desired speed capped at a share of the speed that stops within sight) and measure how much of
   the 40 m crash excess it removes; find why the excess at 40 m is pedestrian strikes (crosswalk seen late? crash log);
   a half-AV city in fog (the AVs see through it); fog banks per street with `xnet.sim.patch_links`; sight for cross traffic.

000. **Onset vs step, extrapolated** (2026-12-06): onset 0.559, 0.531, 0.513 s at 0.2, 0.1, 0.05 s. Run 0.025 s and fit the limit; give the reference driver the same delay; add the envelope as a stack; test why 10 to 12 m reflex pairs have too few failures (use N = 1e6 for the tail).

00. **Latency budget at a finer step** (2026-12-05): H1 failed because delay rounds to 0.2 s steps; rerun the grid with the falsifier at DT 0.05 s; add the envelope as a stack; the nested-failure result (10 m reflex failures are a subset of no-reflex failures) invites a reflex-range dose curve.

0. **Failure map of a second AV stack** (2026-12-04): run `avlab.failmap` with the envelope or a 1.0 s latency model; look for k > 1; compare searches by importance-weighted volume, not yield.

1. **Check which random stream the L4 leaderboard used** (carried over). Re-score the rule-based AV on CPU with `unsafe_rbg` and compare with the stored GPU row.
2. **Seeds with intervals on every leaderboard row** (carried over): `avlab.twins.bench` with `restream=1..N`, ~45 min, split over days.
3. **Is the junction-box handoff the cause of the twin divergence in general?** `avlab.twintrace` explained one twin (seed 9). Run it on the other kicks (and a 1 m/s kick to every car) and count, per divergence, whether the first other car is displaced from a junction box.
4. Settle H4's curve shape and H3's wet-road threshold (GPU-sized data).
5. **Speed limit x AV share and x demand** (child of 2026-11-04 idea 1): does an AV-heavy city pay less for a higher limit? Also weight crashes by speed at impact to compare with Nilsson's fatal exponent 4.
6. **Pedestrian crashes carry the speed effect (38 of 57 at x1.3).** Rerun the sweep with pedestrian crossings' yield behaviour varied, or at crossings only.

7. **Friction cliff** (2026-11-08): the finer grid shows no step and the crashes are merge / pedestrian / bicycle, not rear-end. Next: more copies at 0.7 and 0.6 to see whether 0.7->0.6 really doubles, and why bicycle crashes only appear at friction <= 0.5.
10. ~~Does the AV planner read friction?~~ (answered 2026-11-10: no, `friction` appears only in the braking cap, `xnet/sim.py:231`; the AVs' time headway, speed and comfortable braking are fixed.)
8. **Why does a half-AV city lose its advantage when the road is slick?** Rate ratio 0.55 (dry) to 0.95 (friction 0.3), but no single interval excludes 1; ~4x the copies at friction 1.0, 0.6 and 0.3 would decide it (AVBench's wet_road is the rule-based AV's worst scenario).
11. **Why does the AV advantage vanish at speed but not on slick roads?** (2026-11-10) AV / human pedestrian+bicycle strike ratio is 0.33 at friction 0.4 (28 of 139) but 0.91 at limit x1.3 (25 of 61). Split by crash site (crossing vs mid-block) and by the AV's time headway; repeat at 96+ copies at friction 1.0 (only 10 strikes today).
12. ~~Confirm the knee at 0.7~~ (answered 2026-11-11: replicated on a fresh random stream, extra slope 3.4, one-sided p 0.004). Next: a third stream at 0.8 / 0.75 / 0.65 to place the knee more finely (the replication's searched hinge was 0.85 on a 3-point grid).
13. ~~Is the speed-limit elasticity also a knee?~~ (answered 2026-11-11: no, search-corrected p 0.54; a plain power law, b 4.5, is enough.)
14. ~~Why a knee at 0.7?~~ (answered 2026-11-12: not the onset of braking at the cap.) ~~Which of friction's channels makes the knee?~~ (2026-11-13: not the stop line, not the commitment rule; both are almost absent before crashes. By elimination the braking cap carries it, but its rate has no bend.) Next: **the knee may be in what the cap *fails to stop*, not in how often it is hit**: for each car braking at the cap, record the speed it still had when it hit (impact speed) or stopped; test whether the share of cap-braking episodes that end in contact bends at 0.7.
15. ~~A results index~~ (done 2026-11-12: `python -m avlab.resultsindex`, [RESULTS_INDEX.md](RESULTS_INDEX.md); 375 of 479 tracked files are mentioned by no doc or code path, most of them written through a directory variable).
16. ~~Friction tomography~~ (done 2026-11-13.) ~~Give the AVs that estimate~~ (2026-11-14.) ~~The merge channel~~ (2026-11-15: 0.54x.) ~~Confirm on a fresh stream~~ (2026-11-16: 0.63, p 0.076.) ~~Powered confirmation~~ (2026-11-17: 0.81, 0.58-1.12, p 0.20, failed; three streams pooled post hoc 0.70, 0.55-0.90; the estimate shrank each time.) Next: **stop re-testing the same contrast**; instead ask *which* merges caution prevents: split today's 156 AV crashes by merge site (junction vs lane change) and by whether the other car was human, and try a **graded** gap scale (gsc 1.25, 1.35) to see whether the benefit is monotone in caution. Also a harder test with friction varying by street.
17. ~~Crash-rate knee, third stream~~ (pooled 2026-11-14.) ~~Fourth stream~~ (2026-11-15.) ~~Where is the knee?~~ (2026-11-16: 0.56-0.84.) ~~Place it with data~~ (2026-11-17: stream 5 flat from 0.75 to 0.65, 41 vs 40 crashes; set narrows to 0.57-0.72, best 0.65; kink beats smooth p 0.014.) Next: **close the bootstrap's second mode**: 48 copies at friction 0.9 and 0.95 on a sixth stream (no run lies between 0.85 and 1.0), ~10 min; and ask *what changes at 0.65*: crash types per cell at 0.75 vs 0.6 from stream 5 + 4 (the type counts are saved).

18. ~~Merge or port the 2026-11-09 branch~~ (2026-11-15: the 11-05, 11-07 and 11-09 branches are ported to `main`.) Next: explain why sqrt(friction) speed helps the rule-based AV (0.12x) but not the IDM policy (0.78x): rerun both policies in one compiled program at friction 0.45 and 0.4 with 32 copies, split AV crashes by type. Today's result suggests a lead: the IDM policy's gap scale is 1.15, the rule-based AV's 1.25.

19. ~~Doctor~~: `av-world doctor` flags a `python` that differs from the packages' interpreter (2026-11-16); ~~README line~~ (2026-11-17: the install section says to use one interpreter).

20. **Where does ice form?** (2026-11-18) Patchy ice costs what the mixture predicts (0.84x, 0.67-1.07). Next: a mask on bridges,
    shaded or steep links, or one contiguous zone, against a random mask of the same length; and AVs that read the patch map
    (per-link `avlab.stopline.tomography`) and are gap-cautious only on icy links.

21. **Use the crash log** (2026-11-19). (a) Next step 14, what capped braking fails to stop: impact speed of cap-braking cars
    at friction 0.75 vs 0.6. (b) Next step 16, which merges caution prevents: log the gap and gap-cautious AV cells and compare
    crash sites. (c) Why the masked links are riskier when dry (10 vs 0 crashes): rank links by dry crash rate per vehicle-hour and
    check junction count and speed limit; then a mask matched on dry risk.

22. **Formal methods** (2026-11-19, second run). `formal/` proves the AV barrier sound iff friction >= 2/3; the friction-aware fix
    did nothing measurable (0.98). Next: prove the lane-change barriers and the junction margin; the human IDM's collision-freedom
    condition (does it also break at 2/3?); a learned policy behind the barrier.

23. **Timed Elastic Band** (2026-11-20): with the envelope +10 % AV speed, -23 % hard brakes, -43 % jerk; unaided it crashes 0.4-2.3
    per AV-hour (AVBench ~1). Next: crash log on unaided TEB; a hard feasibility check on the first pose; then a powered safety test.

24. **Sensor noise** (2026-11-20, second run): missed detections make an unaided IDM AV creep into a stopped leader (453x the
    crashes at 15 % misses); the envelope removes it. Next: a hold-last-detection tracker; Markov (bursty) misses; learned
    policies behind the severe model on AVBench.

25. **Perception memory** (2026-11-21): bursty misses at 15 % are 8x as dangerous as independent ones; a 1 s hold removes
    the independent-miss crashes but only 44 % of the bursty ones. Next: latency in the same memory; a hold that never expires at
    standstill; learned AVBench policies behind bursty misses.

26. **Perception latency** (2026-11-22): forward prediction cut 1.0 s-delay crashes 53-fold, but a predicted 2 s delay
    still crashes 55x as often as clean sensors. Next: latency with the envelope on; predict the leader with its last
    acceleration (constant-acceleration model) and test whether the residual at 1.4-2.0 s comes from braking leaders;
    latency on every feature (signals, stop line), not only the leader.

27. **Limited sight** (2026-11-23): an IDM AV that is blind beyond 14 m already crashes ~250x as often as with clear sight;
    the phantom brings it back to the clear-day rate at a 31-51 % speed cost. Next: a phantom that knows the leader's last
    seen speed (less slowing); sight limits for human drivers (default-off `xnet/` field + regression + speed check);
    the envelope with limited sight; sight per street (fog banks) with `xnet.sim.patch_links`.

28. **Latency residual** (2026-11-24): constant-acceleration prediction did not remove the 2.0 s residual (RR 0.87,
    0.73-1.04, p 0.11) and added 24 % hard brakes. Next: crash log on the 2.0 s CV cell, split by leader change in the delay
    window (cut-ins, junctions); a filtered acceleration estimate. The memory phantom (`avlab.sightmemory`) is a null:
    the fog speed cost comes from empty road ahead, so the lever is sight distance itself (or a speed-dependent phantom).

29. **Which wrong view causes long-delay crashes** (2026-11-26): over-estimated gaps are 2.7 % of AV time and 38 % of crashes
    (18x the right-view rate); unseen new leaders 3.5x but only 26 of 272. Next: leader identity in `avlab.latencyattr`
    (swap vs braking); look-back window for `ok` crashes; a delay-aware guard on downward gap jumps.

30. **Reflex sensor** (2026-11-27): a perfect 10 m zero-delay sensor cut 2.0 s-delay crashes 272 -> 7. Next: give the reflex
    noise and misses; map the smallest range that matches clean sensors per delay; extend it to pedestrians and junctions.

31. **Imperfect reflex** (2026-11-28): bursty reflex misses cost 3.6x the crashes of a perfect reflex, independent misses
    about 1.3x; the bursty reflex still cuts the no-reflex crash rate by 91 %. Next: a hold that bridges reflex bursts; a burst-length dose
    curve; a systematic range bias; the reflex for pedestrians and junctions.

32. **Falsification** (2026-11-30): plain CEM locked onto the failure region in 7 of 30 runs and stalled elsewhere (median 2 vs
    random 4). Next: CEM with restarts or a 3-component mixture; a smooth score (time-to-collision margin relative to the
    reference) so the search sees the gradient towards avoidable crashes; then falsify learned policies and the latency stack
    with the envelope; replace the reaction-time reference by the fuzzy safety model of R157 and check the label agreement.

9. **Mini-benchmark with more drivers**: the 4-scenario subset (rush_hour, squirrel_hill, downtown, cut_in) beats random subsets only because 15 drivers are few; rerun the nested test when the board has seeds (step 2).

## Old branches

Merged on 2026-12-23 with their history. Each is a row under "Features" or "What we found" in the [README](../README.md).

| branch | what it added |
|---|---|
| `claude/awesome-goldberg-082dha` | merged most of the branches below; easy-mode calls, risk transport test, paper draft |
| `vlm-data` | neural nets, auto-tagger, sim-to-real patch, world-model upgrades, common random numbers, camera question-answer data |
| `claude/pensive-volta-jbip93`, `-jncsfm` | butterfly test, watch time, self-forcing world model; an older daily prompt |
| `claude/exciting-bohr-w9cgl7` | failure logs in 10 formats, learned sim agents, five cities |
| `-eetr4g`, `-e6iwkj`, `-cmq43w` | speed limit x AV share, crash types on slick roads, friction-aware AVs (code already here since 2026-11-15) |
| `-m3emqw` (PR #2), `-gx32td` (PR #3), `daily/2026-12-03` (PR #5) | rear-end partners, reflex track hold, failure probability; all three experiments failed their test |
| `-9tavb5`, `-9ui9ll` | falsifier restarts (a second version), barrier shield |
| `daily/2026-12-19` (PR #6), `daily/2026-12-20` | crash partners at junctions: one simulator hook, both experiments |

---

## 2027-01-02 - People cross where the shops are
What changed: people can now cross more often on some streets than on others. `Behaviour.walk_plan` picks a row of `J["link_walk"]`, a table of weights by street that multiply `mid_rate`. It is off by
default and read only when `mid_rate` is on. `avlab.walkdemand` makes the weights from 468 shops and places to eat in and around Oakland (Overture Maps) and tests what they change. Files: `xnet/sim.py`,
`avlab/walkdemand.py`, `avlab/walkdemand_plot.py`, `av_world/_data/oakland_shops.csv`, `tests/test_walkdemand.py`, one argument in `avlab/clearkerb.py`.
Why: until now people crossed at the same rate on every metre, so yesterday's rule for clearing parked cars could not use where people walk. Counts on 63 street segments in Milwaukee found more mid-block
crossings where more shops adjoin the street ([Schneider et al. 2025](https://rosap.ntl.bts.gov/view/dot/93237), read as a summary). Points of interest have been used to estimate crossing demand before
([Li et al. 2021](https://ideas.repec.org/a/gam/jsusta/v13y2021i23p13256-d691583.html), read as a search summary).
How it works. Link $i$ has length $l_i$ and traffic $q_i$ (vehicles that pass). $x_{ij}$ is the distance from shop $j$ to link $i$, and $a = 0.5$ is the share of attempts that follow the shops:

$$d_i = \sum_{j:\, x_{ij} \le 150\,\text{m}} e^{-x_{ij} / 50\,\text{m}}, \qquad w_i = (1 - a) + a \, \frac{d_i}{\bar d}, \qquad \text{attempts per hour on link } i = \text{mid\_rate} \cdot l_i w_i$$

$\bar d$ is the mean of $d$ by length, so the city has as many attempts as before. Three rules rank the streets on which people cross (links of 60 m or more):

```
traffic          q_i
people           w_i
people x traffic w_i q_i
plan = take links from the highest score down, skip a link that would break the budget (20 % of the street length)
```

Experiment (written before the run, `results/daily/2027-01-02/predictions.md`): Oakland by day, `mid_rate` 300 per km per hour on average, a view of 15 m beside parked cars. Traffic comes from seed 130.
Six fresh batches (seeds 131 to 136), 480 s after a 120 s warm-up. Copies per arm: 192 for the two arms of H1, 48 for random streets and for people, 24 without clearing. $\lambda$ is the mid-block strikes per crossing.
H1: $\mathrm{RR} = \lambda_\text{people x traffic} / \lambda_\text{traffic} < 1$, exact conditional Poisson test, two-sided $p < 0.05$. Expected RR 0.93, power about 0.8. A training run and a pilot (1406 strikes, not
pooled with the test) set the expected effect and the sample size.
Secondary, a Holm pair: S1, traffic against random streets (does yesterday's rule survive?); S2, people against random streets.

Result (`results/walkdemand/walkdemand.json`):

| streets cleared | strikes | crossings | per 1000 crossings | share of strikes on its streets, fresh copies |
|---|---|---|---|---|
| none | 593 | 56119 | 10.57 | |
| random | 1054 | 110924 | 9.50 | 18 to 23 % |
| most people | 832 | 109629 | 7.59 | 39 % |
| most traffic | 3168 | 436588 | 7.26 | 46 % |
| people x traffic | 2884 | 434976 | 6.63 | 51 % |

| test | result | met |
|---|---|---|
| H1, people x traffic vs traffic | RR 0.91 (0.87 to 0.96), p 0.00047 | yes |
| S1, traffic vs random | RR 0.76 (0.71 to 0.82), p 1.4e-13 | yes |
| S2, people vs random | RR 0.80 (0.73 to 0.88), p 1.3e-6 | yes |

The experiment succeeded, with an effect close to the expected one. Knowing where people cross removed another 9 % of the strikes per crossing. A car count alone did most of the work, although shops and traffic are
nearly unrelated in Oakland (rank correlation 0.10). People alone against traffic alone was not decided (1.05, 0.97 to 1.13, not tested in advance).
Limits: the rules see the exact weights that the simulated people follow, so 9 % is the best case for a city that has to estimate them. The share $a$ and the 50 m reach are assumptions, not fits to counts. One city, shops only.
GIF: [docs/img/walkdemand.gif](img/walkdemand.gif), crossings adding up with and without the weights. Figure: [docs/img/walkdemand.png](img/walkdemand.png).
Merge: yes. Tests: 56 passed, 1 skipped, the health check among them. With the new setting off the counters of 16 copies are equal to those of the old code, and yesterday's quick run prints the same output on both. The time
ratio is 0.98 (pooled medians, two pairs of 5 runs). The numbers match the results file, the code is complete, no conflict with `main`.
Next: weights with an error; the rules in a city they have not seen; the shop share from counted crossings.

## 2027-01-01 - Which streets to clear of parked cars first
What changed: parked cars can now be removed street by street. `Behaviour.clear_plan` picks a row of `J["link_clear"]`, a table of plans by street. On a cleared street nothing is hidden from a
pedestrian who crosses between the junctions. It is off by default and read only when `mid_hide` is on. `avlab.clearkerb` makes and tests the plans. Files: `xnet/sim.py`, `avlab/clearkerb.py`,
`avlab/clearkerb_plot.py`, `tests/test_clearkerb.py`.
Why: until now every street had parked cars, or none had. A city can clear only some of them. New York's 2025 study found a benefit for cleared corners with a physical barrier, and none for signs alone
([Streetsblog](https://usa.streetsblog.org/2025/01/24/so-does-daylighting-work-nyc-dot-questions-the-accepted-wisdom), read as a search summary). NCHRP Report 893 screens a whole network
by risk factors instead of waiting for crashes at each site ([NASEM](https://www.nap.edu/read/25255/chapter/17), read as a search summary).
How it works. Link $i$ has length $l_i$. Training (16 copies, seed 120, parked cars everywhere) gives the vehicle-metres $m_i$, the strikes $k_i$, and the strikes $k_{1,i}$ of the first copy alone:

```
score per metre:  traffic       m_i / l_i      (the number of vehicles that pass)
                  full record   k_i / l_i      (455 strikes; ties: more traffic first)
                  short record  k_1i / l_i     (8 minutes of one city; ties: random order)
                  random        random order   (4 draws)
plan = take links from the highest score down, skip a link that would break the budget
budget = 20 % of the 67.8 km of street on which people cross (links of 60 m or more)
```

Experiment (written before the run, `results/daily/2027-01-01/predictions.md`): Oakland by day, `mid_rate` 300 per km per hour, a view of 15 m beside parked cars. Two fresh batches (seeds 121 and 122) of 12 copies
per arm, 480 s after a 120 s warm-up. $\lambda$ is the mid-block strikes per crossing.
H1: $\mathrm{RR} = \lambda_\text{traffic} / \lambda_\text{random} < 1$, exact conditional Poisson test, two-sided $p < 0.05$. Expected RR 0.78, power 0.98.
Secondary, a Holm pair: S1, traffic against no clearing; S2, traffic against the short record (power about 0.5).
Two choices came from the training run and a pilot, before the test: traffic times speed squared held no more strikes than traffic alone (46 % and 45 %), so the simpler rule was registered, and the
budget rose from 10 % to 20 % to give the test enough power.

Result (`results/clearkerb/clearkerb.json`):

| streets cleared | strikes | crossings | per 1000 crossings | share of strikes on its streets: training | fresh copies |
|---|---|---|---|---|---|
| none | 697 | 58409 | 11.93 | | |
| random | 550 | 57913 | 9.50 | 17 to 24 % | 18 to 24 % |
| short record | 549 | 57664 | 9.52 | 34 % | 26 % |
| most traffic | 453 | 56896 | 7.96 | 45 % | 46 % |
| full record | 496 | 57579 | 8.61 | 60 % | 40 % |
| all | 171 | 56206 | 3.04 | | |

| test | result | met |
|---|---|---|
| H1, traffic vs random | RR 0.84 (0.74 to 0.95), p 0.0054 | yes |
| S1, traffic vs none | RR 0.67 (0.59 to 0.75), p 1.3e-11 | yes |
| S2, traffic vs short record | RR 0.84 (0.74 to 0.95), p 0.0049 | yes |

The experiment succeeded, with a smaller effect than expected (0.84, not 0.78). A count of cars was a better guide than a short crash record. The short record's plan had the same strike rate as random
streets (not tested in advance). Crash records look better in training than they are: the full record's streets held 60 % of the strikes they were picked from and 40 % of fresh ones. Traffic against the
full record was not decided (0.92, 0.81 to 1.05, not tested in advance).
Limits: people try to cross at the same rate on every metre of street, so the rule cannot use where people walk. Clearing a street does not make drivers faster here, though it may in a real city. One city, and
pedestrians never stop at the edge to look.
GIF: [docs/img/clearkerb.gif](img/clearkerb.gif), strikes adding up under a random plan and the traffic plan. Figure: [docs/img/clearkerb.png](img/clearkerb.png).
Merge: yes. Tests: 23 passed, and the health check passes again after the change (29 passed, 1 skipped). With the new setting off the counters of 16 copies are equal to those of the old code, with and without
parked cars. The time ratio is 0.94 (pooled medians, two pairs of 5 runs). The numbers match the results file, the code is complete, no conflict with `main`.
Next: the traffic rule in a city it has not seen; the 30 km/h limit against cleared streets; crossings where people walk instead of everywhere.

## 2026-12-31 - Parked cars that hide pedestrians between junctions
What changed: `Behaviour.mid_hide` puts parked cars along the kerb. A pedestrian who crosses between the junctions then sees an approaching car only within $D$ metres. It is off by default and
read only when `mid_rate` is on. `avlab.midhide.sight_line` turns a length of kerb without parked cars into $D$. Files: `xnet/sim.py`, `avlab/midhide.py`, `avlab/midhide_plot.py`, `tests/test_midhide.py`.
Why: until now every pedestrian saw the whole street. In one accident study 26 % of the crashes with crossing pedestrians involved a blocked view ([Palffy et al. 2023](https://repository.tudelft.nl/record/uuid:29808a6b-f2a6-4462-9de0-78b59c6065cc),
read as a search summary). Cities clear the kerb near crossings for this reason; New York's 2025 study found that signs alone did less than other measures
([Streetsblog](https://nyc.streetsblog.org/2025/01/18/new-dot-report-questions-daylighting-as-council-bill-gains-steam), read as a search summary).
How it works. The pedestrian wants a gap of $g$ seconds. A car at distance $d$ drives at speed $v$:

```
step out only if no approaching car has  d < 1 m + v g  and  d <= D     # D = mid_hide; a car beyond D is not waited for
the driver sees them once they have stepped out, and brakes one reaction time (0.7 to 1.5 s) later
AEB sees them once they have stepped out and are within aeb_ped, without that delay
```

$D = c \, (1 + a / e)$ for a clear kerb of $c$ metres, with the driver $a$ = 1.8 m outside the row of parked cars and the pedestrian's eyes $e$ = 0.5 m behind its edge. Both values are assumptions.

Experiment (written before the run, `results/daily/2026-12-31/predictions.md`): Oakland by day, `mid_rate` 300 per km per hour, two batches (seeds 111 and 112) of 8 copies per arm, 480 s after a
120 s warm-up. $\lambda$ is the mid-block strikes per crossing.
H1: $\mathrm{RR} = \lambda_{D = 15\,\text{m, AEB in every car}} / \lambda_\text{open kerb, no AEB} < 1$, exact conditional Poisson test, two-sided $p < 0.05$. Expected RR 0.4, power 1.00 (0.90 at RR 0.6).
Secondary, a Holm pair: S1, $D$ = 20 m against an open kerb; S2, $D$ = 30 m against 20 m.

Result (`results/midhide/midhide.json`):

| arm | clear kerb | strikes | crossings | per 1000 crossings | impact speed |
|---|---|---|---|---|---|
| open kerb | all | 103 | 37542 | 2.74 | 30.3 km/h |
| $D$ = 10 m | 2.2 m | 725 | 39370 | 18.42 | 34.4 km/h |
| $D$ = 15 m | 3.3 m | 455 | 39147 | 11.62 | 31.7 km/h |
| $D$ = 20 m | 4.3 m | 226 | 38369 | 5.89 | 30.2 km/h |
| $D$ = 30 m | 6.5 m | 138 | 38139 | 3.62 | 30.4 km/h |
| $D$ = 45 m | 9.8 m | 109 | 37465 | 2.91 | 28.8 km/h |
| open kerb, AEB | all | 6 | 36870 | 0.16 | 20.1 km/h |
| $D$ = 15 m, AEB | 3.3 m | 10 | 38796 | 0.26 | 17.8 km/h |

| test | result | met |
|---|---|---|
| H1, parked cars with AEB vs open kerb without | RR 0.094 (0.044 to 0.18), p 1.7e-21 | yes |
| S1, $D$ = 20 m vs open kerb | RR 2.15 (1.69 to 2.74), p 3.3e-11 | yes |
| S2, $D$ = 30 m vs 20 m | RR 0.61 (0.49 to 0.76), p 6.0e-6 | yes |

The experiment succeeded, with a larger effect than expected (0.094, not 0.4). Parked cars raise strikes steeply once the view is 20 m or shorter. At 45 m no excess was shown (1.06, 0.80 to 1.40, not
tested in advance). Emergency braking in every car more than made up for them, because it needs no reaction time.
Limits: the directions of S1 and S2 are built in, since a pedestrian who waits for fewer cars is struck at least as often. H1 rests on a perfect sensor in every car. The pedestrian never stops at
the edge to look, so the size of the excess is an upper end, and every street has parked cars. The metres of clear kerb depend on the two assumed offsets.
GIF: [docs/img/midhide.gif](img/midhide.gif), one strike replayed from the same saved state with emergency braking. Figure: [docs/img/midhide.png](img/midhide.png).
Merge: yes. Tests: 48 passed, and the health check passes again after the change (29 passed, 1 skipped). With the new setting off the counters of 16 copies are equal to those of the old code; the
time ratio is 0.97 (one pair of 5 runs). The numbers match the results file, the code is complete, no conflict with `main`.
Next: the same with a sensor that misses frames and must confirm; parked cars per street and which kerbs to clear first; pedestrians who stop to look.

## 2026-12-30 - Emergency braking that waits for a second detection
What changed: `Behaviour.aeb_confirm` and `aeb_window` make emergency braking (AEB) act only on something detected in at least $m$ of the last $n$ steps.
`Behaviour.aeb_false_s` sets how long one false detection lasts. Both are off by default. Files: `xnet/sim.py`, `avlab/aebconfirm.py`, `avlab/aebconfirm_plot.py`,
`tests/test_aebconfirm.py`.
Why: a 1 s memory repaired missed pedestrians (2026-12-28) and made false alarms dangerous (2026-12-29). Trackers confirm an object after $M$ hits in $N$ looks, and a stricter rule
gives fewer false tracks but needs a stronger signal ([MathWorks](https://www.mathworks.com/help/radar/ug/assessing-performance-with-the-tracker-operating-characteristic.html)).
[Betschinske and Peters 2025](https://arxiv.org/abs/2507.07872) (abstract page) treat telling true from false activations as an open problem of testing AEB.
How it works. A step is 0.2 s, and $j$ counts steps back from now:

```
det(j) = the sensor detected the target j steps ago              # the same hash draws as before, recomputed, no memory in the state
         and the pedestrian was there and within aeb_ped then    # j DT <= min(time since stepping out, (aeb_ped - d) / v)
confirmed(j) = at least aeb_confirm of det(j) ... det(j + aeb_window - 1)
AEB acts on the target if confirmed(0), or confirmed(j) for some j DT <= aeb_hold_s
a false detection lasts aeb_false_s (at least one step) and passes through the same rule, without the second line
```

The second line is new. The old memory could count a detection from before the pedestrian stepped out, which would have hidden the cost of waiting.
`aeb_confirm` 1 with `aeb_window` 1 acts on every detection under the new line, and is the fair reference.

Experiment (written before the run, `results/daily/2026-12-30/predictions.md`): Oakland at night, half of the human-driven cars and vans have AEB that misses half of its frames,
180 false detections per hour of driving, followers with a reaction time, two batches (seeds 101 and 102) of 16 copies per arm, 600 s after a 120 s warm-up. $\lambda$ is the pedestrian strikes
by cars with AEB plus the crashes in which they are struck from behind, per km they drive.
H1: $\mathrm{RR} = \lambda_\text{2 of 3, then memory} / \lambda_\text{no memory} < 1$, exact conditional Poisson test, two-sided $p < 0.05$. Expected RR 0.15, power 0.99 (0.87 at RR 0.3).
Secondary, a Holm pair on the crashes from behind: S1, 2 of 3 then memory against memory alone; S2, the 2 of 3 rule with false detections of 1 s against those of one step.

Result (`results/aebconfirm/aebconfirm.json`), cars with AEB only:

| arm | strikes | struck from behind | both, per 1000 km |
|---|---|---|---|
| every detection, no memory | 21 | 10 | 1.67 |
| every detection, 1 s memory | 0 | 30 | 1.68 |
| 2 of 3, then 1 s memory | 5 | 8 | 0.70 |
| 1 s memory, false detections last 1 s | 0 | 68 | 3.92 |
| 2 of 3, then 1 s memory, false detections last 1 s | 7 | 44 | 2.94 |

| test | result | met |
|---|---|---|
| H1, both crash types | RR 0.42 (0.20 to 0.82), p 0.0064 | yes |
| S1, struck from behind | RR 0.25 (0.10 to 0.57), p 0.00024 | yes |
| S2, struck from behind, long false detections | RR 5.9 (2.8 to 14.6), p 7.2e-8 | yes |

The experiment succeeded, with a smaller effect than expected (0.42, not 0.15). The rule has a price: 5 strikes against 0 with the memory alone (p 0.063, not tested in advance).
Most of the 8 crashes from behind are probably ordinary ones, since cars without AEB in the same city were struck 11 times over about the same distance. False detections that last
1 s pass the rule. There it was not shown to beat the memory alone (0.75, 0.51 to 1.09, p 0.14, not tested in advance).
Limits: the direction of S1 is built in, since two false detections in three steps are about 50 times rarer than one. The rate of false detections is far above any real system, and a strike
and a crash from behind count as equal. Real false detections may persist, which is the case where the rule did little. The time in range is estimated from the present speed.
GIF: [docs/img/aebconfirm.gif](img/aebconfirm.gif), one strike replayed from the same saved state with the 2 of 3 rule. Figure: [docs/img/aebconfirm.png](img/aebconfirm.png).
Merge: yes. Tests: 43 passed, and the health check passes again after the change (29 passed, 1 skipped). With the new settings off the counters of 16 copies are equal to those of
the old code; the time ratio, pooled over 3 pairs of 5 runs, is 0.97 (pairs 1.15, 0.95, 0.98; single pairs are noisy). The numbers match the results file, the code is complete, no conflict with `main`.
Next: a curve over `aeb_confirm` and `aeb_false_s` that shows where the rule stops helping; rear-end calibration with `react_lead` on; false detections tied to a place, as from a manhole cover or a sign.

## 2026-12-29 - A reaction time to a braking leader, and false alarms
What changed: `Behaviour.react_lead` gives human drivers a reaction time when the vehicle ahead brakes hard. `Behaviour.aeb_false` gives emergency braking (AEB) false
alarms, a set number per hour of driving, and the memory `aeb_hold_s` prolongs them. Both are off by default. Files: `xnet/sim.py`, `avlab/aebfalse.py`,
`avlab/aebfalse_plot.py`, `tests/test_aebfalse.py`; `avlab/aeb.py` counts false alarms, and `fork` in `avlab/aeb_plot.py` can replay any kind of event.
Why: yesterday's memory repairs missed pedestrians, and it must also keep a false detection alive. [Kaul et al. 2026](https://arxiv.org/abs/2603.28029) (abstract page) score
missed objects by the braking they demand and phantom ones by the speed they take away. The first pilots gave one rear-end crash in about 26,000 false alarms held for 1 s, because every simulated
follower saw the leader's new speed one step (0.2 s) later. People need about 1.25 s for unexpected brake lights ([Green 2000](https://www.informahealthcare.com/doi/abs/10.1207/STHF0203_1),
read as a search summary). Reaction times in this car-following model are not new ([Treiber et al. 2006](https://arxiv.org/abs/cond-mat/0404736), read as a search summary).
How it works. $r$ is the driver's own reaction time (0.7 to 1.5 s, drawn per driver, already in the simulator):

```
the clock t_b of a vehicle starts when it brakes harder than 3 m/s^2 at more than 1 m/s; v_b = its speed then
d_b = sum of (v_b - v) DT since then                                   # the ground it lost by braking
a human follower with t_b < react_lead * r uses (gap + d_b, v_b)       # the leader as if it had not braked
                 afterwards uses (gap, v)                              # AVs and AEB always do
false alarm: each step starts one with probability aeb_false * DT / 3600; it brakes as hard as the road allows,
             for one step (0.2 s), or for aeb_hold_s longer with a memory
```

The clock runs from the start of the braking even if the braking is short, so a tap is noticed as late as a long brake.

Experiment (written before the run, `results/daily/2026-12-29/predictions.md`): Oakland at night, half of the human-driven cars and vans have AEB that misses half of its frames, 180 false alarms
per hour of driving, two batches (seeds 91 and 92) of 32 copies per arm, 600 s after a 120 s warm-up. $\lambda$ is the rear-end crashes in which a car with AEB is struck, per km those cars drive.
H1: $\mathrm{RR} = \lambda_\text{1 s memory} / \lambda_\text{no memory} > 1$, exact conditional Poisson test, two-sided $p < 0.05$. Expected RR 2.5, power about 0.9.
Secondary, a Holm pair: S1, the memory arm with against without a reaction time; S2, pedestrian strikes by cars with AEB, memory against none.

Result (`results/aebfalse/aebfalse.json`), cars with AEB only:

| arm | false alarms | struck from behind | per 10,000 alarms | pedestrian strikes |
|---|---|---|---|---|
| no memory, reaction time | 265,807 | 8 | 0.3 | 46 |
| 1 s memory, reaction time | 283,816 | 72 | 2.5 | 1 |
| 1 s memory, followers react at once | 284,688 | 6 | 0.2 | 2 |

| test | result | met |
|---|---|---|
| H1, memory, crashes per km | RR 9.4 (4.5 to 22.6), p 7.5e-15 | yes |
| S1, reaction time, crashes per km | RR 12.1 (5.3 to 34.0), p 8.6e-16 | yes |
| S2, memory, strikes per km | RR 0.023 (0.0006 to 0.13), p 1.0e-12 | yes |

The experiment succeeded. A false alarm that lasts 0.2 s almost never ends in a crash, one that lasts 1.2 s does so about once in 4,000 times. The effect was larger than the pilots suggested (2.5).
With the simulator's old followers it would have been missed. The memory still prevents strikes. If crashes grow in proportion to alarms, it adds as many rear-end crashes as it prevents strikes at 5,405 false
alarms per 1000 km (3,548 to 8,218), about one every 185 m. The test ran above that rate, at 7,979 per 1000 km, and there the memory added more crashes than it prevented.
Limits: the direction of H1 is partly built in and that of S1 fully, the sizes are not. The alarm rate is far above any real system, and the break-even counts a rear-end crash (mean closing speed 11.7 km/h) and a pedestrian strike as equal.
Only braking harder than 3 m/s^2 has to be noticed, and the size depends on the headways of the model. Default results still use followers without a reaction time.
GIF: [docs/img/aebfalse.gif](img/aebfalse.gif), one crash replayed from the same saved state without the memory. Figure: [docs/img/aebfalse.png](img/aebfalse.png).
Merge: yes. Tests: 80 passed, 1 skipped, and the health check passes again after the change. With the new settings off the counters of 16 copies are
equal to those of the old code; the time ratio, pooled over 3 pairs of 5 runs, is 1.025. The numbers match the results file, the code is complete, no conflict with `main`.
Next: detections that must be confirmed in $m$ of $n$ frames, against the memory; rear-end calibration with `react_lead` on; the same reaction time behind an AV that brakes for a phantom (`p_ghost`).

## 2026-12-28 - Emergency braking that misses pedestrians, with a memory
What changed: `Behaviour.aeb_miss` makes emergency braking (AEB) fail to detect a pedestrian in a share of its frames. `Behaviour.aeb_miss_s` sets how long one
miss lasts, at the same share. `Behaviour.aeb_hold_s` gives the system a memory: a pedestrian detected within that many seconds still counts as seen. All are off by default.
Files: `xnet/sim.py`, `avlab/aebmiss.py`, `avlab/aebmiss_plot.py`, `tests/test_aebmiss.py`; `avlab/aeb_plot.py` can now replay any two systems.
Why: the AEB of 2026-12-25 had a perfect sensor. Detection scores count wrong frames and treat all errors alike, whatever they do to the drive
([Philion et al. 2020](https://arxiv.org/abs/2004.08745), abstract page; [Kaul et al. 2026](https://arxiv.org/abs/2603.28029), abstract page, score a miss by the braking it demands).
How it works. A frame is one step of 0.2 s:

```
spell k = floor(t / aeb_miss_s + phase of this car)               # aeb_miss_s = 0: one spell for good
detected(k) = hash(car, crosswalk or street, k) >= aeb_miss       # one draw per spell, no state, no random stream touched
seen now = detected in this frame, or in a frame at most aeb_hold_s ago (up to 5 frames)
a pedestrian who is not seen adds nothing to the braking need, so the car lets go of the brake
```

Experiment (written before the run, `results/daily/2026-12-28/predictions.md`): Oakland at night, every human-driven car and van has AEB, `aeb_miss` 0.5, two batches
(seeds 81 and 82) of 24 copies per arm, 600 s after a 120 s warm-up. $\lambda$ is the strikes by cars and vans per km they drive.
H1: $\mathrm{RR} = \lambda_\text{flicker, 1 s memory} / \lambda_\text{flicker} < 1$, exact conditional Poisson test, two-sided $p < 0.05$. Power above 0.99 at RR 0.25.
Secondary, a Holm pair: S1, never-seen against flicker, both without memory (power about 0.75 at RR 1.4); S2, a 1 s memory for misses that last 1 s.

Result (`results/aebmiss/aebmiss.json`):

| arm | strikes | per 1000 km |
|---|---|---|
| no AEB | 248 | 4.57 |
| half of the pedestrians are never seen | 95 | 1.71 |
| misses last 1 s | 101 | 1.82 |
| misses last one frame (flicker) | 77 | 1.39 |
| misses last 1 s, 1 s memory | 49 | 0.88 |
| flicker, 1 s memory | 1 | 0.02 |
| never misses | 1 | 0.02 |

| test | result | met |
|---|---|---|
| H1, memory, flicker | RR 0.013 (0.0003 to 0.074), p 1.8e-22 | yes |
| S1, never-seen vs flicker, no memory | RR 1.23 (0.90 to 1.69), p 0.17 | no difference shown |
| S2, memory, 1 s misses | RR 0.48 (0.34 to 0.69), p 1.9e-5 | yes |

The experiment succeeded. Five of the arms miss the same half of the frames, yet strikes run from 1 to 101. Without a memory, flicker was not shown to be safer than never seeing
half of the pedestrians, because the car lets go of the brake in every missed frame. With a 1 s memory it did as well as a sensor that never misses. The same memory only
halved the strikes when misses last 1 s, and it cannot help a pedestrian who is never detected. So the length of a miss has to be reported next to the share of missed frames.
Limits: the direction of H1 is partly built in, since six independent frames all miss with probability $0.5^6 = 0.016$. The memory may also count a detection from just before the
pedestrian stepped out. A miss share of 0.5 is a guess, real AEB systems already track objects, and false alarms, which a memory would prolong, are not modelled.
GIF: [docs/img/aebmiss.gif](img/aebmiss.gif), one strike of a flickering system, replayed from the same saved state with a memory. Figure: [docs/img/aebmiss.png](img/aebmiss.png).
Merge: yes. Tests: 62 passed, 1 skipped, and the health check passes again after the change. With the new settings off the lowered program of one step is identical to the old one, with AEB
off and on, and the counters of 16 copies are equal; the time ratio, pooled over 2 pairs of 5 runs, is 0.98. The numbers match the results file, the code is complete, no conflict with `main`.
Next: false alarms and how much a memory prolongs them; a dose curve over `aeb_hold_s`; the same misses on the AV's view of pedestrians.

## 2026-12-27 - Pedestrians who judge a gap by distance
What changed: `Behaviour.mid_judge` sets how a pedestrian who crosses between the junctions judges an approaching car: by its arrival time (0, the default) or
by its distance (1). `Behaviour.mid_vref` is the speed a distance judge takes for granted. Both are read only when `mid_rate` is on.
Files: `xnet/sim.py`, `avlab/midjudge.py`, `avlab/midjudge_plot.py`, `tests/test_midjudge.py`.
Why: people accept shorter time gaps when cars drive faster, and cross less safely
([Tian et al. 2022](https://eprints.whiterose.ac.uk/187357), abstract). Judging by distance is one explanation. It is contested: distorted estimates of arrival time
([Petzoldt 2014](https://redundancy.webcms.tu-dresden.de/bu/verkehr/ivs/vpsy/ressourcen/dateien/publikationen/Petzoldt-2014-authors.pdf), read as a search summary)
and adaptation to noisy vision ([Wang et al. 2024](https://arxiv.org/abs/2402.04370), abstract) are others.
How it works. The pedestrian wants a gap of $g$ seconds. A car at distance $d$ drives at speed $v$:

```
v_j = v + mid_judge (mid_vref - v)          # the speed they reckon with; mid_vref = 10 m/s = 36 km/h
step out only if every approaching car has  d > 1 m + v_j g
```

A distance judge therefore leaves a time gap of about $g \, v_\text{ref} / v$. At 45 km/h that is 0.8 $g$, at 30 km/h it is 1.2 $g$.

Experiment (written before the run, `results/daily/2026-12-27/predictions.md`): Oakland by day, `mid_rate` 300 per km per hour, two batches (seeds 73 and 74) of 20
copies per arm, 480 s after a 120 s warm-up. $\mathrm{RR}$ is the strikes per crossing at 30 km/h on every street over the posted limits.
H1: $\mathrm{RRR} = \mathrm{RR}_\text{distance} / \mathrm{RR}_\text{time} < 1$. Test: $z = \log \mathrm{RRR} / \sqrt{\sum_i 1/k_i}$ over the four strike counts
$k_i$, two-sided $p < 0.05$. Expected RRR 0.65, power 0.93 (0.80 at RRR 0.70). Secondary, a Holm pair of exact conditional Poisson tests: S1, the limit protects distance
judges; S2, at posted limits distance judges are struck more often than time judges.

Result (`results/midjudge/midjudge.json`):

| arm | strikes | crossings | per 1000 crossings | impact speed | mean traffic speed |
|---|---|---|---|---|---|
| judge time, posted limits | 287 | 93496 | 3.07 | 30.2 km/h | 16.5 km/h |
| judge time, 30 km/h | 207 | 93328 | 2.22 | 23.2 km/h | 15.0 km/h |
| judge distance, posted limits | 335 | 92218 | 3.63 | 31.5 km/h | 16.3 km/h |
| judge distance, 30 km/h | 139 | 90964 | 1.53 | 23.5 km/h | 15.0 km/h |

| test | result | met |
|---|---|---|
| H1, limit x way of judging | RRR 0.58 (0.45 to 0.76), p 6.9e-5 | yes |
| S1, limit, distance judges | RR 0.42 (0.34 to 0.51), p 3.7e-19 | yes |
| S2, distance vs time, posted limits | RR 1.18 (1.01 to 1.39), p 0.037 | yes, barely |
| limit, time judges, descriptive | RR 0.72 (0.60 to 0.87), p 0.00037 | no claim |

The experiment succeeded. The limit cut strikes by 58 % for people who judge distance and by 28 % for people who judge time. For the first group slower cars also mean
more time to cross. The time judges repeat the result of 2026-12-26 (0.73) on new seeds. So a model whose pedestrians judge time may understate what a lower limit does.
Limits: the direction is partly built in, because a distance judge accepts a shorter gap from a faster car by design; the size was not. It depends on
`mid_vref`, which is a guess of 36 km/h. With a lower value the limit would help distance judges less, and they would be struck more often at every speed.
Everyone obeyed the limit, one city, and the strike rate is far above a real one, so read the ratios only.

GIF: [docs/img/midjudge.gif](img/midjudge.gif), one strike of a distance judge, replayed from the same saved state with a time judge who waits.
Figure: [docs/img/midjudge.png](img/midjudge.png).

Merge: yes. Tests: 68 passed, 2 skipped, and the health check passes again after the change. `tests/test_crn.py` compares with stored counts and fails under
`JAX_DEFAULT_PRNG_IMPL=unsafe_rbg`, on the old `main` too; it passes with the default generator. With `mid_rate` off the lowered program of 200 steps x 16 copies
and its counters are identical to the old ones; the time ratio, pooled over 5 pairs of 5 runs, is 0.998 (single pairs 0.97 to 1.12, noise). The numbers match the
results file, the code is complete, no conflict with `main`.
Next: a dose curve over `mid_vref`; the limit with partial compliance; a source for misjudged speed in the dark.

## 2026-12-26 - Pedestrians who cross between the junctions
What changed: `Behaviour.mid_rate` adds pedestrians who cross a street away from its junctions, and `Behaviour.mid_margin` sets how tight a gap they
take. Both are off by default. Until now a pedestrian existed only on a crosswalk. Human drivers, AVs and emergency braking (AEB) all respond to them.
Files: `xnet/sim.py`, `xnet/render.py`, `xnet/avdata.py`, `avlab/midblock.py`, `avlab/midblock_plot.py`, `avlab/aeb_plot.py` (its replay now takes any city), `tests/test_midblock.py`.
Why: 74 % of US pedestrian deaths in 2023 happened away from intersections ([NHTSA](https://www.nhtsa.gov/book/countermeasures-that-work/pedestrian-safety), read as a search summary).
How it works, for each street (one direction) of at least 60 m, with width $w$ = 3.6 m per lane, walking speed 1.3 m/s, crossing time $T = w / 1.3$:

```
with probability mid_rate x length x dt:  pick a place x in the middle 60 % and a time gap g = max(T + mid_margin + U(-2, 2), 1 s)
step out only if nobody is crossing here, no car stands at x, and every approaching car has  distance > 1 m + v g
walk from the kerb to the centre line in T seconds
driver: once the pedestrian has been out for the reaction time t_r (0.7 to 1.5 s, AV 0.3 s), and is within view - v t_r,
        treat x as a stop line until they have left the lane      # view: 80 m by day, sight_ped at night
AEB:    needs v^2 / (2 (d - 0.5 m)) > 5 m/s^2 within aeb_ped, no reaction time
strike: the front of a car passes x while the pedestrian is inside its lane
```

With margin 0 the median gap on a one-lane street is 2.8 s. A study of mid-block crosswalks puts the median critical gap near 2.75 s
([Mansour Khaki and Mohammadnazar 2021](https://arxiv.org/abs/2101.10903); the value is from a search summary, the abstract does not give it).

Experiment (written before the run, `results/daily/2026-12-26/predictions.md`): Oakland, `mid_rate` 300 per km per hour, seed 61, 24 copies per arm,
480 s after a 120 s warm-up. H1: strikes per crossing, $\mathrm{RR} = \lambda_\text{30 km/h} / \lambda_\text{posted} < 1$, exact conditional Poisson test,
two-sided $p < 0.05$. Expected RR 0.6 with 144 strikes in the base arm, power 0.95 (0.74 at RR 0.7). S1: AEB in half the cars against none, $< 1$.
The first plan was to test night against day. Two pilots showed no difference (27 against 31 strikes, 62 against 76), so night became descriptive before the plan was written.

Result (`results/midblock/midblock.json`):

| arm | strikes | crossings | per 1000 crossings | impact speed | mean traffic speed |
|---|---|---|---|---|---|
| day, posted limits | 170 | 56198 | 3.03 | 29.9 km/h | 16.4 km/h |
| day, 30 km/h everywhere | 124 | 56093 | 2.21 | 23.2 km/h | 14.9 km/h |
| day, half the cars have AEB | 73 | 55919 | 1.31 | 28.5 km/h | 16.8 km/h |
| night, drivers see 30 m | 165 | 56041 | 2.94 | 29.6 km/h | 16.1 km/h |

| test | result | met |
|---|---|---|
| H1, 30 km/h vs posted | RR 0.73 (0.58 to 0.93), p 0.0086 | yes |
| S1, AEB vs none | RR 0.43 (0.32 to 0.57), p 4.5e-10 | yes |
| night vs day, descriptive | RR 0.97 (0.78 to 1.21), p 0.83 | no claim |

The experiment succeeded, with a smaller effect than the 0.6 expected. The lower limit cut strikes by 27 % and the speed of the strikes that remained by 23 %.
It cost 9 % of the mean traffic speed. AEB did more because it skips the reaction time, which uses most of a short gap.
Night did nothing here, while strikes at crosswalks rose from 3 to 91 in the same run. On a 40 km/h street 30 m of sight is enough to stop, and 606 of 622 links have that limit.
Limits: on real roads most of these deaths happen in the dark, so the model lacks part of the cause: faster arterials, and pedestrians who misjudge or
are not seen at all. About 3 strikes per 1000 crossings is far above any real street; the rate was raised to get counts, so read the ratios only.
Everyone obeyed the limit, the AEB sensor never misses, and a pedestrian crosses one direction of a two-way street at a time.
GIF: [docs/img/midblock.gif](img/midblock.gif), one strike replayed from the same saved state with AEB. Figure: [docs/img/midblock.png](img/midblock.png).
Merge: yes. Tests pass (`tests/test_scene3d.py` crashes in VTK without a display, on the old `main` too; run it with `xvfb-run -a`). With the field off
the counters of 16 copies are identical and the time ratio is 1.000. The numbers match the results file, the code
is complete, no conflict with `main`.
Next: pedestrians who judge distance instead of time and misjudge it at night; a city with faster arterials; AVBench policies with `mid_rate` on.

## 2026-12-25 - Emergency braking in human-driven cars
What changed: `Behaviour.p_aeb` gives a share of human-driven cars and vans automatic emergency braking (AEB), and `Behaviour.aeb_ped` sets how
far it sees pedestrians (0 = never). Off by default. `avlab.aeb` compares fleets and splits every count by whether the car carries AEB.
Files: `xnet/sim.py`, `avlab/aeb.py`, `avlab/aeb_plot.py`, `tests/test_aeb.py`.
Why: at night on roads without streetlights, cars with pedestrian AEB had the same crash risk as cars without it, against 27 % fewer
pedestrian crashes overall ([IIHS on Cicchino 2022](https://www.iihs.org/news/detail/pedestrian-crash-avoidance-systems-cut-crashes--but-not-in-the-dark)).
The US rule that requires AEB in new cars may be delayed by two years ([NHTSA proposal, 27 November 2026](https://www.federalregister.gov/documents/2026/11/27/2026-24140/federal-motor-vehicle-safety-standards-automatic-emergency-braking-systems-for-light-vehicles)).
How it works:

```
equipped = human car or van, and hash(vehicle id) < p_aeb        # fixed for the trip, does not look at the driver
need = max of  max(v - v_leader, 0)^2 / (2 (gap - 0.5 m))        # leader within 60 m
               v^2 / (2 (d - 0.5 m))                             # each occupied crosswalk ahead at distance d <= aeb_ped
if equipped and need > 5 m/s^2:  brake at 9 m/s^2 x friction     # also when the driver is distracted
keep braking until need < 1 m/s^2
```

Experiment (written before the run, `results/daily/2026-12-25/predictions.md`): Oakland at night (`sight_ped` 30 m), seed 51, 48 copies per arm,
600 s after a 120 s warm-up. Arms: no AEB; half the cars with AEB that is blind to pedestrians; the same half with AEB that sees them up to 40 m.
H1: pedestrian strikes per vehicle-km, $\mathrm{RR} = \lambda_\text{seeing} / \lambda_\text{blind} < 1$, exact conditional Poisson test, two-sided
$p < 0.05$. Expected RR 0.55, which needs 44 strikes per arm for a power of 0.8.
S1: blind against none, no difference expected. S2: inside the seeing arm, cars with AEB against cars without. Holm over S1 and S2.

Result (`results/aeb/aeb.json`):

| arm | strikes | vehicle-km | per 1000 km | rear-end strikers | mean speed |
|---|---|---|---|---|---|
| no AEB | 248 | 57639 | 4.30 | 18 | 15.5 km/h |
| half, blind to pedestrians | 223 | 57454 | 3.88 | 11 | 15.3 km/h |
| half, sees pedestrians in the dark | 105 | 58711 | 1.79 | 9 | 15.6 km/h |

| test | result | met |
|---|---|---|
| H1, seeing vs blind | RR 0.46 (0.36 to 0.58), p 1.4e-11 | yes |
| S1, blind vs none | RR 0.90 (0.75 to 1.09), p 0.27 | as predicted, no difference shown |
| S2, with vs without AEB, same streets | 0 against 105 strikes, RR 0 (0 to 0.035), p 4e-33 | yes |

The experiment succeeded. Half a fleet with AEB that sees in the dark cut night strikes by 54 % against the same fleet with blind AEB.
In the city without AEB, the cars that would have carried it struck pedestrians at 0.87x (0.67 to 1.13) the rate of the others, so the draw is fair.
The seeing system braked 90 times per 1000 km driven by equipped cars, about 21 times per strike avoided. The blind one braked 16 times.
Limits: the zero is partly built in. The sensor never misses, and a pedestrian here never steps out closer than $4 + 1.5v$ metres, while a full stop
takes about $v^2/18$, which is shorter at every city speed. Real systems do worse, so read 0.46 as an upper bound on the benefit under these assumptions.
Rear-end counts (18, 11, 9) are too few to say whether hard braking causes or prevents them.
GIF: [docs/img/aeb.gif](img/aeb.gif), one strike replayed from the same saved state with AEB. Figure: [docs/img/aeb.png](img/aeb.png).
Merge: yes. Tests pass. With AEB off the counters of 16 copies are identical and the time ratio is 1.003. The numbers match the results file, the code
is complete, no conflict with `main`.
Next: AEB with missed detections, a reaction delay and pedestrians who step out close (`p_dart`); AEB share against AV share at equal cost;
rear-end crashes with distracted drivers, where AEB and hard braking pull in opposite directions.

## 2026-12-24 - A test that stops a simulation when it has decided
What changed: `avlab.seqtest` compares two crash rates and may be checked after every simulated minute. `RateTest` takes any two counts.
`compare` runs two versions of a city side by side and stops at the first verdict. Figures in `avlab.seqtest_plot`, tests in
`tests/test_seqtest.py`, a section in `docs/EASY.md`. `xnet/` is unchanged. Three early days that existed only on the web page now have short
entries at the end of this file.
Why: until now each test had a fixed length, and one contrast was tested on three streams in turn (2026-11-15 to 17). Stopping at the first
p < 0.05 inflates false alarms. Sequential tests for counts avoid that ([Lindon and Malek, NeurIPS 2022](https://arxiv.org/abs/2011.03567);
[Lindon and Kallus, AISTATS 2025](https://proceedings.mlr.press/v258/lindon25a.html); [Turner et al.](https://arxiv.org/abs/2106.02693); read as search summaries).
How it works:

```
between two looks arm A has da crashes in ta vehicle-km, arm B has db in tb;  r = rate_A / rate_B
given n = da + db:   da ~ Binomial(n, p(r)),   p(r) = r ta / (r ta + tb)
L(r)  = product over looks of p(r)^da (1 - p(r))^db
e(r0) = sum_j w_j L(r_j) / L(r0),   log r_j on a grid with weights N(0, 0.5^2)
stop when e(1) >= 20;   interval = all r0 with e(r0) < 20
```

If the true ratio is $r_0$, $e(r_0)$ is a non-negative martingale that starts at 1. By Ville's inequality it ever reaches $1/\alpha = 20$ with probability at
most $\alpha = 0.05$, however often you look.

Experiment (written before the run, `results/daily/2026-12-24/predictions.md`): Oakland at night (`sight_ped` 30 m), seed 41, 64 copies per arm, 600 s
after a 120 s warm-up, 10 looks. Arm A has a 40 km/h limit that each driver obeys with probability 0.5. Arm B has the posted limits.
H1: strikes per vehicle-km, $\mathrm{RR} = \lambda_A / \lambda_B < 1$, exact conditional Poisson test at 600 s, two-sided $p < 0.05$. Expected 0.73 with
320 strikes in arm B, power 0.94. S1: the sequential test decides for $\mathrm{RR} < 1$ by look 10 (power 0.76). S2: on random halves of
arm B the sequential test rejects in at most 5 % of 2000 splits, and stopping at the first p < 0.05 in more than 10 %.

Result (`results/seqtest/seqtest.json`):

| arm | strikes | vehicle-km | per 1000 km |
|---|---|---|---|
| 40 km/h limit, half obey | 236 | 77227 | 3.06 |
| posted limits | 301 | 76835 | 3.92 |

| test | result | met |
|---|---|---|
| H1, fixed test at minute 10 | RR 0.78 (0.66 to 0.93), p 0.0044 | yes |
| S1, sequential test | decided at minute 8, e = 30.1, RR 0.73 (0.54 to 0.99), 78 % of the exposure | yes |
| S2, equal halves, 10 looks | sequential 0.95 % false alarms, first p < 0.05 15.9 % | yes |

The experiment succeeded. A limit that half the drivers obey still cut pedestrian strikes, by 22 % against 53 % with full compliance (2026-12-23).
The gain sits on the 16 links above 45 km/h: 63 strikes against 115 there (0.55, 0.39 to 0.75), 173 against 186 on the rest (0.93, 0.75 to 1.14; split chosen afterwards).
In pure Poisson simulations of two equal cities, stopping at the first p < 0.05 gives 18 % false alarms with 10 looks and 33 % with 100. The sequential test stays at or below 2 %.
Limits: the run went on after minute 8 to allow the comparison, and the e-value fell back to 9.1 at minute 10. The verdict at minute 8 stands,
because the 5 % covers stopping at the first crossing, but the evidence was thin. The test also costs power: in 2000 resamples of these copies it
decided in 62 %, the fixed test in 83 %; its median stop was at 70 % of the run. It assumes Poisson counts. Variance / mean over copies was 0.87 and
0.67, so strikes were no more clustered than Poisson, and the low 0.67 makes S2 look better than it would in general. Pile-ups may be clustered; check `dispersion` first.
GIF: [docs/img/seqtest.gif](img/seqtest.gif). Figure: [docs/img/seqtest.png](img/seqtest.png).
Merge: yes. Tests pass, `xnet/` is unchanged, the numbers match the results file, the code is complete, no conflict with `main`.
Next: AVBench driver pairs compared with it; a version for paired worlds (`crn`); a prior tuned to small effects.

## 2026-12-23 - Street lights from a short crash record, and which strikes kill
What changed: two analysis tools. `avlab.lightseb` places street lights from a handful of past strikes with empirical Bayes and a
safety performance function (SPF) fitted on other cities. `avlab.severity` turns the impact speed of each pedestrian strike in the
crash log into a risk of death, and tests rates with whole copies as the unit. `avlab.lights.simulate` now takes any city and an optional
speed limit per copy. Figures in `avlab.lightseb_plot`, tests in `tests/test_severity.py`. `xnet/` is unchanged.
Why: yesterday's lighting plan used 237 strikes from 48 copies of the city, and a real city has a few. Empirical Bayes is the standard
remedy (Hauer, *Observational Before-After Studies in Road Safety*, 1997). Counting strikes also treats 15 km/h and 60 km/h alike. The
odds of death grow by a factor of 1.11 per km/h of impact speed (meta-analysis of 20 studies,
[Hussain et al. 2019](https://documentserver.uhasselt.be/handle/1942/28369)).
How it works:

```
class g_i:  0 = a signal or stop sign on every way in, 1 = traffic reaches crosswalk i freely, 2 = freely and above 45 km/h
SPF:        mu_i = exp(c_city + a[g_i]) x_i^b      x_i = vehicle passages x pedestrian rate, mean 1 per city
            strikes y_i ~ negative binomial, variance mu_i + alpha mu_i^2; fitted on Oakland + Squirrel Hill:
            a = 0, 3.70, 5.12;  b = 0.63;  alpha = 3.76
new city:   m_i = mu_i x (sum y / sum mu);  w_i = 1 / (1 + alpha m_i);  EB_i = w_i m_i + (1 - w_i) y_i
plans:      raw = top 93 by y_i (ties: larger x_i);  SPF = top 93 by mu_i (uses no strikes);  EB = top 93 by EB_i
severity:   P(v) = 1 / (1 + exp(-ln(1.11) (v - 57))), v in km/h;   expected deaths D = sum of P(v) over strikes
test of D per km: permute copies between the arms (p), bootstrap copies (interval)
```

Experiments (written before the runs, `results/daily/2026-12-23/predictions.md`). Night, human drivers only, `sight_ped` 30 m, 600 s
after a 120 s warm-up.
H1 (Boston, never used by any rule; 926 crosswalks, 93 lights): 64 dark copies (seed 31) each give one record. Its plans are then
tested in fresh copies (seed 32, 64 per arm). EB / raw strikes per vehicle-km, $\mathrm{RR} < 1$, exact conditional Poisson test,
two-sided $p < 0.05$. Expected 0.70, which needs 123 strikes per arm for power 0.8.
H2 (Oakland, seed 33, 48 copies per arm): expected deaths per vehicle-km, 40 km/h cap / posted limits, $\mathrm{RR} < 1$, permutation
test. The cap changes 16 of 622 links. Expected 0.1, power near 1.

Result (`results/lights/eb.json`, `results/severity/severity.json`):

| Boston plan | strikes | vehicle-km | per 1000 km |
|---|---|---|---|
| past strikes (raw) | 154 | 36470 | 4.22 |
| map and traffic only (SPF) | 98 | 36761 | 2.67 |
| empirical Bayes | 64 | 36707 | 1.74 |

| Oakland limit | strikes | expected deaths | vehicle-km | mean speed |
|---|---|---|---|---|
| posted | 242 | 46.5 | 57435 | 15.2 km/h |
| 40 km/h cap | 116 | 4.1 | 58824 | 15.5 km/h |
| 30 km/h cap | 3 | 0.3 | 56531 | 14.2 km/h |

| test | RR (95 %) | p |
|---|---|---|
| H1 EB / raw | 0.41 (0.30 to 0.56) | 6.3e-10 |
| H2 expected deaths, 40 km/h cap / posted | 0.087 (0.055 to 0.127) | 5.0e-5 (the smallest 20000 permutations can give) |
| S1 EB / SPF | 0.65 (0.47 to 0.91) | 0.0093 (Holm: reject) |
| S1 rerun on a fresh seed, 128 copies per arm | 0.94 (0.76 to 1.17) | 0.59 |
| S2 strikes, 40 km/h cap / posted | 0.47 (0.37 to 0.58) | 5.0e-5 (Holm: reject) |
| S3 deaths ratio / strikes ratio | 0.19 (0.12 to 0.26) | 1.0e-4 (Holm: reject) |
| S4 expected deaths, 30 / 40 km/h cap | 0.07 (0.00 to 0.17) | 5.0e-5 (Holm: reject) |

H1 and H2 met their bars, also after Holm as a pair. With about 3 strikes on record, the raw plan covers 14 % of later strikes in the
dark city and the EB plan 64 %. The raw plan catches up at roughly 100 strikes. Pedestrian strikes on the 16 fast links were 85 of 242 (35 %) but
40.8 of the 46.5 expected deaths (88 %). The cap removed all strikes there, and mean city speed did not fall.
S1 is not a finding. The dark records say that the EB and SPF plans cover the same share of later strikes, so S1 was rerun on a fresh seed
with twice the copies (171 against 181 strikes), and the difference did not repeat. The two plans differ by 0.8 of 93 lights on average (at most 3), so
the first result was a chance draw that passed Holm. With 3 strikes on record the gain comes from the map and traffic, and the strikes add nothing measurable.
The same draw flatters H1: the EB rate from the rerun is 0.55x the raw rate (0.44 to 0.69, not pre-registered), a better guess at the effect than 0.41.
Limits: the raw plan is a weak rival, because it fills its unused lights with the busiest crosswalks, which mostly have signals. The SPF
was fitted on simulated strikes, and all cities share one simulator, so its transfer to Boston is easier than between real cities. The
40 km/h cap works this well because drivers with 30 m of sight can stop from 40 km/h and not from 56 km/h; real reaction times vary. The 50 %
point of the risk curve (57 km/h) is from a preliminary 2018 abstract; moving it by 10 km/h either way gives a ratio of 0.13 or 0.06. Only the
abstracts were read. European cities with 30 km/h limits report 37 % fewer deaths on average
([Yannis and Michelaraki 2024](https://www.mdpi.com/2071-1050/16/11/4382)), far less than the simulated drop, where every driver obeys.
GIF: [docs/img/lightseb.gif](img/lightseb.gif). Figures: [docs/img/lightseb.png](img/lightseb.png), [docs/img/severity.png](img/severity.png).
Next: the 40 km/h cap with partial compliance (`vsl_comply`); light crosswalks by expected deaths; an SPF fitted on one city and tested on
four; a sight distance drawn per driver, so that the 30 m threshold is not shared.

## 2026-12-22 - Street lights: which crosswalks should a dark city light?
What changed: a default-off simulator field, `Behaviour.lit_plan`, read with `J["leg_lit"]`, a bool array [plans, crosswalks].
At night (`sight_ped` > 0) a lit crosswalk is seen as by day, and each copy can use its own lighting plan in one compiled
program. New tools `avlab.lights` (strike counts per crosswalk, planner, tests) and `avlab.lights_plot`; tests in
`tests/test_lights.py`. Changed: `xnet/sim.py` (one field, one lookup in four crosswalk masks).
Why: FHWA credits intersection lighting with up to 42 % fewer nighttime pedestrian injury crashes
([Proven Safety Countermeasures: Lighting](https://highways.dot.gov/safety/proven-safety-countermeasures/lighting)), but a city lights
only some sites. Choosing sites by past crashes overstates the gain, because some were picked for bad luck (regression to
the mean: Hauer, *Observational Before-After Studies in Road Safety*, 1997;
[NCHRP 17-18(3)](https://onlinepubs.trb.org/onlinepubs/nchrp/NCHRP17-18%283%29/Process/process_sections/6.3.htm)).
How it works:

```
seen(crosswalk) = by day, or AV, or distance <= sight_ped, or leg_lit[lit_plan - 1, crosswalk]
train (dark, seed 22):  k_i = strikes at crosswalk i;  q_i = vehicle passages (vehicle-seconds x limit / length);  r_i = pedestrian rate
plans, K = 60 of 608:   past strikes = top K by k_i;   cars x pedestrians = top K by q_i r_i;   random = 4 draws of K
rule (no crash data):   top 10 % by q_i u_i^2 r_i,  u_i = highest limit at which traffic reaches i with no signal or stop sign (else 0)
```

With no plan the result does not change: per-copy counters for a fixed seed are identical (`avlab.speedcheck`, 16 copies x 200
steps), and every crosswalk lit gives the same run as daylight (`tests/test_lights.py`). Speed: three interleaved pairs of 5
runs, medians 2.313, 2.376, 2.822 s before and 2.380, 2.378, 2.207 s after. The first, not interleaved, comparison read 2.159
and 2.050 s before, 2.292 and 2.302 s after; the machine drifts by more than 5 %. The compiled step has the same count of
every operation (24069 in total) before and after, so the feature costs nothing when it is off.

Experiments (each written before its test run, `results/daily/2026-12-22/predictions.md`). Exact conditional Poisson test on
strikes per vehicle-km, two-sided $p < 0.05$, human drivers only, `sight_ped` 30 m, 600 s after a 120 s warm-up.
H1 (Oakland, fresh seed 23, 48 copies per arm): past-strikes plan / random plan, $\mathrm{RR} < 1$; expected 0.6, power above 0.95.
H2 (Squirrel Hill, never used to build the rule, seed 26, 72 copies per arm, K = 38 of 385): rule / random plan,
$\mathrm{RR} < 1$; expected 0.5, power about 0.89.

Result (`results/lights/lights.json`, `results/lights/transfer.json`, `results/lights/sites.json`):

| city | plan | strikes | vehicle-km | per 1000 km |
|---|---|---|---|---|
| Oakland | no lights | 227 | 57513 | 3.95 |
| Oakland | random | 196 | 57666 | 3.40 |
| Oakland | most cars x pedestrians | 218 | 58182 | 3.75 |
| Oakland | past strikes | 56 | 58675 | 0.95 |
| Squirrel Hill | random | 62 | 60921 | 1.02 |
| Squirrel Hill | rule | 80 | 60871 | 1.31 |

| test | RR (95 %) | p |
|---|---|---|
| H1 past strikes / random | 0.28 (0.20 to 0.38) | 6.1e-20 |
| H2 rule / random, new city | 1.29 (0.92 to 1.83) | 0.13 |
| S1 past strikes / cars x pedestrians | 0.25 (0.19 to 0.34) | 3.0e-24 (Holm: reject) |
| S2 random / no lights | 0.86 (0.71 to 1.05) | 0.13 (Holm: keep) |

H1 met its bar. Lighting the 10 % of crosswalks with the most past strikes removed three quarters of strikes (0.24x no lights,
0.18 to 0.33). Those sites held 94 % of strikes in training and 77 % in the fresh dark copies: that gap is the
regression to the mean, and a before-after study would have booked it as a benefit of the lights.
H2 failed. The rule was no better than random in a city it had not seen. Afterwards (not pre-registered) the counts show why.
One half of the rule carries over: crosswalks reached with no signal or stop sign took 213 of 237 strikes in Oakland and 139 of
142 in Squirrel Hill. The other half does not: among those on 40 km/h streets, the busiest are no more dangerous (Oakland: 52 of
170 crosswalks, 47 of 134 strikes; Squirrel Hill random arm: 38 of 120, 11 of 60). In Oakland the rule had looked good because 8 crosswalks on faster streets took 79 strikes. Squirrel Hill has none.
Limits: 48 copies x 10 min of strikes is far more data per crosswalk than a real city has, so the past-strikes plan is
flattered. "Lit" means perfect sight, at any distance, and pedestrians do not adjust. S1's rival plan is weak by design: it put 98 % of
its lights at signals, where few strikes happen. One seed per test.
GIF: [docs/img/lights.gif](img/lights.gif) (a third seed: 24 dark and 24 lit copies, 115 against 18 strikes in 8 minutes).
Figure: [docs/img/lights.png](img/lights.png).
Next: the past-strikes plan with realistic data (1 to 5 strikes in the whole city) against an empirical Bayes ranking; a
budget curve K = 10 to 200; the rule with no traffic term, on uncontrolled crosswalks only, in a third area.

## 2026-12-21 - Night: pedestrians seen late, cars seen by their lights
What changed: a default-off simulator field, `Behaviour.sight_ped` [m]. A human driver sees a pedestrian on a crosswalk
only within `sight_ped` metres; a busy crosswalk farther away neither stops the driver nor holds it back at the line.
Cars, signals and stop lines stay visible, and AVs are unaffected. New tools `avlab.night` (experiment) and
`avlab.night_plot` (figure, GIF); `avlab.foggap_plot.gif` now hunts any crash types (`keys`); tests in `tests/test_night.py`.
Changed: `xnet/sim.py` (one field, three masks).
Why: 78 % of US pedestrian deaths in 2022 happened in the dark (NHTSA, *Traffic Safety Facts: Pedestrians*, DOT HS 813 590),
and on-road studies find low beams reveal a dark-clad pedestrian late, sometimes not at all (FHWA-HRT-04-134;
Wood, Tyrrell et al., on-road conspicuity of pedestrians at night). `Behaviour.sight` (fog) hides cars too, so it cannot
separate the two.
How it works:

```
night      = sight_ped > 0 and driver is human
cw_in_seen = not night or dist_to_line <= sight_ped               # crosswalk at the end of this link (or of this box)
cw_out_seen= not night or dist_to_line + box_len <= sight_ped      # crosswalk just past the junction
cw_busy    = (pedestrian on the near crosswalk and cw_in_seen) or (pedestrian on the far crosswalk and cw_out_seen)
ped2       = (crosswalk at the end of the next link busy, d2 < 80) and (not night or d2 <= sight_ped)
# cw_busy holds a driver at the line; out_cw and ped2 are stop targets. Unseen, the driver keeps going until it sees.
```

With it off the masks are all true. Regression: per-copy counters for a fixed seed are identical before and after
(`avlab.speedcheck --save`, 16 copies x 200 steps), and `tests/test_night.py` checks `sight_ped` 0 and 1e6 give the
same run. Speed: medians 2.302 and 2.242 s before, 2.285 and 2.206 s after (two runs of 5 each), ratio 0.99.

Experiment (written before the run, `results/daily/2026-12-21/predictions.md`): Oakland, calibrated drivers, one compiled
program, 48 copies per arm, seed 21, 120 s warm-up, 600 s measured. Arms: day half-AV (`p_av` 0.5), night no-AV
(`sight_ped` 30 m), night half-AV. $k_H$ = pedestrian strikes by human-driven vehicles, $x_H$ = human vehicle-km,
$\lambda_H = k_H / x_H$.
H1 (spillover): $\mathrm{RR} = \lambda_H[\text{night, half AV}] / \lambda_H[\text{night, no AV}] < 1$, because an AV that stops
for a pedestrian also stops the human behind it, who sees the AV. Exact conditional Poisson test, two-sided $p < 0.05$.
Expected RR 0.75 with about 240 and 450 strikes (power above 0.9). Secondary (Holm over 2): S1 night / day human rate in
the half-AV city; S2 AV / human rate at night.

Result (`results/night/night.json`):

| arm | human ped strikes | human veh-km | per 1000 km | AV ped strikes | AV veh-km | city km/h |
|---|---|---|---|---|---|---|
| day, half AV | 4 | 31611 | 0.13 | 4 | 27362 | 15.81 |
| night, no AV | 249 | 57575 | 4.32 | 0 | 0 | 15.54 |
| night, half AV | 107 | 31455 | 3.40 | 1 | 26861 | 15.73 |

| test | RR (95 %) | p |
|---|---|---|
| H1 human strikes per human km, night half-AV / night no-AV | 0.79 (0.62 to 0.99) | 0.040 |
| S1 human, night / day (half AV) | 26.9 (10.2 to 100) | 2.0e-27 (Holm: reject) |
| S2 AV / human at night (half AV) | 0.011 (0.0003 to 0.062) | 1.1e-27 (Holm: reject) |

H1 met its bar: success, by a small margin. Half the cars being AVs lowered the human drivers' own pedestrian strike rate
by about a fifth, which fits the leader mechanism. The run had fewer strikes than planned (107 against about 240), so the
power at RR 0.79 was near 0.55, and $p = 0.040$ should be read as weak evidence. Night raised human pedestrian strikes 27-fold. That
is likely too large for a real city, where many crosswalks are lit: 30 m with no street lights is a harsh setting. Mean impact speed fell from
40.4 km/h (day, 8 strikes) to 31.5 and 35.7 km/h at night.
Limits: one seed, one city, one sight value; no street lights (every crosswalk is dark), and pedestrians do not adjust.
The spillover is not split into its mechanism: a human stopped behind an AV and a human who simply drives fewer km near
crosswalks are not told apart.
GIF: [docs/img/night.gif](img/night.gif) (the same moment by day and at night: the night driver runs into the crosswalk).
Figure: [docs/img/night.png](img/night.png).
Next: replicate H1 on a new seed with 96 copies; a `sight_ped` dose curve 15 to 60 m, calibrated to the dark/light
pedestrian risk of clock-change studies (Sullivan and Flannagan, *Accid. Anal. Prev.* 2002); lit crosswalks (a link mask, as
`J["link_fog"]`); split human strikes by whether the leader was an AV (crash log).

## 2026-12-20 - The other party of junction and lane-change crashes
What changed: `xnet.sim.step(diag=True)` returns two new arrays: `in_other`, a car on the other side of the junction conflict
point that was hit, and `ss_other`, the car a lane changer cut into (-1 when there is none). The code sits inside the
`if diag:` branch, so the plain step is untouched. `avlab.crashlog` fills the `other*` columns of junction and lane-change
rows from them. New: `avlab.crossparty` (experiment and tests), `avlab.crossparty_plot`, `tests/test_crossparty.py`;
`tests/test_whohit.py` now expects a party on junction and lane-change rows.
Overlap: the 2026-12-19 run built the same capability (`j_other`, `lc_other`, `avlab.whojunc`) in PR #6, which is still
open (its H1, a mixing test, was not met). This run started from `main` and did not see it until the end, so this branch
repeats the `diag` change under other names. Merge only one of the two; this run's new part is the partner-rate test.
Why: the 2026-12-18 run could split rear-end crashes by pair but not junction crashes, the type that fog at junction gaps
raised tenfold (2026-12-16). Real AV crash reports show the same gap: the California DMV reports name the other party, and
most AV-involved junction collisions there involve a human-driven car that entered the AV's path (Pokorny and Høye,
*Traffic Safety Research*, 2022).
How it works:

```
in step(diag=True), after the collision masks:
    near_b[i, k]  = car i's body overlaps conflict point k of its junction path    (the same test the collision uses)
    slot[c, side] = highest slot overlapping (c, side), preferring cars that are not already wrecks
    in_other[i]   = slot[c, 1 - side_i] for a hit conflict c that car i overlaps, if car i is a junction crash, else -1
    ss_other[i]   = the target-lane car the lane changer collided with, if car i sideswiped, else -1
crash log row: other = lead (rear-end) | in_other (junction) | ss_other (lane change); other_av, other_kind, other_v from it
pairs: keep junction rows with slot < other (each crash has two rows that point at each other)
```

$n_{HH}, n_{HA}, n_{AA}$ are junction pairs by type; $x_A, x_H$ are AV and human vehicle-hours. A human row's partner is an
AV $n_{HA}$ times and a human $2 n_{HH}$ times, so $\mathrm{RR} = (n_{HA}/x_A)/(2 n_{HH}/x_H)$ compares how often each type is
the other party of a human's junction crash, per hour on the road.

Experiment (written before the run, `results/daily/2026-12-20/predictions.md`): Oakland, calibrated drivers, `p_av` 0.5,
human sight 20 m with `sight_gap` (AVs see as usual), 96 copies, seed 20, 120 s warm-up, 600 s measured. H1: RR < 1, exact
conditional Poisson test, two-sided $p < 0.05$, and a copy-level bootstrap interval (2000 resamples) below 1 because the two
rows of a human pair are dependent. Expected RR about 0.5 with about 35 pairs per arm (power about 0.8). Secondary (Holm
over 2): S1 involvement per hour AV / human < 1; S2 AV + AV pairs against random pairing, $n_{AA} \sim \mathrm{Binomial}(m, a^2)$
with $a$ the AV share of involvements. A `--quick` run (8 copies) was seen before the full run: RR 0.22 (0.07 to 0.57).

Result (`results/crossparty/crossparty.json`):

| pair | human + human | human + AV | AV + AV |
|---|---|---|---|
| junction crashes | 312 | 93 | 0 |

| test | estimate (95 %) | p |
|---|---|---|
| H1 AV as the other party of a human, per hour, AV / human | 0.19 (0.15 to 0.24); bootstrap 0.15 to 0.24 | 1.4e-69 |
| S1 junction-crash involvement per hour, AV / human | 0.16 (0.13 to 0.20) | 6.6e-91 (Holm: reject) |
| S2 AV + AV pairs, observed vs random pairing | 0 vs 5.3 expected | 0.0079 (Holm: reject) |

H1 met its bar: success. An AV was the other party of a fogged human's junction crash 27.9 times per 1000 AV-hours against
143.6 for human-driven vehicles. The effect is larger than predicted (0.19, expected 0.5). The pair does not say who erred, so
it does not show that AVs avoid fogged drivers; it shows they are hit far less often than a human in the same traffic.
Limits: one seed, one city, fog on humans only. Of 816 junction rows, all had a party and 810 formed reciprocal pairs (6
rows sit in conflict points with more than two cars). No sideswipes occurred, so `ss_other` is tested only for its shape.
Speed: the non-diag step is unchanged and its per-copy counters for 16 copies at seed 0 are identical before and after.
Timing (median of 5 runs of 200 steps x 16 copies) in two rounds: 1.863 s before, 2.061 s after (ratio 1.106); then 1.986 s
after, 2.199 s before (0.903). The first-round ratio breaks the 1.05 bar; the reversed second round shows it is machine
noise on shared cores, as expected for code that the non-diag program never traces (`results/daily/2026-12-20/speed.json`).
GIF: [docs/img/crossparty.gif](img/crossparty.gif) (a fogged car and an AV collide in a junction). Figure:
[docs/img/crossparty.png](img/crossparty.png).
Next: who had priority in each pair; the same split with clear sight; the lane-change party where sideswipes happen.

## 2026-12-19 - The other party of junction and lane-change crashes
What changed: `xnet.sim.step(diag=True)` now also returns `j_other`, the vehicle on the other side of the conflict point
of a junction crash, and `lc_other`, the car a crashing lane changer cut into (-1 when there is none). They are computed
only inside `if diag:`, so the plain and RL steps are unchanged. `avlab.crashlog` fills the `other*` columns for junction
and lane-change rows as well as rear-end rows. New tools `avlab.whojunc` (pairs, random-mixing test) and
`avlab.whojunc_plot` (figure, GIF); tests in `tests/test_whojunc.py`; `tests/test_whohit.py` updated.
Why: the 2026-12-18 log could split rear-ends by who hit whom but not junction crashes, the other crash type AV fleet
reports emphasise (an analysis of 78 serious Waymo crashes reported to NHTSA, Aug 2025 to Mar 2026, found most were
caused by others, including T-bones at intersections; *Understanding AI*, "Human drivers keep crashing into Waymos", 2026).
How it works:

```
in step(diag=True), after the collision check:
    side_slot[c, side] = highest slot whose body is inside conflict point c on that side
    j_other[i]  = side_slot[c, 1 - side_i] over the hit conflict points c of car i      (if i is in a box conflict)
    lc_other[i] = car in the target lane it cut into (leader if the front gap < 0, else follower)   (if i's lane change crashed)
crashlog: other = lead (rear-end) | j_other (junction) | lc_other (lane change) | -1
whojunc:  pairs = unordered {i, j} per copy and step; types HH, HA, AA
```

Let $n$ pairs have $n_A = 2 n_{AA} + n_{HA}$ AV ends. If crash partners mixed at random, the number of mixed pairs given
$n$ and $n_A$ follows Levene's (1949) distribution,
$P(n_{HA} = h) = \frac{n!}{n_{HH}!\,h!\,n_{AA}!}\,2^h \frac{n_A!\,(2n - n_A)!}{(2n)!}$, the Hardy-Weinberg exact test.
$M = n_{AA} / E[n_{AA}]$ is the mixing ratio; $M < 1$ means AVs crash into each other less often than chance.

Checks: with `diag` off, the lowered program of 200 steps x 4 copies is text-identical before and after the change, and the
metrics are identical (`results/daily/2026-12-19/default_off_check.json`). The speed ratio is therefore 1.0 by construction;
it was not timed. In an 8-copy run every junction row names a partner that names it back.

Experiment (written before the run, `results/daily/2026-12-19/predictions.md`): Oakland, calibrated drivers, `p_av` 0.7,
human sight 30 m with `sight_gap` = 1 (fogged humans judge junction gaps only within 30 m; AVs see as usual), 2 x 96 copies
(seeds 19, 20), 120 s warm-up, 600 s measured. H1: $M < 1$, exact two-sided test, $p < 0.05$; expected $M \approx 0$
because the AV box-entry barrier checks every occupied conflict point; power above 0.95 if $E[n_{AA}] \approx 13$ and
$M = 0.3$. Secondary (Holm over 2): S1 human share of mixed lane-change crashes $> 1/2$; S2 junction involvement per
vehicle-hour, AV / human $< 1$.

Result (`results/whojunc/whojunc.json`):

| pairs | HH | HA | AA |
|---|---|---|---|
| observed | 64 | 63 | 7 |
| random mixing | 68.0 | 55.1 | 11.0 |

| test | estimate (95 %) | p |
|---|---|---|
| H1 mixing ratio $M$ (AV + AV pairs) | 0.64 (0.26 to 1.32, approximate) | 0.14 |
| S1 human share of mixed lane-change crashes | no lane-change crashes (n 0) | 1 (untestable) |
| S2 junction involvement per vehicle-hour, AV / human | 0.26 (0.20 to 0.34) | 1.6e-26 (Holm: reject) |

H1 did not meet its bar: not successful. Two AVs collided at a junction 7 times in 134 junction crashes, fewer than the
11.0 random mixing predicts but not significantly, so the barrier does not keep AVs off each other the way I predicted.
AVs were in junction crashes at 0.26x the human rate per vehicle-hour (8.5 against 33.0 per 1000 vehicle-hours).
Limits: one city, fog on human gap judgement only, a 70 % AV share chosen to raise AV-AV encounters. The interval for $M$
treats $E[n_{AA}]$ as known. There were no lane-change crashes at all, so `lc_other` is checked only by the code path, not by data.
GIF: [docs/img/whojunc.gif](img/whojunc.gif) (a left-turn conflict: an AV at 59 km/h and a car at 18 km/h). Figure:
[docs/img/whojunc.png](img/whojunc.png).
Next: open the 7 AV + AV junction crashes with `avlab.blackbox` (which barrier check let them in: the arrival-time margin
or a car already in the box?); the same mixing test at `p_av` 0.5 and 0.9; a lane-change crash setting (two-lane links,
`nolook` drivers) to put data through `lc_other`.

## 2026-12-18 - Who hits whom: the other party of rear-end crashes
What changed: `avlab.crashlog` rows now carry the other party of every rear-end crash: the slot, AV flag, kind and speed of
the leader the striker ran into (new columns `other`, `other_av`, `other_kind`, `other_v`; -1 for other roles). New tools
`avlab.whohit` (experiment, pair counts and tests) and `avlab.whohit_plot` (figure, GIF); tests in `tests/test_whohit.py`
(the log stays passive, every rear-end row has a leader that is not itself, the pair and share tests). `xnet/` is untouched:
the leader index was already in `step(diag=True)`.
Why: crash reports from AV fleets say AVs are mostly hit from behind: in one analysis of California DMV reports the AV was
struck from behind in 73 % of its autonomous-mode crashes (engrXiv preprint 1564, later in *Accident Analysis and
Prevention*, 2021), and most 2021-2022 autonomous-mode collisions were rear-ends at junctions (Pokorny and Høye, *Traffic
Safety Research*, 2022). Those are shares, not rates. The log could not ask the question until a crash
row knew who was in front.
How it works:

```
for each step, for each copy:
    out, d   = xnet.sim.step(state, diag=True)          # unchanged simulator step
    rear_end = role == rear and d["lead"] >= 0
    other    = d["lead"] if rear_end else -1           # slot of the car in front, before the step
    row     += [other, av[other], kind[other], v[other]]
pairs n[a, b] = rear-end rows with striker type a, struck type b, a, b in {human, AV}
```

$s = n_{HA} / (n_{HA} + n_{AH})$ is the share of mixed pairs in which a human strikes an AV. If type did not matter, the
follower in a mixed pair would be either type with chance $1/2$, so $n_{HA} \sim \mathrm{Binomial}(n_{HA} + n_{AH}, 1/2)$.
Rates per vehicle-hour $x$ of each type: struck $\lambda^{s}_A = n_{\cdot A} / x_A$, striker $\lambda^{k}_A = n_{A \cdot} / x_A$,
and the same for humans ($H$ = every vehicle that is not an AV: cars, buses, vans, bikes).

Experiment (written before the run, `results/daily/2026-12-18/predictions.md`): Oakland, calibrated drivers, `p_av` 0.5
(the simulator's rule-based AV), human sight 25 m (`Behaviour.sight`; the AVs see as usual), 96 copies, seed 18, 120 s
warm-up, 600 s measured. A clear dry city gave one rear-end in 8 copies x 300 s, too few to test; 25 m sight gave 6.
H1: $s > 1/2$, exact two-sided binomial test, $p < 0.05$. Expected $s \approx 0.8$ with about 35 mixed pairs (power about
0.9 at $s = 0.75$). Secondary (Holm over 2): S1 struck rate AV / human $> 1$ (expected 1.5); S2 striker rate AV / human $< 1$.

Result (`results/whohit/whohit.json`):

| striker -> struck | human | AV |
|---|---|---|
| human | 148 | 70 |
| AV | 12 | 2 |

| test | estimate (95 %) | p |
|---|---|---|
| H1 share of mixed pairs where a human strikes an AV | 0.85 (0.76 to 0.92), n 82 | 4.1e-11 |
| S1 rear-ended per vehicle-hour, AV / human (predicted > 1) | 0.58 (0.43 to 0.77) | 8.7e-5 (Holm: reject, opposite direction) |
| S2 rear-ending per vehicle-hour, AV / human | 0.082 (0.044 to 0.14) | 4.8e-38 (Holm: reject) |

H1 met its bar: success. In 70 of 82 mixed rear-end pairs the human was the striker, close to the field share. The rate
says the opposite of the share: an AV was rear-ended 22.0 times per 1000 AV-hours against 38.1 for human-driven vehicles,
so S1's predicted direction failed. The share is high because fogged humans strike 12 times as often as AVs (S2), and a
human striker hits an AV in 70 of 218 crashes (32 %) while AVs are 44 % of vehicle-hours. Struck humans include 21 vans and
6 cyclists, which AVs never are. Median closing speed was 21 to 23 km/h except AV into human, 1.6 km/h (12 crashes).
Limits: one seed, one city, fog on human drivers only. The share null assumes a random order of mixed pairs; with fog the
striker type is the cause. Rear-end rows (232) include 12 that the simulator's counters file under `merge` or `bicycle` (220 `rear-end`). The
struck leader is not a wreck in `xnet`, so it stays in traffic.
GIF: [docs/img/whohit.gif](img/whohit.gif) (a fogged car runs into a stopped AV). Figure: [docs/img/whohit.png](img/whohit.png).
Next: the same pair split on a clear day with 4x the copies (is the AV's earlier braking a cause when nobody is fogged?);
the other party for junction and lane-change crashes (needs the conflict index in `diag`, a default-off output change);
rates of being rear-ended by AV share 0.1 to 0.9.

## 2026-12-17 - Look twice in fog before accepting a gap
What changed: a default-off simulator field, `Behaviour.gap_wait` [s], read only with `sight_gap` > 0 and `sight` > 0. A
fogged human driver who must yield (stop sign, left turn, right on red) accepts a gap only after standing at the line for
`gap_wait` seconds; cars that come into sight during the wait block the gap as before. New tools `avlab.foglook`
(experiment) and `avlab.foglook_plot` (figure, GIF); `avlab.foggap_plot.gif` now takes any two arms; tests in
`tests/test_foglook.py`. Changed: `xnet/sim.py` (one field, two lines).
Why: the 2026-12-16 run showed that hiding cross traffic beyond sight raises junction crashes tenfold. The usual advice for
a blind junction is to stop, wait and look again; road design gives a minor-road driver $v\,t_g$ of clear view with
$t_g \approx 7.5$ s (Harwood et al., NCHRP 2000; NASEM *Human Factors Guidelines for Road Systems*, 3rd ed., 2025), and
left turners with a sight problem accept shorter gaps in the field (HKU study, hub.hku.hk/10722/231699). No study we found
tests a wait in fog.
How it works:

```
yielder  = stop sign or left turn or (right turn on red)
wait_t   = seconds this driver has stood at the line (existing counter)
fogged   = human and sight_gap > 0 and sight > 0 (and on a fogged link when J["link_fog"] exists)
gap_ok   = (as on 2026-12-16: no conflict occupied, arriving within sight, or held by an earlier waiter)
gap_ok   = gap_ok and not (gap_wait > 0 and fogged and yielder and wait_t < gap_wait)
```

The physics prior was against it. At the moment of acceptance a car just beyond sight $s$ still arrives in $s / v$ seconds
(2.7 s for 30 m at 40 km/h), however long the driver waited.

Experiment (written before the run, `results/daily/2026-12-17/predictions.md`): Oakland, one compiled program, three arms of
48 copies, seed 17, 120 s warm-up, 600 s measured. All arms at 30 m sight with `sight_gap`; `gap_wait` 0, 3 and 6 s.
Junction crashes $k$ = angle + left-turn; rate $\lambda = k / x$ per vehicle-km $x$. Exposure is distance because the quick
probe showed the wait slows the city, and a slower city has fewer crashes per hour for unrelated reasons.
H1: $\mathrm{RR} = \lambda_{3\,\text{s}} / \lambda_{0} < 1$, exact conditional Poisson test, two-sided $p < 0.05$. Expected RR
0.6 with $k_0 \approx 130$; $k \ge 2(1.96 + 0.84)^2 / (\log 0.6)^2 = 60$ per arm gives power above 0.9. Secondary (Holm over
2): S1 all crashes per km, 3 s vs 0; S2 junction crashes per km, 6 s vs 3 s.

Result (`results/foglook/foglook.json`):

| arm | junction crashes | per 1000 veh-km | all crashes | per 1000 veh-km | pedestrian | speed km/h | trips finished |
|---|---|---|---|---|---|---|---|
| no look | 113 | 1.94 | 300 | 5.16 | 121 | 15.58 | 21444 |
| look 3 s | 65 | 1.32 | 303 | 6.13 | 166 | 11.79 | 15604 |
| look 6 s | 63 | 1.49 | 258 | 6.09 | 152 | 9.51 | 11901 |

| test | RR (95 %) | p |
|---|---|---|
| H1 junction per km, 3 s vs 0 | 0.68 (0.49 to 0.93) | 0.013 |
| S1 all crashes per km, 3 s vs 0 | 1.19 (1.01 to 1.40) | 0.034 (Holm: n.s.) |
| S2 junction per km, 6 s vs 3 s | 1.13 (0.79 to 1.62) | 0.54 (Holm: n.s.) |
| junction per vehicle-hour, 3 s vs 0 (reported, not tested) | 0.51 (0.37 to 0.70) | 1.6e-5 |

H1 met its bar: success. A 3 s look cut junction crossing crashes per km by a third, but the city slowed by 24 % (38.9 % at
6 s), finished 27 % fewer trips, and all crashes per km went up, not down: pedestrian strikes rose from 121 to 166 while
the junction crashes fell. A longer wait bought nothing more. Default-off checks: per-copy counters, positions and speeds
for a fixed seed identical before and after (default, `sight` 30 m with `sight_gap`, `sight` 40 m with `fog_adapt`);
`avlab.speedcheck` median 1.370 s before, 1.270 s after (ratio 0.93).
Limits: one seed, one sight distance, one city. The rise in pedestrian strikes is a secondary that missed Holm and its cause
is not shown (queues behind waiting drivers, or more time near crosswalks, are guesses). The wait applies to every fogged
yielder, including those with a clear view in practice.
GIF: [docs/img/foglook.gif](img/foglook.gif) (same state, two yield rules). Figure: [docs/img/foglook.png](img/foglook.png).
Next: split the extra pedestrian strikes by site (crash log: at the junction's crosswalks or mid-block behind queues); a
wait that applies only when the visible stretch is shorter than $v\,t_\text{crit}$; AVs as cross traffic in a half-AV
fogged city.

## 2026-12-16 - Fog hides cross traffic at junction gaps
What changed: a default-off simulator field, `Behaviour.sight_gap`, extends fog to gap acceptance. With it on, a fogged
human driver about to enter a junction counts a car on a conflicting approach as arriving only if that car is within
`sight` metres of the junction. Cars already in the box and drivers waiting at the line are still seen. New tools
`avlab.foggap` (experiment) and `avlab.foggap_plot` (figure, GIF); tests in `tests/test_foggap.py`. Changed: `xnet/sim.py`
(one field, eight lines).
Why: until today fog hid only what lay on a driver's own path, so a driver in 30 m fog still judged gaps against cars
150 m away. Road design asks for the opposite: the intersection sight triangle needs $d_\text{ISD} = v_\text{major}\,t_g$
of clear view, with $t_g \approx 7.5$ s for a left turn from a stop (AASHTO Green Book ch. 9; NASEM *Human Factors
Guidelines for Road Systems*, 3rd ed., 2025). Weather also changes left-turn gap choice (Yan and Radwan 2008, TRR 2257).
How it works:

```
for each movement m:  t_arr[m]  = min over cars arriving on m (up to 3 junctions upstream) of time to the line
                      t_vis[m]  = the same min, over cars whose distance d to the line is <= r
                      r = sight if (sight_gap > 0 and sight > 0) else 1e9
fogged = human and sight_gap > 0 and sight > 0 (and on a link of J["link_fog"] when that mask exists)
for each conflict of my move with movement m:  arriving = higher priority and (t_vis[m] if fogged else t_arr[m]) < t_crit
gap_ok = no conflict is occupied, arriving, or held by a driver who was waiting first
```

Experiment (written before the run, `results/daily/2026-12-16/predictions.md`): Oakland, three arms in one compiled
program, 48 copies each, seed 16, 120 s warm-up, 600 s measured: clear, fog at 30 m sight, fog at 30 m with `sight_gap`.
Junction crashes $k$ = angle + left-turn. H1: $\mathrm{RR} = \lambda_\text{gap}/\lambda_\text{fog} > 1$ with
$\lambda = k / t$ per vehicle-hour $t$; exact conditional Poisson test, two-sided $p < 0.05$. Expected RR 4 with
$k_\text{fog} \approx 6$; power about 0.86. Secondary (Holm over 2): S1 all crashes, gap vs fog; S2 junction crashes,
fog vs clear.

Result (`results/foggap/foggap.json`):

| arm | junction crashes | per 1000 veh-h | all crashes | per 1000 veh-h | speed km/h |
|---|---|---|---|---|---|
| clear | 8 | 2.14 | 27 | 7.2 | 15.74 |
| fog 30 m | 13 | 3.48 | 185 | 49.5 | 15.53 |
| fog 30 m + sight_gap | 135 | 36.06 | 369 | 98.6 | 15.39 |

| test | RR (95 %) | p |
|---|---|---|
| H1 junction, gap vs fog | 10.4 (5.86 to 20.0) | 9.5e-27 |
| S1 all crashes, gap vs fog | 1.99 (1.66 to 2.39) | 4.3e-15 (Holm: reject) |
| S2 junction, fog vs clear | 1.63 (0.62 to 4.52) | 0.29 (Holm: n.s.) |

H1 met its bar: success. When fog also hides cross traffic, junction crossing crashes rise tenfold and the city's crash
count doubles; the extra crashes are left-turn (112 vs 10) and angle (23 vs 3) impacts, plus rear-ends (49 vs 5) and
merges (24 vs 7) behind them, while pedestrian strikes do not change (158 vs 159). S2 confirms that before today fog
did not reach the gap check. Default-off checks: per-copy counters for a fixed seed identical before and after (default,
`sight` 30 m, `sight` 40 m with `fog_adapt`); `avlab.speedcheck` median 2.209 s before, 2.238 s after (ratio 1.013).
Limits: drivers in this model keep their normal critical gap $t_\text{crit}$ (4.0 to 5.5 s) in fog and do not wait
longer for a clear view, so 10x is an upper bound for drivers who do not compensate; one seed, one sight distance.
GIF: [docs/img/foggap.gif](img/foggap.gif) (same state, two gap checks). Figure: [docs/img/foggap.png](img/foggap.png).
Next: a cautious gap rule in fog (accept only if the visible stretch covers $v\,t_\text{crit}$, else creep and wait);
a sight dose curve 20 to 80 m for junction crashes; AVs as the hidden cross traffic (does a half-AV city help when the
AVs see through fog?).

## 2026-12-15 - Fog limit ignored by the fastest drivers
What changed: a default-off simulator field, `Behaviour.vsl_comply_fast`, decides who ignores the fog speed limit. At 0 a
random share $1-c$ of human drivers ignores it (the 2026-12-14 model); at 1 the fastest share $1-c$ does. New tools
`avlab.vslwho` (experiment) and `avlab.vslwho_plot` (figure, GIF); tests in `tests/test_vsl.py`. Changed: `xnet/sim.py` (one
field, two lines).
Why: real drivers who ignore fog limits are the ones who already drive fast (Virginia I-77 fog VSL evaluations, VTRC
[17-R4](https://vtrc.virginia.gov/reports/all-reports/17-r4/) and [19-R6](https://vtrc.virginia.gov/reports/all-reports/19-r6/));
the 2026-12-14 run assumed they were a random draw.
How it works:

```
v0f ~ U(0.9, 1.2) per human driver (buses 0.85)          # desired speed = v0f x link limit
u = clip((v0f - 0.9) / 0.3, 0, 0.9999) if vsl_comply_fast else trip_u (hash of slot, trip start)
on links of J["link_vsl"]: limit = link limit if (human and u >= c) else min(link limit, vsl)
```

Experiment (written before the run, `results/daily/2026-12-15/predictions.md`): Oakland, fog bank at 40 m sight on the 16
fast links (Ff) and 158 matched 40 km/h links (Fs), 40 km/h limit on Ff, $c = 0.75$. Two arms in one program, 112 copies
each, seed 15, 600 s: rand and fast. H1: $\mathrm{RR} = \lambda_\text{fast}(F_f)/\lambda_\text{rand}(F_f) > 1$, exact
conditional Poisson test, two-sided $p < 0.05$. If a driver's fog crash rate scales as $v_{0f}^b$, the expected RR is
$E[v^b \mid \text{top } 25\%]/E[v^b]$: 1.45 at $b = 4$, 2.12 at $b = 10$. Predicted about 2; power about 0.9 at 2.1.
Secondary (Holm over 2): S1 the city, S2 the 40 km/h fogged links.

Result:

| region | random 25 % ignore | fastest 25 % ignore | RR (95 %) | p |
|---|---|---|---|---|
| Ff, 16 fast links (H1) | 19 crashes, 25.6 /1000 veh-h | 53, 68.4 | 2.67 (1.55 to 4.77) | 1.3e-4 |
| whole city (S1) | 66, 7.6 | 89, 10.2 | 1.34 (0.96 to 1.87) | 0.077 (Holm n.s.) |
| Fs, 40 km/h links (S2) | 23, 12.3 | 17, 9.2 | 0.74 (0.37 to 1.46) | 0.43 (Holm n.s.) |

H1 met its bar: success. When the fastest quarter ignores the limit, the fast fogged links have 2.67 times the crashes of a
random quarter ignoring it, at the same compliance. The 2026-12-14 estimate (39.7 per 1000 veh-h at $c = 0.75$) is
therefore optimistic if non-compliance follows speed. Mean city speed hardly moved (15.98 vs 15.86 km/h). Default-off checks:
per-copy counters of `avlab.speedcheck` identical before and after; speed median of 10 runs 2.332 s before, 2.362 s after
(ratio 1.01; the two rounds gave 1.06 and 0.97, and the new line is not compiled without `J["link_vsl"]`).
Limits: the point estimate is above the power model even at $b = 14$, but its interval (1.55 to 4.77) covers $b \gtrsim 5$; one
seed. The run used `min(u, 0.9999)` before a fix clamped buses to $u = 0$; at $c = 0.75$ both give the same result.
GIF: [docs/img/vslwho.gif](img/vslwho.gif). Figure: [docs/img/vslwho.png](img/vslwho.png).
Next: tie ignoring to `aggr` (a second driver type); estimate $b$ directly with $c$ = 0.5 and 0.9 under both rules; a
transition zone upstream of the bank.

## 2026-12-14 - Drivers who ignore the fog speed limit

**What changed.** New `Behaviour.vsl_comply` (default 1 = every driver obeys) in `xnet/sim.py`. With the mask `J["link_vsl"]`
and `Behaviour.vsl`, each human driver obeys the variable limit with probability $c$, drawn once per trip by
`xnet.sim.trip_u` (an integer hash of slot index and trip start, so no new state). A driver who does not obey keeps the
link's normal limit as the desired-speed cap. AVs always obey; entry speeds of new arrivals keep the limit. New
`avlab/vslcomply.py` (the experiment), `avlab/vslcomply_plot.py`, `tests/test_vslcomply.py` (2 tests), 2 tests in
`tests/test_vsl.py`, `docs/img/vslcomply.png`, `docs/img/vslcomply.gif`, `results/vslcomply/vslcomply.json`,
`results/daily/2026-12-14/`.
**Why.** On 2026-12-13 every driver obeyed the fog limit. Real compliance with variable limits is partial, and the safety
effect of a VSL system depends on it (Hellinga and Mandelzys 2011, J. Transp. Eng. 137(4), simulation of freeway VSL at
several compliance levels; Varotto et al. 2021, Accid. Anal. Prev., observed compliance with VSL sequences).
**How it works.**
```
in xnet.sim.step, after vlim = link_v[link] (link_v already holds min(limit, vsl) on J["link_vsl"]):
    if "link_vsl" in net:
        u = trip_u(st)                      # hash(slot, round(t0 / DT)) -> uniform [0, 1), fixed for the trip
        vlim = where(on_link & human & (u >= vsl_comply), net["link_v"][link], vlim)   # ignorers keep the normal limit
avlab.vslcomply: Ff, Fs = fogspeed.masks(oakland); J["link_fog"] = Ff | Fs; J["link_vsl"] = Ff
                 arms in one program, 48 copies each, seed 14, 120 s + 600 s, avlab.crashlog:
                   bank (sight 40 m, no limit), c100, c75, c50 (sight 40 m, vsl 40 km/h, vsl_comply 1, 0.75, 0.5)
                 lambda_a(R) = k_a(R) / t_a(R); exact conditional Poisson test against RR = 1 (H1, S1) or RR = 0.5 (S2)
```
Checks on the `xnet/` change: without the key the code path is unchanged; with the key and `vsl_comply` 1 the run is
bit-identical to 2026-12-13's field (test); 0 and 0.5 change the run (test); `trip_u` is uniform and fixed per trip (test).
The per-copy counters of `avlab.speedcheck` (16 copies, 200 steps, seed 0) are identical before and after. Speed, median of
5 runs run back to back on an idle machine: 1.813 s before, 1.730 s after (0.95x, bar 1.05).
**Experiment** (`results/daily/2026-12-14/predictions.md`, written before the run). H1:
$\lambda_{c50}(F_f)/\lambda_{c100}(F_f) > 1$, two-sided $p < 0.05$; expected about 23 vs 1 events, power above 0.95.
Secondary (Holm over 2): S1 $\lambda_{c75}(F_f)/\lambda_{c100}(F_f) > 1$; S2 $\lambda_{c50}(F_f)/\lambda_\text{bank}(F_f) > 0.5$
(predicted 0.6: fast ignorers meeting slow compliers in fog should cost more than their share; power about 0.2, declared
underpowered).
**Result** (`results/vslcomply/vslcomply.json`, 569 s wall). Crash events on the 16 fast fogged links:

| arm | crashes / veh-h | per 1000 veh-h | city crashes | city km/h |
|---|---|---|---|---|
| no limit (fog bank) | 49 / 316 | 155 | 73 | 15.86 |
| c = 0.5 | 25 / 317 | 78.9 | 44 | 15.84 |
| c = 0.75 | 13 / 328 | 39.7 | 36 | 15.87 |
| c = 1 | 0 / 329 | 0 | 25 | 15.93 |

| test | ratio (95 %) | p |
|---|---|---|
| H1: c 0.5 / c 1 | infinite (lower bound 6.5) | 1.9e-8 |
| S1: c 0.75 / c 1 | infinite (lower bound 3.1) | 1.2e-4, Holm yes |
| S2: c 0.5 / no limit, against 0.5 | 0.51 (0.30 to 0.84) | 1.0, Holm no |
| c 0.75 / no limit (not registered) | 0.26 (0.13 to 0.48) | 1.5e-6 |

Success: H1 meets its bar, and the default-off and speed checks passed. The crash rate fell in a straight line with compliance:
the no-limit rate times $(1 - c)$ predicts 77.6 and 38.8 per 1000 vehicle-hours at $c$ = 0.5 and 0.75, against 78.9 and
39.7 observed. The prediction that mixed speeds cost extra (S2 above 0.5) failed: ignorers crashed at their own fog rate, no
more.
**Limits.** Compliance is a coin per trip, independent of everything else; real ignorers are likely the faster, more
aggressive drivers, which would bend the line upward. The interval on S2 (0.30 to 0.84) still allows a ratio up to 0.84.
The 2026-12-13 rise on fogged 40 km/h links did not clearly repeat (c 1 vs no limit 13 vs 8, 1.61, 0.62 to 4.47, p 0.38).
**Next.** Tie non-compliance to the driver's desired-speed factor `v0f` or the `aggr` flag (do fast drivers ignoring the
limit bend the line?); a transition zone upstream of the bank; partial compliance for `fog_adapt`.
GIF: `docs/img/vslcomply.gif`. Figure: `docs/img/vslcomply.png`.

---

## 2026-12-13 - A speed limit that switches on in fog (per copy)

**What changed.** New `Behaviour.vsl` [m/s] (default 0 = off) in `xnet/sim.py`. With a link mask `J["link_vsl"]` in the jnp
network, the limit on the masked links becomes $\min(v_\text{link}, \text{vsl})$ in that copy only, for every driver (AVs
too), as the desired-speed cap and as the entry speed of new arrivals. Without the key the code path is unchanged. Copies
with and without the limit now run in one compiled program, so a clear arm can keep the normal limit while the fog arm gets a
lower one. New `avlab/vsl.py` (the experiment), `avlab/vsl_plot.py`, `tests/test_vsl.py` (3 tests), an optional `panels`
argument for `avlab.fogbank_plot.gif`, `docs/img/vsl.png`, `docs/img/vsl.gif`, `results/vsl/vsl.json`,
`results/daily/2026-12-13/`.
**Why.** On 2026-12-12 a lower limit could only be set for every copy (`avlab.linkmask.set_limit`), so it was a permanent
limit, not a variable one. Fog-activated variable limits exist: on Virginia's I-77 system, crash rates in low visibility fell
to under half the rate before activation, and speeds fell but stayed above the posted limit (VTRC report 19-R6, preliminary).
**How it works.**
```
in xnet.sim.step:  link_v = net["link_v"]
                   if "link_vsl" in net: link_v = where(link_vsl & (beh.vsl > 0), min(link_v, beh.vsl), link_v)
                   desired-speed cap and entry speed read link_v (no other change)
avlab.vsl:  Ff, Fs = fogspeed.masks(oakland)   # 16 links at 56-64 km/h, 158 matched 40 km/h links
            J["link_fog"] = Ff | Fs;  J["link_vsl"] = Ff
            arms in one program, 64 copies each, seed 12, 120 s + 600 s, avlab.crashlog:
              clear (sight 0), bank (sight 40 m), vsl (sight 40 m, vsl 40 km/h)
            lambda_a(R) = k_a(R) / t_a(R);  rate ratios by the exact conditional Poisson test;  Holm over S1, S2
```
Checks on the `xnet/` change: with no key, or the key and vsl 0, or an empty mask, per-copy counters, positions and speeds
are identical to the old code (tests). With the key on Ff and vsl 40 km/h the run is bit-identical to `set_limit(J, Ff, 40)`
(test). The per-copy counters of `avlab.speedcheck` (16 copies, 200 steps, seed 0) are identical before and after. Speed: the traced step without the key has the same
4424 operations in the same order as before (one unused input added); the measured pooled median of two interleaved pairs of
5 runs was 2.231 s vs 2.138 s (1.04x, within the 1.05 bar; the programs are the same, so this is timing noise).
**Experiment** (`results/daily/2026-12-13/predictions.md`, written before the run). H1:
$\lambda_\text{vsl}(F_f)/\lambda_\text{bank}(F_f) < 1$, two-sided $p < 0.05$; expected about 0.05, about 70 bank events,
power above 0.95 even for 0.5. Secondary (Holm over 2): S1 $\lambda_\text{vsl}(F_f)/\lambda_\text{clear}(F_f) < 1$
(expected 0.2, power about 0.35, declared underpowered); S2 city-wide $\lambda_\text{vsl}/\lambda_\text{bank} < 1$.
**Result** (`results/vsl/vsl.json`, 592 s wall).

| streets | clear: crashes / veh-h | fog: crashes / veh-h | fog + VSL: crashes / veh-h | test | ratio (95 %) | p |
|---|---|---|---|---|---|---|
| 16 fast links (H1) | 7 / 391 | 61 / 413 | 1 / 439 | VSL / fog | 0.015 (0.0004 to 0.089) | 3.5e-18 |
| 16 fast links (S1) | | | | VSL / clear | 0.13 (0.003 to 0.99) | 0.030, Holm yes |
| whole city (S2) | 30 / 4950 | 78 / 4944 | 33 / 4998 | VSL / fog | 0.42 (0.27 to 0.64) | 1.5e-5, Holm yes |
| 158 fogged 40 km/h links | 10 / 1061 | 4 / 1050 | 14 / 1066 | VSL / fog (not registered) | 3.45 (1.08 to 14.4) | 0.031 |
| rest of the city | 13 / 3498 | 13 / 3481 | 18 / 3493 | VSL / fog (not registered) | 1.38 (0.64 to 3.06) | 0.47 |

Success: H1 meets its bar, and both secondaries reject after Holm. Fog raised crashes on the fast links 8.2x (3.8 to 21.4);
a 40 km/h limit switched on only in the fogged copies removed almost all of them (61 to 1), and the whole city went back to
its clear-day count (33 vs 30). Mean city speed hardly moved: 16.02, 16.04 and 15.98 km/h for clear, fog and fog + VSL.
**Limits.** Drivers obey the limit as they obey any limit (desired speed = limit x 0.9 to 1.2); real compliance with variable
limits is lower. S1 rests on 1 crash against 7. The rise on the fogged 40 km/h links (14 vs 4) was not pre-registered, and
the fog arm's 4 is below its own clear arm's 10, so it is most likely noise in the fog arm. Routes still do not react to limits.
**Next.** Partial compliance (a per-driver share that ignores the limit) and a dose curve over vsl (30 to 56 km/h); a
transition zone (the limit posted on links upstream of the bank only); per-copy limits for the "speed limit x AV share" item.
GIF: `docs/img/vsl.gif`. Figure: `docs/img/vsl.png`.

---

## 2026-12-12 - Per-street speed limits, and speed as the cause of fog crashes

**What changed.** New `avlab.linkmask.set_limit(net, mask, kmh)`: a copy of the network (numpy or jnp) with a new speed limit on
the masked links. The limit caps desired speed on the link and sets the entry speed; routes are not recomputed.
`avlab.fogbank.run(limits=...)` and `avlab.fogbank_plot.gif(limits=...)` apply it to both arms (defaults unchanged). New
`avlab/speedcause.py` (the experiment), `avlab/speedcause_plot.py`, 2 tests in `tests/test_linkmask.py`,
`docs/img/speedcause.png`, `docs/img/speedcause.gif`, `results/speedcause/`, `results/daily/2026-12-12/`. No `xnet/` change.
**Why.** On 2026-12-11 fast links and "a few corridors" were the same streets. Changing only the limit separates them. Fog
speed limits are a real intervention: on Virginia's I-77 fog variable speed limit system, low-visibility crash rates fell to
under half the earlier rate (Virginia Transportation Research Council report 19-R6, preliminary).
**How it works.** Same masks, seed and drivers as 2026-12-11. Let $F_f$ be the 16 links above 45 km/h and $F_s$ the 158
matched 40 km/h links; the fog bank (sight 40 m) covers $F_f \cup F_s$; $k$ crash events, $t$ vehicle-hours.
```
Ff, Fs = fogspeed.masks(oakland)                       # as on 2026-12-11
run raise: J = set_limit(J, Fs, 56 km/h)               # both arms
run lower: J = set_limit(J, Ff, 40 km/h)               # both arms
each run: arms clear and bank, 96 copies each, seed 11, 120 s + 600 s, avlab.crashlog, crashes split by region
RR_run(R) = (k_bank(R)/t_bank(R)) / (k_clear(R)/t_clear(R)); exact conditional Poisson test
S1, S2: ratio of RRs across runs (base = results/fogspeed/fogspeed.json); noncentral hypergeometric test; Holm over 2
```
**Experiment** (`results/daily/2026-12-12/predictions.md`, written before the full runs). H1: $\mathrm{RR}_\text{raise}(F_s) > 1$,
two-sided $p < 0.05$; expected about 4, power at least 0.8 for RR $\ge$ 2.5. Secondary (Holm over 2):
S1 $\mathrm{RR}_\text{raise}(F_s)/\mathrm{RR}_\text{base}(F_s) > 1$ (expected 3, power about 0.65);
S2 $\mathrm{RR}_\text{lower}(F_f)/\mathrm{RR}_\text{base}(F_f) < 1$ (expected 0.2, power about 0.9).
**Result** (`results/speedcause/speedcause.json`).

| streets | limit | clear: crashes / veh-h | bank: crashes / veh-h | fog RR (95 %) | p |
|---|---|---|---|---|---|
| 158 matched links (base, 2026-12-11) | 40 | 12 / 1605 | 15 / 1585 | 1.27 (0.55 to 2.96) | 0.57 |
| same links, raised (H1) | 56 | 81 / 1519 | 268 / 1567 | 3.21 (2.49 to 4.16) | 2.0e-23 |
| 16 fast links (base) | 56-64 | 13 / 596 | 106 / 641 | 7.58 (4.25 to 14.7) | 5.5e-18 |
| same links, lowered | 40 | 2 / 641 | 3 / 651 | 1.48 (0.17 to 17.7) | 1.0 |
| S1: raised / base, 40 km/h links | | | | 2.54 (1.16 to 5.58) | 0.036, Holm no |
| S2: lowered / base, fast links | | | | 0.19 (0.03 to 1.05) | 0.12, Holm no |

Success: H1 meets its bar. Raising the limit from 40 to 56 km/h on streets where fog did nothing measurable made fog triple
their crash rate. Neither secondary passed Holm: S1 missed the 0.025 bar, and S2 had too few crashes, because lowering the
limit on the fast links cut crashes in both arms (clear 13 to 2, bank 106 to 3). Post hoc, same arm across runs: the lower limit
cut the fog-bank crash rate on the fast links to 0.028x (0.006 to 0.084), and the raised limit multiplied the clear-day rate
on the matched links 7.1x (3.9 to 14.4). City mean speed moved little (bank arms 15.74, 15.85 and 15.80 km/h for raise, lower, base).
**Limits.** The limit applies in both arms, so this is a permanent limit, not a variable one switched on by fog (all copies in
one program share `J["link_v"]`). Routes do not respond to the new limits. The raised links also crash more when clear, so the
rate ratio understates the absolute fog cost.
**Next.** A per-copy limit (a default-off `xnet/` field) for a true fog-triggered variable limit; the lowered-limit
comparison with enough copies to test S2 (about 4x); the absolute fog excess $\lambda_\text{bank} - \lambda_\text{clear}$ as the outcome.
GIF: `docs/img/speedcause.gif`. Figure: `docs/img/speedcause.png`.

---

## 2026-12-11 - Link masks by rule, and fog on fast streets

**What changed.** New `avlab/linkmask.py`: link masks chosen by rule (`pool` by speed limit, `sample` random links up to a
length, `matched` a disjoint set with k times another set's length, `describe`). Any mask goes into the jnp network as
`J["link_fog"]` or `J["link_patch"]`. `avlab.fogbank.run` takes `mask=` and `avlab.fogbank_plot.gif` takes `mask=` and a
title (defaults unchanged). New `avlab/fogspeed.py` (the experiment, with an exact interaction test), `avlab/fogspeed_plot.py`,
`tests/test_linkmask.py` (4 tests), `docs/img/fogspeed.png`, `docs/img/fogspeed.gif`, `results/fogspeed/fogspeed.json`,
`results/daily/2026-12-11/` (search and predictions). No `xnet/` change.
**Why.** Yesterday's speed split was post hoc. Field data agree in direction: at fog-prone sites in Virginia observed speeds
were above the safe speed for the sight distance in every low-visibility condition, often by more than 20 mph (Virginia
Transportation Research Council report 17-R4).
**How it works.** Let $F_f$ be every link with a limit above 45 km/h, $F_s$ a random set of 40 km/h links with 11 times
$F_f$'s length, $k$ crash events and $t$ vehicle-hours.
```
Ff = linkmask.pool(oakland, 45, inf)                         # 16 links, 56 and 64 km/h, 1676 m
Fs = linkmask.matched(oakland, Ff, pool(0, 45), seed 1, k=11) # 158 links at 40 km/h, 18425 m
J["link_fog"] = Ff | Fs; arms clear (sight 0) and bank (sight 40 m), 96 copies each, seed 11, 120 s + 600 s, avlab.crashlog
RR(R) = (k_bank(R)/t_bank(R)) / (k_clear(R)/t_clear(R)); exact conditional Poisson test
RRR = RR(Ff) / RR(Fs); test: Fisher's noncentral hypergeometric on [[kb_f, kc_f], [kb_s, kc_s]] at the exposure odds ratio
```
**Experiment** (`results/daily/2026-12-11/predictions.md`, written before the run; the 2026-12-10 clear arm, re-split by
today's regions, was seen). H1: $\mathrm{RR}(F_f) > 1$, two-sided $p < 0.05$; expected 3, about 13 clear crashes on $F_f$,
power about 0.93. Secondary (Holm over 2): S1 $\mathrm{RRR} > 1$ (power about 0.7); S2 RR > 1 on the 10 fast links that
were not fogged on 2026-12-10.
**Result** (`results/fogspeed/fogspeed.json`).

| streets | clear: crashes / veh-h | bank: crashes / veh-h | RR (95 %) | p |
|---|---|---|---|---|
| 56-64 km/h, fogged (H1) | 13 / 596 | 106 / 641 | 7.58 (4.25 to 14.7) | 5.5e-18 |
| 10 fast links new to the bank (S2) | 5 / 234 | 48 / 258 | 8.72 (3.49 to 28.1) | 3.0e-9, Holm yes |
| 40 km/h, fogged | 12 / 1605 | 15 / 1585 | 1.27 (0.55 to 2.96) | 0.57 |
| 40 km/h, clear | 15 / 5250 | 21 / 5295 | 1.39 (0.68 to 2.89) | 0.41 |
| interaction, fast / 40 km/h (S1) | | | 5.84 (2.29 to 14.9) | 3.2e-4, Holm yes |

Success: H1 meets its bar and both secondaries reject after Holm. Fog at 40 m sight raised the crash rate on fast links
7.6-fold and changed nothing measurable on 40 km/h links, and the effect holds on fast links outside yesterday's bank. On
fogged streets the bank arm had 97 pedestrian strikes against 11 clear; mean speed 15.80 vs 16.01 km/h.
**Limits.** Oakland has only 16 fast links, on few corridors (link 448 on Fifth Avenue alone had 32 bank crashes), so "fast"
and "these corridors" are not separated. The interaction interval is a Woolf interval with a 0.5 correction, not exact.
**Next.** Fog on fast links with `fog_adapt` (does adaptation remove the 7.6x?); a city with more fast links (Boston,
Chicago) to separate speed from corridor; a 56 km/h limit on a set of 40 km/h links to test speed as the cause.
GIF: `docs/img/fogspeed.gif` (copy 191 replayed from 20 s before a crash on a fogged fast link; same key in a clear city,
no crash). Figure: `docs/img/fogspeed.png`.

---

## 2026-12-10 - Fog banks: fog on some streets only

**What changed.** `Behaviour.sight` now reads an optional link mask: put `J["link_fog"]` (any boolean mask over links,
for example from `xnet.sim.patch_links`) in the jnp network and only drivers on masked links have limited sight; a car in a
junction box reads its approach link. Without the key the code path is unchanged (a Python-level `if`, as for
`link_patch`). New `avlab/fogbank.py` (two-arm run with the crash log, inside / outside split, Holm, a post hoc split by
speed limit), `avlab/fogbank_plot.py`, `tests/test_fogbank.py` (4 tests), `docs/img/fogbank.png`, `docs/img/fogbank.gif`,
`results/fogbank/fogbank.json`, `results/daily/2026-12-10/` (search and predictions).
**Why.** Fog was uniform over the whole city, which real fog rarely is: it can cover a road with little warning
(AAA Foundation, *Hidden Highways*, 2014), and a Florida study cited in SWOV's fog fact sheet found the effect of fog on crash
risk largest near freeway ramps and in the leftmost lane, so where fog lies matters as much as how thick it is. Backlog item 3 listed "fog per street" as open.
**How it works.** Let $F$ be the set of fogged links and $\ell(i)$ the reference link of vehicle $i$. A human driver's gap is
$$g_i' = \begin{cases} \infty & \text{sight} > 0,\ \ell(i) \in F,\ g_i > \text{sight} \\ g_i & \text{otherwise}\end{cases}$$
and `fog_adapt` is applied under the same condition. With every link in $F$ the result is bit-identical to uniform fog, with
none it is bit-identical to clear weather (tests). Without `link_fog` per-copy counters for a fixed seed are identical, and
200 steps of 16 Oakland copies take 0.997x as long (pooled median of 2 interleaved pairs of 5 runs, 2.019 s vs 2.026 s).
```
mask = patch_links(oakland, share 0.5, seed 0)            # 292 of 622 links, 49.8 % of length
arms = clear (sight 0) and bank (sight 40 m on mask), 96 copies each, one compiled program, seed 10
run 120 s warm-up + 600 s with avlab.crashlog; events = vehicles in the same copy and step within a 25 m chain
for arm, region in {clear, bank} x {F, C}: k = events on links of region, t = vehicle-hours on links of region
RR(region) = (k_bank/t_bank) / (k_clear/t_clear); exact conditional Poisson test
```
**Experiment** (`results/daily/2026-12-10/predictions.md`, written before the run). H1: $\mathrm{RR}(F) > 1$, two-sided
$p < 0.05$; expected 2.5, about 22 clear-arm crashes on $F$, power above 0.9. Secondary (Holm over 2): S1 spill-over
$\mathrm{RR}(C)$ not significant, between 0.7 and 1.5; S2 whole city significant.
**Result** (`results/fogbank/fogbank.json`; a second full run reproduced every count and every event).

| streets | clear: crashes / veh-h | bank: crashes / veh-h | RR (95 %) | p |
|---|---|---|---|---|
| fogged ($F$, H1) | 29 / 4144 | 59 / 4150 | 2.03 (1.28 to 3.29) | 0.0018 |
| clear ($C$, S1) | 22 / 3322 | 18 / 3347 | 0.81 (0.41 to 1.59) | 0.53 |
| whole city (S2) | 51 / 7466 | 77 / 7497 | 1.50 (1.04 to 2.19) | 0.027, Holm no |
| post hoc: fogged, limit 56 to 64 km/h (6 links) | 9 / 361 | 45 / 389 | 4.64 (2.24 to 10.8) | 1.8e-6 |
| post hoc: fogged, limit 40 km/h (286 links) | 20 / 3783 | 14 / 3762 | 0.70 (0.33 to 1.47) | 0.39 |

Success: H1 meets its bar, S1 held, and S2 missed the Holm bar ($p = 0.027 > 0.025$). The fog-bank excess is pedestrian
strikes (46 against 10 on fogged streets), and almost all of it sits on one fogged stretch of Fifth Avenue: 39 of the 59 bank
crashes on fogged streets were on links 447, 448 and 452, against 3 in the clear arm. The post hoc split explains why. At 40 m
of sight the speed that stops within sight is 34 to 43 km/h, so on 40 km/h streets fog changed nothing measurable, while on the
56 to 64 km/h links drivers met a crosswalk in use too late to stop. Mean speed did not change (15.98 vs 15.97 km/h).
**Limits.** One random mask, which happens to fog 6 of the city's 16 fast links. The speed split was chosen after seeing the
hotspot, so it needs its own pre-registered test. Sight depends on the driver's own link: a driver on a clear link sees into
the bank unhindered.
**Next.** Pre-register the speed result: fog only the fast links vs only an equal length of 40 km/h links (two masks, one
run). Re-read the 2026-12-08 uniform-fog excess by link speed with the crash log. Fog banks with `fog_adapt` and a half-AV city.
GIF: `docs/img/fogbank.gif` (copy 102 of the run replayed from 20 s before a crash at the Fifth Avenue crossing; same key in
a clear city, no crash). Figure: `docs/img/fogbank.png`.

---

## 2026-12-09 - Drivers who slow down in fog (`Behaviour.fog_adapt`)

**What changed.** New default-off field `Behaviour.fog_adapt` in `xnet/sim.py` (two lines after the sight hide: a human
driver's desired speed moves toward the speed that stops within sight). New `avlab/fogadapt.py` (four-arm run and tests),
`avlab/fogadapt_plot.py`, `tests/test_fogadapt.py` (4 tests), `docs/img/fogadapt.png`, `docs/img/fogadapt.gif`,
`results/fogadapt/fogadapt.json`, `results/daily/2026-12-09/` (search and predictions).
**Why.** Yesterday's fog drivers kept their speed, so the fog curve was an upper bound. Simulator studies find that drivers
in fog slow down, but not enough to stop for obstacles they cannot see yet (Brooks et al. 2011, Accid. Anal. Prev. 43, 698).
**How it works.** Let $s$ be the sight distance, $b$ the driver's comfortable braking (1.5 to 2.5 m/s$^2$) and $v_0$ the
desired speed. The speed that stops within sight after a 1 s reaction solves $v \cdot 1\,\mathrm{s} + v^2/2b = s$:
$$v_{sd} = b\left(\sqrt{1 + 2s/b} - 1\right), \qquad v_0' = v_0 - c\,\max(v_0 - v_{sd}, 0),$$
with $c$ = `fog_adapt` $\in [0, 1]$. At $s = 40$ m, $v_{sd}$ is 34 to 43 km/h; the Oakland limit is 40 km/h. AVs are not
affected. The field is read only when `sight` > 0. With $c = 0$ per-copy counters for a fixed seed are identical, and 200
steps of 16 Oakland copies take 1.008x as long (pooled median of 2 interleaved pairs of 5 runs; the pairs gave 1.09 and 0.98).
```
arms = clear (sight 0), fog (40 m, c 0), half (40 m, c 0.5), full (40 m, c 1); 48 copies each, one compiled program
Oakland, all-human calibrated drivers, seed 9, 120 s warm-up, 600 s measured; k = crashes, t = vehicle-hours
RR(a, b) = (k_a/t_a) / (k_b/t_b); test: k_a ~ Binomial(k_a + k_b, t_a/(t_a + t_b)) under RR = 1
```
**Experiment** (`results/daily/2026-12-09/predictions.md`, written before the run; a 4-copy probe on seed 5 was seen).
H1: $\mathrm{RR}(\text{full}, \text{fog}) < 1$, two-sided $p < 0.05$; expected 0.4, power above 0.95 with about 66 fog
crashes. Secondary (Holm over 3): half vs fog significant; full vs clear not significant; full vs fog per vehicle-km
significant. The pre-registration first gave $v_{sd}$ as 22 to 29 km/h (an arithmetic slip); it was corrected to 34 to 43 km/h
after launch and before any result was seen.
**Result** (`results/fogadapt/fogadapt.json`).

| arm | crashes | pedestrian | vehicle-h | per 1000 veh-h | mean speed | RR vs fog (95 %) | p |
|---|---|---|---|---|---|---|---|
| clear | 21 | 10 | 3729 | 5.6 | 15.7 km/h | | |
| fog, c = 0 | 61 | 46 | 3743 | 16.3 | 15.6 km/h | 1 | |
| fog, c = 0.5 | 13 | 3 | 3777 | 3.4 | 15.7 km/h | 0.21 (0.11 to 0.39) | 7.4e-9 (Holm yes) |
| fog, c = 1 | 11 | 1 | 3813 | 2.9 | 15.2 km/h | 0.18 (0.08 to 0.34) | 7.0e-10 (H1) |

Success: H1 meets its bar, and all three secondary predictions held (full vs clear 0.51, 0.22 to 1.11, p 0.077, not
significant; per vehicle-km 0.18, 0.09 to 0.35). The fog excess replicated on a new seed (2.89 vs clear, 1.74 to 5.00).
Adaptation removes the pedestrian strikes (46 to 1) at a 2.9 % cost in mean speed, and half adaptation does about as well
at no measurable cost. A likely reason for the small speed cost, not tested here: the cap binds only at free speed, where a
crosswalk in use appears late, while much vehicle time is spent queuing below it.
**Limits.** One city with one speed limit (40 km/h), so $v_{sd}$ is close to the limit and the cut is small; the cap does not
stop drivers who are already too fast for an unseen pedestrian about to step out. Full adaptation fell below clear (0.51,
not significant): in clear weather the same drivers may be fast for crosswalks, which this test cannot separate.
**Next.** Fog at a 20 to 30 m sight, where $v_{sd}$ falls well below the limit and the speed cost should be real; a
compliance distribution (each driver a random $c$, Brooks et al.: most drivers under-adapt); fog banks per street.
GIF: `docs/img/fogadapt.gif` (20 m sight, same seed, c = 0 vs c = 1; 4 crashes city-wide in the clip against 0). Figure: `docs/img/fogadapt.png`.

---

## 2026-12-08 - Fog for human drivers: a sight distance in the simulator

**What changed.** New default-off field `Behaviour.sight` in `xnet/sim.py` (one line in the human driver's gap: a target
farther than `sight` metres is replaced by "nothing ahead"). New `avlab/fog.py` (the dose run, exact conditional Poisson test,
Holm), `avlab/fog_plot.py`, `tests/test_fog.py` (4 tests), `docs/img/fog.png`, `docs/img/fog.gif`, `results/fog/fog.json`,
`results/daily/2026-12-08/` (search and predictions).
**Why.** Visibility was the open half of backlog item 3: only the AV could be blinded. Fog crashes are mostly rear-end and
head-on (Abdel-Aty et al.), and in simulator studies drivers in fog either keep within sight of the car ahead at short headways
or fall back out of sight (Broughton, Switzer and Scott 2007, Accid. Anal. Prev. 39).
**How it works.** Let $g$ be the gap a human driver brakes for: the nearest of the leader, a stop line or red signal, a
crosswalk in use and a parked van. With sight $s > 0$,
$$g' = \begin{cases} g & g \le s \\ \infty & g > s \end{cases}$$
and the driver follows the IDM with $g'$ (free-road acceleration when $g' = \infty$). Hiding is monotone, so hiding the nearest
target equals hiding each target. Desired speed is unchanged. AVs are not affected. With $s = 0$ the code takes the old value:
per-copy counters for a fixed seed are identical, and 200 steps of 16 Oakland copies take 1.023x as long (pooled median of
3 interleaved pairs of 5 runs; a first version that hid each target separately cost 1.087x and was replaced).
```
for s in (clear, 120, 80, 60, 40, 30, 25, 20 m): copies(s) = 48 if s in (clear, 40) else 16
    run all copies in one compiled program (Oakland, all-human calibrated drivers, seed 8, 120 s warm-up, 600 s measured)
    k(s) = crashes, t(s) = vehicle-hours
RR(s) = (k(s)/t(s)) / (k(clear)/t(clear)); test: k(s) ~ Binomial(k(s)+k(clear), t(s)/(t(s)+t(clear))) under RR = 1
```
**Experiment** (`results/daily/2026-12-08/predictions.md`, written before the run; a 4-copy probe on another seed was seen).
H1: at 40 m, $\mathrm{RR} > 1$ with two-sided $p < 0.05$; 48 copies per arm give about 13 crashes in the clear arm, power
about 0.8 at RR = 3. Secondary (Holm over the 6 other levels): significant at 30, 25, 20 m, not at 120, 80 m, a guess of not at
60 m. Descriptive: speed falls under 5 % at 40 m; rear-end is the most common added type at 40 m.
**Result.**

| sight | copies | crashes | vehicle-h | per 1000 veh-h | RR vs clear (95 %) | p | Holm |
|---|---|---|---|---|---|---|---|
| clear | 48 | 20 | 3722 | 5.4 | | | |
| 120 m | 16 | 6 | 1242 | 4.8 | 0.90 (0.30 to 2.32) | 1.0 | no |
| 80 m | 16 | 8 | 1251 | 6.4 | 1.19 (0.45 to 2.82) | 0.67 | no |
| 60 m | 16 | 10 | 1238 | 8.1 | 1.50 (0.63 to 3.36) | 0.29 | no |
| 40 m | 48 | 66 | 3730 | 17.7 | 3.29 (1.97 to 5.73) | 6.7e-7 | (H1) |
| 30 m | 16 | 58 | 1246 | 46.5 | 8.66 (5.13 to 15.2) | 1e-19 | yes |
| 25 m | 16 | 229 | 1265 | 181 | 33.7 (21.3 to 56.2) | 2e-110 | yes |
| 20 m | 16 | 956 | 1290 | 741 | 138 (88.8 to 227) | < 1e-300 | yes |

Success: H1 meets its bar, and every secondary prediction on the rate ratios held. Mean speed at 40 m is 15.7 against
15.9 km/h (1.3 % lower). The type prediction failed: at 40 m the added crashes are pedestrian strikes (43 against 6 clear),
while rear-ends did not rise (6 against 8); rear-ends dominate only at 20 m (439 of 956, with 465 pedestrian).
**Limits.** Drivers do not slow for fog, so the curve is an upper bound for drivers who keep their speed; cross traffic at
junctions and pedestrians about to step out are still seen at any distance; one city, one seed per level.
**Next.** Speed adaptation in fog; why pedestrians carry the 40 m excess; a half-AV city in fog.
GIF: `docs/img/fog.gif` (one copy at 20 m, zoomed on the busiest signal; 4 crashes city-wide in the 40 s clip, 0 with clear sight on the same seed). Figure: `docs/img/fog.png`.

---

## 2026-12-07 - A barrier shield layer in the lane falsifier (`avlab.shieldstack`)

**What changed.** `avlab.falsify.simulate` and `_sim` take an optional `shield="cbf"` (default None, results unchanged). The shield caps the AV's acceleration with `xnet.sim.cbf_bound` read on the true gap and leader speed, whatever the perception stack shows the policy. `simulate` also returns the distance travelled (`dist`). New `avlab/shieldstack.py` (paired grid, exact McNemar test, exact bounds), `avlab/shieldstack_plot.py`, `tests/test_shieldstack.py` (3 tests, one pins the shield-off counts recorded before the change), `docs/img/shieldstack.png`, `docs/img/shieldstack.gif`, `results/shieldstack/shieldstack.json`, `results/daily/2026-12-07/` (search, predictions). `xnet/` is untouched.
**Why.** The city simulator's AVs run behind an envelope, but the lane falsifier tested only the perception stack alone. Prior art: control barrier function filters recover delay-free safety when the delay is modelled or the filter is conservative ([Integral CBFs with input delay, arXiv 2603.24566](https://arxiv.org/pdf/2603.24566); [Connected cruise control with CBFs, arXiv 2309.00074](https://arxiv.org/pdf/2309.00074)). A search found no study that puts perception latency inside the filter's inputs; here the filter reads the truth, so it is an upper bound on what a barrier can do.

**How it works.**
```
a_policy = idm(perceive(truth, delay, reflex))            # unchanged
if shield == "cbf":
    a = min(a_policy, cbf_bound(true gap, v, true leader speed, leader accel = 0))   # h = g - d0 - tau v - (v^2 - vl^2)/2b
grid: the same N = 131,072 scenarios in every cell (delay 1, 2, 3 s x reflex 0, 10 m x shield off, on)
test: exact McNemar on the paired failure flags; exact bounds on counts; distance ratio by bootstrap over scenarios
```
**Experiment** (`results/daily/2026-12-07/predictions.md`, written after an 8192-scenario probe that showed 0 shielded failures).
H1: at 2.0 s delay and no reflex the shielded rate is below 0.1 % and below the unshielded rate (McNemar p < 0.05). H2: the shield adds no failures in any of 6 cells. H3 (speed cost): distance ratio shielded / unshielded, among scenarios where the unshielded AV does not fail, has a 95 % interval inside 0.95 to 1.00. Power: about 14,000 unshielded failures expected at 2.0 s, so power is near 1.
**Result.**

| delay, reflex | no shield | barrier shield | shield-only failures | distance ratio (95 %) |
|---|---|---|---|---|
| 1.0 s, 0 m | 3,339 (2.55 %) | 0 | 0 | 1.015 (1.014 to 1.015) |
| 2.0 s, 0 m | 14,602 (11.14 %) | 2 (0.0015 %, 95 % 0.0002 to 0.0055 %) | 0 | 1.007 (1.007 to 1.008) |
| 3.0 s, 0 m | 33,618 (25.65 %) | 3 | 0 | 0.992 (0.992 to 0.993) |
| 1.0 s, 10 m | 96 | 0 | 0 | 1.002 |
| 2.0 s, 10 m | 529 | 0 | 0 | 0.994 |
| 3.0 s, 10 m | 854 | 0 | 0 | 0.988 |

H1 met (McNemar p below 1e-300 in the 2.0 s cell; the shielded rate is 0.0015 %). H2 met: no shield-only failure in 6 of 6 cells. H3 not met as written: ratios are 0.988 to 1.015 and exceed 1 in three cells, so the speed cost is at most 1.2 % and in some cells the shield is faster. I did not test why; the likely reason is that the comparison set still contains unavoidable crashes that the shield turns into stops that continue. The experiment is successful on H1.
**Limits.** The shield reads the truth, so this is the best case for a barrier; a shield fed the delayed view is the open question. One lane family, one reference driver, no delay on the reference. The five shielded failures (2 at 2 s, 3 at 3 s) were not inspected.
**Next.** Feed the shield the delayed (and predicted) view and find the delay where it stops being enough; inspect the 5 shielded failures; give the reference driver the same delay.
GIF: `docs/img/shieldstack.gif`. Figure: `docs/img/shieldstack.png`.

---

## 2026-12-06 - Latency budget at a finer control step, and the reflex dose curve (`avlab.latfine`)

**What changed.** New `avlab/latfine.py` (a `step(dt)` context manager that sets the DT constants of the lane falsifier for the length of a block, a shared-scenario grid, exact nesting tests), `avlab/latfine_plot.py`, `tests/test_latfine.py` (4 tests), `docs/img/latfine.png`, `docs/img/latfine.gif`, `results/latfine/latfine.json`, `results/daily/2026-12-06/` (search and predictions). `xnet/` and the default 0.2 s behaviour of `avlab.falsify` are untouched.
**Why.** Yesterday's onset (0.56 s) was blamed on the 0.2 s step rounding the delay. This tests that directly. Prior art: a search found no study that sweeps the simulation step at fixed latency; closed-loop AV sims convert a latency into a whole number of frames (n = int(t/dt) - 1 in one CARLA framework), which is the same rounding.

**How it works.**
```
with step(dt):                      # F.DT, latency.DT, tracker.DT := dt (restored after)
    for delay, range in grid:       # one shared draw of N = 65,536 scenarios in [0,1]^7
        fail[delay, range, i] = AV hits a hazard the reference driver avoids     (avlab.falsify.simulate)
onset(dt) = delay where the no-reflex rate crosses 0.1 %, bootstrap 95 % over scenarios (avlab.latbudget)
dose: delay 1.5 s, range 0..16 m by 2, at dt 0.2 and 0.05; nesting: share of larger-range failures that are not failures at the smaller range
```
**Experiment** (`results/daily/2026-12-06/predictions.md`, written before the run; a quick probe at N = 8192 had been seen).
H1: onset(0.2) > onset(0.1) > onset(0.05) with non-overlapping 95 % intervals for 0.2 and 0.05. H2: rate falls monotonically with range and is under 0.1 % at <= 12 m at both steps. H3 (Holm over 8 pairs): for every consecutive range pair, under 10 % of the larger-range failures are new.
**Result.**

| control step | onset delay (no reflex) | 95 % |
|---|---|---|
| 0.2 s | 0.559 s | 0.548 to 0.570 |
| 0.1 s | 0.531 s | 0.516 to 0.546 |
| 0.05 s | 0.513 s | 0.496 to 0.527 |

H1 supported: the ordering holds and the 0.2 s and 0.05 s intervals do not overlap. The step moves the onset by 0.05 s, so part of yesterday's number was the grid; the onset is still well below the 0.75 s reference reaction at every step, so the 0.60-0.90 s bar fails for a real reason as well. The curve is not step-invariant elsewhere: at 0.6 s the rate is 0.168 % (0.2 s step) versus 0.229 % (0.05 s) and at 0.75 s 0.882 % versus 0.731 %, so the step changes the answer in either direction at a fixed delay. H2 supported: at a 1.5 s delay the rate falls 8.02, 6.16, 3.85, 2.25, 1.00, 0.26, 0.012, 0, 0 % for 0, 2, ..., 16 m (0.2 s step), the 0.05 s curve is within 0.26 points everywhere, and both cross 0.1 % between 10 m and 12 m (first grid range under it: 12 m). H3 not supported as pre-registered: 5 of 8 pairs reject (the new-failure share is 2.2 % for 0 to 2 m, 0.3 % for 2 to 4 m, 0.1 % to 0.2 % for the next two, 0 % for 8 to 10 m), but the 10 to 12 m pair has 8 failures and the last two pairs have 0, so they cannot be tested. The reflex is not a strict subset-maker: 90 scenarios fail at 2 m that did not fail at 0 m.
**Limits.** One scenario family; the reference is not delayed; N = 65,536 gives the 0.1 % level only about 65 events; the GIF shows a marginal case (min gap -0.18 m at 0.2 s versus +0.04 m at 0.05 s), not a typical one.
**Next.** Extrapolate the onset in dt (0.513 at 0.05 s, the differences shrink: 0.028 then 0.018); give the reference a delay so the comparison is like for like; add the envelope as a stack.
GIF: `docs/img/latfine.gif`. Figure: `docs/img/latfine.png`.

---

## 2026-12-05 - Latency budget of the lane falsifier (`avlab.latbudget`)

**What changed.** New `avlab/latbudget.py` (failure rate of the lane falsifier over perception delay x reflex range on one shared set of N = 131,072 scenarios, a bootstrap onset delay, exact tests), `avlab/latbudget_plot.py`, `tests/test_latbudget.py` (3 tests), `docs/img/latbudget.png`, `docs/img/latbudget.gif`, `results/latbudget/latbudget.json`, `results/daily/2026-12-05/`. `xnet/` is untouched.
**Why.** A failure map of one stack says little about how failures depend on the stack. Pairing every stack on the same scenarios turns the map into a budget: how old may the view be (cf. latency-aware planning, [arXiv 2004.06801](https://arxiv.org/abs/2004.06801) for failure ranking on shared scenarios).

**How it works.**
```
theta_1..N ~ U[0,1]^7 (one draw, shared by every cell)
for range in {0,5,10} m, delay in {0.5 ... 2.0} s:  fail[range, delay, i] = AV hits an avoidable hazard in scenario i
onset(range) = delay where the rate crosses 0.1 % (linear between grid points); 95 % interval from 400 resamples of the scenarios
```
**Experiment** (`results/daily/2026-12-05/predictions.md`, written before the run). H1: with no reflex the onset delay's 95 % interval lies in [0.60, 0.90] s (the reference reaction time is 0.75 s). Secondary, Holm over 2: the 10 m reflex's failures are a subset of the no-reflex failures (share > 0.9); range 10 m fails less than range 5 m.
**Result.**

| delay [s] | no reflex | 5 m reflex | 10 m reflex |
|---|---|---|---|
| 0.5 | 0.007 % | 0.005 % | 0.001 % |
| 0.6 | 0.170 % | 0.122 % | 0.007 % |
| 0.7 | 0.170 % | 0.122 % | 0.007 % |
| 0.75 | 0.900 % | 0.475 % | 0.027 % |
| 0.8 | 0.900 % | 0.475 % | 0.027 % |
| 0.9 | 0.900 % | 0.475 % | 0.027 % |
| 1.0 | 2.484 % | 1.090 % | 0.074 % |
| 1.25 | 4.549 % | 1.868 % | 0.127 % |
| 1.5 | 8.028 % | 3.049 % | 0.256 % |
| 2.0 | 10.997 % | 3.666 % | 0.425 % |

H1 failed: the no-reflex onset is 0.56 s (95 % 0.55 to 0.57), below the bar. The simulator rounds the delay to whole 0.2 s steps, so cells at 0.6 and 0.7 s are the same stack (3 steps), as are 0.75, 0.8 and 0.9 s (4 steps); the onset is where the 0.1 % line cuts the 2-step to 3-step jump, so the interpolated value is a property of the grid, and failures first appear at a 0.6 s view, before the reference's 0.75 s reaction. Secondary, both rejected after Holm: 557 of 557 scenarios that fail with the 10 m reflex at 2.0 s also fail without it (p 3e-26); 4248 scenarios fail with 5 m but not 10 m, and 0 the other way.
**Limits.** One scenario family (a leader brakes, a car cuts in); the reference is not delayed; onset depends on the 0.1 % level.
**Next.** Rerun with a finer step (needs a `DT` change in the falsifier) to see whether the onset moves to 0.75 s; add the envelope as a stack.
GIF: `docs/img/latbudget.gif`. Figure: `docs/img/latbudget.png`.

---

## 2026-12-04 - Failure map and cluster-guided falsification (`avlab.failmap`)

**What changed.** New `avlab/failmap.py` (uniform Monte Carlo map of the lane falsifier, numpy k-means, `mode_search`), `avlab/failmap_plot.py`,
`tests/test_failmap.py` (4 tests), `docs/img/failmap.png`, `docs/img/failmap.gif`, `results/failmap/failmap.json`, `results/daily/2026-12-04/`. `xnet/` is untouched.
**Why.** Optimisation-based falsifiers converge on one failure mode (see [DiFS, arXiv 2406.14761](https://arxiv.org/abs/2406.14761); adaptive importance sampling for
failure ranking, [arXiv 2004.06801](https://arxiv.org/abs/2004.06801)); a map gives ground truth to judge them against.

**How it works.**
```
map:    draw N = 262144 thetas ~ U[0,1]^7; simulate; p = failures / N (Wilson 95 %); k-means (k by silhouette) on the failures
search: n0 = 256 uniform draws; repeat 3 times:
          cluster the failures found so far (k <= 3); give cluster j weight 1/(1 + size_j);
          draw 256 thetas: cluster ~ weights, theta ~ N(centre, max(1.5 std, 0.04)^2) clipped; 10 % uniform instead
```
**Experiment** (`results/daily/2026-12-04/predictions.md`, written before the run). H1: `mode_search` finds more avoidable failures per 1024 simulations
than restart CEM (30 paired seeds, two-sided Wilcoxon, p < 0.05, expected ratio 2 to 5). Secondary, Holm over 2: distinct failures; ground-truth mode coverage.

**Result** (`results/failmap/failmap.json`). H1 met.

| arm | total failures | median per seed | ratio to restart CEM (95 %) | p |
|---|---|---|---|---|
| random | 116 | 4 | | |
| restart CEM | 284 | 6 | 1 | |
| cluster-guided | 6522 | 205 | 22.9 (16.3 to 34.4) | 3.8e-6 |

Distinct failures (radius 0.15): median 39 against 6 (Holm p 1.7e-5). Mode coverage: 0.17 against 0.07 (Holm p 0.26, not significant). The uniform map found 1008 failures in 262,144 scenarios, 0.38 % (0.36 to 0.41 %); the failure rate rises with speed (1.76 % in the top fifth of the range, 0 below 60 %), time gap and cut-in speed difference.
The ratio is far above the predicted 2 to 5 because the failure region is one broad blob (k = 1): sampling around known failures mostly lands in it.
**Limits.** The map has a single mode, so coverage cannot test mode spreading and yield measures exploitation only. Two of 30 seeds found 0 and 2 failures (the first 256 uniform draws found none or one), so the search needs a lucky start. One AV and one scenario family.
**Next.** A map of a second AV stack (envelope on, or the 1.0 s latency) where modes are more than one; use the map to compare searches by volume estimate (importance weights) rather than yield; seed the search from the map's modes on the city level.

---

## 2026-12-03 - Failure probability estimator (`avlab.pfail`), experiment failed

**What changed.** New `avlab/pfail.py` (cross-entropy importance sampling and plain Monte Carlo for the failure probability $p$ of the
`avlab.falsify` scenario family), `avlab/pfail_plot.py`, `tests/test_pfail.py`, an `ablate` argument on `falsify.simulate`
("cut" removes the cut-in car, "brake" removes the leader's braking; default `None` is unchanged), `docs/img/pfail.png`, `docs/img/pfail.gif`.
`xnet/` is untouched.
**Why.** `falsify` finds failing scenarios but does not say how often they occur. Rare-event estimation by cross-entropy importance sampling is
standard (Rubinstein and Kroese, the cross-entropy method; used for AV safety by Zhao et al., [arXiv 1707.04680](https://arxiv.org/abs/1707.04680)).

**How it works.** Let $\theta \in [0,1]^7$ be a scenario and $q$ a proposal density (10-30 % uniform plus a product of Betas).
```
q0 = uniform
for stage 1..S: draw n from q; score with smooth_score; elite = lowest rho*n; weight 1/q;
                refit each Beta by weighted moments; blend with alpha
draw n_f from the final q;  p_hat = mean( 1[fail(theta)] / q(theta) )   (unbiased)
```
Plain Monte Carlo: $\hat p = k/1024$. Truth: 1022 failures in 262144 uniform draws, $p = 0.00390$.
**Experiment** (`results/daily/2026-12-03/predictions.md`). H1: at 1024 simulations the importance estimator has a smaller mean squared error
than Monte Carlo; 60 paired repeats, two-sided Wilcoxon, p < 0.05. Secondary (Holm, m=2): bias within 15 %, interval coverage at least 90 %.

**Result** (`results/falsify/pfail.json`). H1 failed, in the wrong direction.

| estimator | relative sd of $\hat p$ | MSE ratio MC / estimator (95 %) |
|---|---|---|
| Monte Carlo | 0.56 | 1 |
| CE importance, as pre-registered | 1.40 | 0.16 (0.07 to 0.44), Wilcoxon p 2.4e-5 |
| CE importance, tuned on other seeds (not tested) | 0.87 | 0.41 |

Importance sampling was about 6 times noisier. The median final draw held 1 failure (tuned: 1.5), so most estimates rest on one or zero hits. Secondary:
bias +5 % (SE 18 %, p 0.77) holds, coverage of the 95 % interval was 62 % (bar 90 %) and fails.
The likely cause, not tested: the smooth score ranks near-avoidable scenarios first, and those are not the scenarios that fail.
**Limits.** One scenario family and one AV. A probe showed all 85 failures in 16384 draws need both hazards (leader braking and the cut-in), so ablation gives a single failure mode.
**Next.** Subset simulation (multilevel splitting) on the plain score; an elite defined by the failure indicator once a failure is found (restart CE from found failures).

## 2026-12-02 - Falsification search with restarts (`avlab.falsify.cem2`)

**What changed.** `avlab/falsify.py` gained `cem2` (R independent CEM restarts, optional smooth score), `experiment2`, `summarise2` and a
`--v2` flag; new `avlab/falsify2_plot.py`, `docs/img/falsify2.png`, one test in `tests/test_falsify.py`. `xnet/` is untouched.
**Why.** The 2026-11-30 search collapsed in 7 of 30 runs. Restarts are the standard cure for a search that locks onto one mode
(multi-start / mixture CEM, see the CEM falsification survey [arXiv 2005.02979](https://arxiv.org/abs/2005.02979)).

**How it works.**
```
for r in 1..R:  mu, sd = 0.5, 0.3
    for g in 1..G: draw n thetas ~ N(mu, sd^2) clipped to [0,1]; score s(theta)
                   elite = n*0.1 lowest; (mu, sd) <- 0.3 (mu, sd) + 0.7 (mean, std of elite), sd >= 0.02
smooth s = min AV gap if avoidable else 50 - ref_min_gap      (plain s = 50 if unavoidable)
arms (1024 simulations each): random; smooth only (R=1, n=128, G=8); restarts only (R=4, n=64, G=4); both
```
**Experiment** (`results/daily/2026-12-02/predictions.md`, written before the run). H1: restarts + smooth find more avoidable
failures than random, 30 paired seeds, two-sided Wilcoxon, p < 0.05. Secondary, Holm over 2: restarts only, smooth only.

**Result** (`results/falsify/falsify2.json`). H1 met.

| arm | total failures | median per seed | ratio to random (95 %) | Wilcoxon p | seeds with a failure |
|---|---|---|---|---|---|
| random | 116 | 4 | 1 | | 29 |
| restarts + smooth | 284 | 6 | 2.44 (1.50 to 3.64) | 0.024 | 27 |
| restarts only | 284 | 6 | 2.44 (1.50 to 3.64) | 0.024 (Holm 0.048) | 27 |
| smooth only | 890 | 2 | 7.64 (2.94 to 13.98) | 0.68 (Holm 0.68) | 22 |

Restarts roughly double the per-seed yield, and the clean-sensor AV still gives 0 failures. The smooth score is inert: with it
the counts equal the plain-score search seed for seed (890 failures), because the elite are avoidable scenarios in either case.
The "restarts + smooth" and "restarts only" rows are identical for the same reason.
**Limits.** One scenario family and one AV; the restart split (4x64x4) was not tuned; the gain is 2x, and 27 of 30 seeds
still find something, so random is also fine at this budget.
**Next.** A failure classifier or a mixture that spreads restarts across modes; falsify the latency stack with the envelope on;
distinct-mode counts (the median distinct count is 6, same as failures).

## 2026-12-01 - plateau-free score and restarts for the falsification search

**What changed.** `avlab/falsify.py` gains `smooth_score` (adds `smooth` to `simulate` output), `cem_restarts` (R restarts of G generations, later restarts start away from earlier ones) and `--restarts` (the 40-seed comparison). New `avlab/falsify_restarts_plot.py`, 2 tests in `tests/test_falsify.py`. `xnet/` is untouched.

**Why.** Plain CEM stalled on 2026-11-30 (see Next 32). The score gave every unavoidable scenario 50, so the search had no slope there; restarts follow the standard remedy for premature convergence of CEM.

**How it works.** Score for the AV minimum gap $g$ and the reference minimum gap $g_{ref}$: $s = \min(g,100) - \min(g_{ref},100)$ if $g_{ref} > 0$, else $20 - g_{ref}$. Lowest wins. Each restart starts from $N(0.5, 0.3^2)$; from restart 2 on, generation 1 keeps the 128 of 512 draws farthest from earlier restarts' final means. Budget 1024 runs in every arm.

**Experiment.** H1 (written before the run, `results/daily/2026-12-01/predictions.md`): restarts (R=4, G=2) find more distinct avoidable failures per seed than plain CEM, 40 paired seeds, two-sided Wilcoxon p < 0.05. Three secondary tests, Holm corrected.

**Result.**

| arm | median distinct | mean distinct | seeds with a failure (of 40) |
|---|---|---|---|
| plain CEM | 1 | 22.8 | 26 |
| smooth score, one run | 2 | 3.0 | 34 |
| restarts | 3 | 3.7 | 38 |
| uniform random | 4 | 4.0 | 40 |

H1 failed: median paired difference +2 (95% 0.5 to 2), Wilcoxon p = 0.29. The mean for plain CEM is pulled up by 7 seeds that found 60 to 200 distinct points in one region. Secondary, Holm: seeds with a failure, restarts vs plain 38 vs 26 (13 vs 1 discordant), p = 0.0055; restarts vs random p = 1.0; smooth score alone vs plain p = 1.0. The clean-sensor AV had 0 failures in 40 seeds. Restarts fix the stalls but no search beat uniform random here. Figure `docs/img/falsify_restarts.png`, GIF `docs/img/falsify_restarts.gif`, data `results/falsify/falsify_restarts.json`.

**Limits.** Failures are about 0.4% of the cube, so 1024 random runs already cover it; a search can only win where failures are rarer or the space larger. The R=4, G=2 setting was picked on a 10-seed probe.

**Next.** Falsify a harder system (the latency stack with the envelope) where random finds nothing; a failure classifier as the score.

---

## 2026-11-30 - a falsification search with an avoidability reference

**What changed.** New `avlab/falsify.py`: a straight-lane scenario with 7 parameters (start speed, time gap, leader braking
and its onset, cut-in gap, speed and time), run for 1024 scenarios at once in one jitted scan, with the AV seeing the scene
through `avlab.reflex`. A reference driver labels each crash avoidable or not, and a cross-entropy search (CEM) looks for
avoidable crashes. New `avlab/falsify_plot.py` (replay GIF, figure) and `tests/test_falsify.py` (5 tests). `xnet/` is untouched.

**Why.** Backlog item 7 asked for a scenario generator. Falsification by optimisation, and CEM in particular, is a standard
way to find simulated failures ([Corso et al., survey, arXiv 2005.02979](https://arxiv.org/abs/2005.02979)). A crash only
counts against the AV when a competent driver would have avoided it, the idea behind the driver models of UN R157 Annex 3,
whose limits are studied by [Olleja, Markkula and Bärgman (arXiv 2406.09493)](https://arxiv.org/abs/2406.09493).

**How it works.** With $\theta \in [0,1]^7$ the scenario, $g_{AV}(t)$ the AV's gap and $g_{ref}(t)$ the reference's gap:

```
reference: start from the AV's state at a hazard time t_h (leader brake onset, cut-in);
           keep speed for 0.75 s; then brake at 7.6 m/s^2 until no faster than the car in front.
           With two hazards, run it from each; avoidable = both keep g_ref > 0 from their hazard on.
fail(θ)  = (min_t g_AV <= 0) and avoidable(θ)
score(θ) = min_t g_AV  if avoidable else 50 m
CEM:  mu, sd = 0.5, 0.3;  8 generations of 128 draws θ ~ N(mu, sd²) clipped to the cube;
      elite = 13 lowest scores;  (mu, sd) <- 0.3 (mu, sd) + 0.7 (mean, std of elite), sd >= 0.02
random: 1024 uniform draws (same number of simulations)
```

**Experiment** (pre-registered in `results/daily/2026-11-30/predictions.md`). AV under test: careful IDM behind a 2.0 s
delayed view with prediction and a 10 m reflex. H1: CEM finds more avoidable failures than random sampling per 1024
simulations; 30 paired seeds; two-sided Wilcoxon signed-rank, bar $p < 0.05$. Probes before the run: 155 vs 12 on one seed.
Secondary (Holm over 2): distinct failures (unit-cube distance at least 0.15); seeds with any failure. Sanity: CEM on a
clean-sensor AV should find 0.

**Result.** H1 failed.

| per 1024 simulations, 30 seeds | CEM | random |
|---|---|---|
| avoidable failures, median per seed | 2 | 4 |
| avoidable failures, total | 890 | 116 |
| seeds with at least one failure | 22 | 29 |
| clean-sensor AV, failures per seed | 0 in all 30 | |

Wilcoxon $p = 0.68$. The pooled ratio is 7.6 (seed bootstrap 95 % 2.9 to 14.0), carried by 7 runs that locked onto the
failure region and found 35 to 248 each; in 8 runs CEM found none. Secondary: distinct failures $p = 0.68$; seeds with a
failure favour random, raw $p = 0.039$, Holm $p = 0.078$. Post hoc (`results/falsify/posthoc.json`, not pre-registered):
smoothing 0.3, 256 x 4, and elite 20 % gave medians 2.5, 2.5 and 3 (Holm-corrected $p \ge 0.24$). Every one of the 116
failures random sampling found starts at 12.3 m/s or faster with leader braking of at least 2.6 m/s²: the delay-plus-reflex
AV fails when a hard-braking leader is beyond the 10 m reflex at speed.

![falsify](img/falsify.png)  GIF: [docs/img/falsify_replay.gif](img/falsify_replay.gif)

**Limits.** The score gives no slope inside the 50 m "unavoidable" plateau or across safe near-misses, so CEM collapses onto
whatever near-miss it meets first. The reference is a simple reaction-time model; R157's fuzzy safety model may label
differently. One lane, one policy.

**Next.** CEM with restarts or a mixture; a smoother score; falsify learned policies and the envelope.

---

## 2026-11-29 - a track hold for the reflex sensor

**What changed.** New `avlab/reflexhold.py`: the faulty 10 m reflex of `avlab.reflexfault` with a track hold. After a reflex
reading, a miss no longer drops the reflex at once; the last reading is coasted at constant velocity for up to `hold_s`.
New: `avlab/reflexholdbench.py` (cells and tests), `avlab/reflexhold_plot.py` (scripted-outage GIF, figure),
`tests/test_reflexhold.py` (3 tests: `hold_s = 0` equals `avlab.reflexfault` step for step with misses and noise on; a held
track closes at $(v - v_\ell)\,\Delta t$ per step through a 1 s outage; the track expires after `hold_s`). `xnet/` is untouched.

**Why.** On 2026-11-28 bursty reflex misses cost 3.6 times the crashes of a perfect reflex. Trackers keep an unassigned track
alive by prediction alone for a few frames ("coasting"), and detector failures that persist in time need such memory
([arXiv 1907.11306](https://arxiv.org/abs/1907.11306); radar recovery of missed tracks, [arXiv 2604.13571](https://arxiv.org/abs/2604.13571)).

**How it works.** Per AV row and per 0.2 s step, with true gap $g$, own speed $v$, leader speed $v_\ell$, and the same random
draws as `avlab.reflexfault`:

```
obs_lr      = latency.perceive(obs_true)                     # 2.0 s delayed view, constant-velocity prediction
miss_t, g_r = as avlab.reflexfault                           # Markov misses, noisy reflex range
det   = true leader and g <= 10 and not miss_t
track : if det: (g_h, v_h, age) = (g_r, v_l, 0)
        elif age < hold_s / 0.2: g_h -= (v - v_h) * 0.2; age += 1     # coast
        else, or if g_h > 10: no track
use   = (det or track) and (obs_lr shows no leader or g_h < shown gap)
shown = (g_h, v_h) where use, else obs_lr's leader
```

**Experiment** (pre-registered in `results/daily/2026-11-29/predictions.md`). Setup of 2026-11-27/28 (Oakland, keys 43000+i,
half AVs, friction 1.0, envelope off, IDM, 120 s warm-up, 600 s), reflex misses 15 % of steps in bursts of mean 1.0 s; the saved
cell `fb` (no hold) is the reference. H1: with a 1.0 s hold, $\mathrm{RR} = \lambda_\text{h10} / \lambda_\text{fb} < 1$, exact
conditional Poisson test, two-sided $p < 0.05$, expected RR about 0.35. Power: 32 copies for `h10`, about 0.93 at RR 0.35.
Secondary (Holm, $m = 2$): S1 `h10` vs perfect reflex (expected near 1); S2 a 0.4 s hold vs `fb` (expected about 0.6).

**Result** (`results/reflexhold/reflexhold.json`).

| cell | AV crashes / AV-hours | per AV-hour (95 %) | AV speed (km/h) | hard brakes / AV-h |
|---|---|---|---|---|
| 2.0 s delay, no reflex (saved) | 272 / 576.7 | 0.472 (0.417-0.531) | 13.67 | 22.9 |
| + perfect 10 m reflex (saved) | 7 / 587.1 | 0.012 (0.005-0.025) | 14.13 | 26.9 |
| + reflex, 15 % misses in 1 s bursts (saved) | 25 / 586.2 | 0.043 (0.028-0.063) | 14.10 | 27.1 |
| + 0.4 s hold | 29 / 586.7 | 0.049 (0.033-0.071) | 14.10 | 26.9 |
| + 1.0 s hold (32 copies) | 46 / 1161.8 | 0.040 (0.029-0.053) | 14.15 | 26.5 |

| test | RR (95 %) | p |
|---|---|---|
| **H1: 1.0 s hold / no hold** | **0.93 (0.56-1.58)** | **0.80** |
| S1: 1.0 s hold / perfect reflex | 3.32 (1.49-8.72) | Holm 0.0023 |
| S2: 0.4 s hold / no hold | 1.16 (0.66-2.06) | Holm 0.68 |

**Not successful**: H1 missed its bar. The hold left the bursty-miss crash rate where it was, and still 3.3 times the perfect
reflex (S1). It cost nothing either: speed and hard brakes are unchanged. Post hoc, the scripted cut-in (figure, right) shows why
the prediction was wrong. A hold needs one reading to coast. If the outage begins on the step the cut-in enters reflex range, the
AV makes contact with or without a hold; if it begins one reading later, the 1.0 s hold keeps a 7.1 m margin where no hold
makes contact. A burst is already running on 15 % of entries, while a new burst starts on a given step only with probability
$q = 0.15 / (5 \cdot 0.85) = 0.035$, so the case the hold can fix (a reading, then a burst on the next step: $0.85 \cdot 0.035 = 0.03$) is about 5 times rarer than the case it cannot (arithmetic, not a
measured split of the crashes).

**Limits.** The mechanism is from a scripted lane and the Markov arithmetic, not from labelled crashes in the city runs. The
`h10` cell has twice the copies of the reference, on keys 43000-43031; one random stream.

**Next.** Label each city crash by whether the reflex had a reading of that leader before the burst (extend `avlab.latencyattr`);
a second, independent reflex (two sensors with separate burst chains); a reflex with longer range so a burst at entry still
leaves time for a reading.

Figures: `docs/img/reflexhold_cutin.gif`, `docs/img/reflexhold.png`. Results: `results/reflexhold/*.json`.

---

## 2026-11-28 - a reflex sensor that misses and misreads

**What changed.** New `avlab/reflexfault.py`: the 10 m zero-delay reflex of `avlab.reflex` with bursty missed detections
(the Markov chain of `avlab.tracker`) and relative range noise, fused with the same 2.0 s delayed view. New:
`avlab/reflexfaultbench.py` (cells and tests), `avlab/reflexfault_plot.py` (scripted-outage GIF, figure),
`tests/test_reflexfault.py` (3 tests: no faults equals `avlab.reflex` step for step; a reflex that is always blind equals the
delayed view; the stationary miss share is 0.15 and the reading spread is about $0.2\,g$). `xnet/` and `avlab.reflex` are untouched.

**Why.** On 2026-11-27 a perfect 10 m reflex removed 97.5 % of long-delay crashes. Real short-range sensors drop out and
misread, and fault-injection studies of fusion stacks find that single-sensor faults cause safety violations
([arXiv 2504.13420](https://arxiv.org/abs/2504.13420)); stale inputs to a fusion model degrade it sharply
([arXiv 2506.05780](https://arxiv.org/abs/2506.05780)). We needed to know whether the reflex result survives a faulty reflex.

**How it works.** Per AV row and per 0.2 s step, with true gap $g$, leader speed $v_\ell$ and delayed view $(\hat g, \hat v_\ell)$:

```
obs_lr, mem_lr = latency.perceive(obs_true, mem_lr)      # 2.0 s delay, constant-velocity prediction
miss_t = Markov chain: P(miss | miss before) = 1 - 1/L, P(miss | none before) = q,  L = burst_s / 0.2,
         q = p_miss / (L (1 - p_miss))
g_r    = g * (1 + sigma * z), z ~ N(0, 1)                # reflex reading
use    = true leader and g <= 10 and not miss_t and (obs_lr shows no leader or g_r < g_hat)
leader columns = simulator formulas for (g_r, v_l) where use, else obs_lr's
```

**Experiment** (pre-registered in `results/daily/2026-11-28/predictions.md`). Setup and keys of 2026-11-27 (Oakland, 16 copies,
keys 43000+i, half AVs, friction 1.0, envelope off, IDM, 120 s warm-up, 600 s), so the saved perfect-reflex cell `rf10` is the
reference. $\lambda$ = AV crashes per AV-hour. H1: with 15 % reflex misses in bursts of mean 1.0 s,
$\mathrm{RR} = \lambda_\text{fb} / \lambda_\text{rf10} > 1$, exact conditional Poisson test, two-sided $p < 0.05$, expected RR about 3.
Power: the fixed reference arm has 7 crashes, so power was about 0.7 at RR 3 (0.8 at RR 3.5), stated before the run.
Secondary (Holm, $m = 3$): S1 independent misses vs perfect (expected about 1); S2 range noise $\sigma = 0.2$ vs perfect
(expected about 1); S3 bursty reflex vs no reflex (expected about 0.08).

**Result** (`results/reflexfault/reflexfault.json`).

| cell | AV crashes / AV-hours | per AV-hour (95 %) | AV speed (km/h) |
|---|---|---|---|
| clean sensors (saved) | 5 / 582.4 | 0.009 (0.003-0.020) | 14.44 |
| 2.0 s delay, no reflex (saved) | 272 / 576.7 | 0.472 (0.417-0.531) | 13.67 |
| + perfect 10 m reflex (saved) | 7 / 587.1 | 0.012 (0.005-0.025) | 14.13 |
| + reflex, 15 % independent misses | 9 / 586.9 | 0.015 (0.007-0.029) | 14.17 |
| + reflex, 15 % misses in 1 s bursts | 25 / 586.2 | 0.043 (0.028-0.063) | 14.10 |
| + reflex, 20 % range noise | 14 / 585.0 | 0.024 (0.013-0.040) | 14.15 |

| test | RR (95 %) | p |
|---|---|---|
| **H1: bursty misses / perfect** | **3.58 (1.50-9.79)** | **0.0013** |
| S1: independent misses / perfect | 1.29 (0.43-4.06) | Holm 0.63 |
| S2: range noise / perfect | 2.01 (0.76-5.88) | Holm 0.27 |
| S3: bursty misses / no reflex | 0.090 (0.057-0.136) | Holm 4e-54 |

**Successful**: H1 met its bar and the no-fault test reproduces `avlab.reflex` exactly. Misses at the same 15 % share cost
little when they are independent and 3.6 times the crashes when they come in 1 s bursts, because a single missed step is
bridged at the next 0.2 s step while a burst leaves the AV on the delayed view through a cut-in. The bursty reflex still cuts
the no-reflex crash rate by 91 % (S3). In the scripted cut-in (GIF) the AV still stops with a 2.9 m margin after 1.0 s of blindness and
makes contact once the reflex is blind for 1.6 s or more.

**Limits.** One random stream and a reference arm of 7 crashes, so S1 and S2 cannot rule out ratios up to 4-6. The range noise is
independent per step; a biased (always long) reading was not tested. The reflex still covers only the same-lane leader.

**Next.** A range bias (systematic over-reading) instead of zero-mean noise; a hold on the reflex reading (`avlab.tracker`-style)
to bridge bursts; burst length as a dose curve (0.4, 1.0, 1.6, 2.0 s) on more streams.

Figures: `docs/img/reflexfault_cutin.gif`, `docs/img/reflexfault.png`. Results: `results/reflexfault/*.json`.

---

## 2026-11-27 - a zero-delay short-range sensor fused with a delayed view

**What changed.** New `avlab/reflex.py`: a second, short-range sensor for the AV's leader with no delay, fused with the delayed
long-range view of `avlab.latency`. The fused view keeps the smaller of the two gaps. New: `avlab/reflexbench.py` (cells and
tests), `avlab/reflex_plot.py` (cut-in GIF, figure), `tests/test_reflex.py` (3 tests: range 0 equals `avlab.latency`, a cut-in
inside the range is seen at once, a farther true leader is ignored). `xnet/` is untouched.

**Why.** On 2026-11-26, 38 % of the crashes under a 2.0 s delay came from steps where the delayed view over-estimated the gap,
mostly after cut-ins. Real stacks pair slow long-range perception with fast short-range sensing; latency-aware fusion of a slow
and a fast sensor is standard in tracking ([arXiv 2505.20043](https://arxiv.org/abs/2505.20043)), and collision avoidance needs a
high detection rate to leave reaction time ([arXiv 1807.10573](https://arxiv.org/abs/1807.10573)).

**How it works.** Per AV row and per 0.2 s step, with true leader gap $g$ and speed $v_\ell$, and the delayed, predicted view
$(\hat g, \hat v_\ell)$ from `avlab.latency`:

```
obs_lr, mem = latency.perceive(obs_true, mem)        # 2.0 s delay, constant-velocity prediction
use = true leader exists and g <= R and (obs_lr shows no leader or g < g_hat)
leader columns (8-11, 25, 26) = simulator formulas for (g, v_l) where use, else obs_lr's columns
```

With $R = 0$ the AV sees exactly what `avlab.latency` shows (test, and the full run `rf0` reproduces the saved 272 crashes).

**Experiment** (pre-registered in `results/daily/2026-11-27/predictions.md`). Same setup and keys as 2026-11-22 (Oakland,
16 copies, keys 43000+i, half AVs, friction 1.0, envelope off, IDM, 120 s warm-up, 600 s), so the saved cells `comp2.0` and
`clean` are the comparisons. $\lambda$ = AV crashes per AV-hour. H1: with $R = 10$ m, $\mathrm{RR} = \lambda_{R=10} / \lambda_\text{no reflex} < 1$,
exact conditional Poisson test, two-sided $p < 0.05$; expected RR about 0.4. Power: the reference arm has 272 crashes; RR 0.5
needs about 33 per arm. Secondary (Holm, $m = 2$): S1 $R = 20$ vs $R = 10$ below 1; S2 $R = 10$ vs clean sensors above 1.

**Result** (`results/reflex/reflex.json`).

| cell | AV crashes / AV-hours | per AV-hour (95 %) | AV speed (km/h) |
|---|---|---|---|
| clean sensors (saved) | 5 / 582.4 | 0.009 (0.003-0.020) | 14.44 |
| 2.0 s delay, no reflex (saved; `rf0` identical) | 272 / 576.7 | 0.472 (0.417-0.531) | 13.67 |
| + 5 m reflex (added after the pre-registered runs) | 45 / 585.1 | 0.077 (0.056-0.103) | 14.12 |
| + 10 m reflex | 7 / 587.1 | 0.012 (0.005-0.025) | 14.13 |
| + 20 m reflex | 0 / 586.7 | 0 (0-0.006) | 14.14 |

| test | RR (95 %) | p |
|---|---|---|
| **H1: 10 m reflex / no reflex** | **0.025 (0.010-0.053)** | **2.5e-72** |
| S1: 20 m / 10 m | 0 (0-0.69) | Holm 0.031 |
| S2: 10 m / clean | 1.39 (0.38-5.55) | Holm 0.77 |

**Successful**: H1 met its bar, `rf0` reproduces the saved cell exactly, and the tests pass. A 10 m reflex removed 97.5 % of the
long-delay crashes, and AVs drove faster than without it, likely because fewer wrecks block the road. S2 was predicted wrong:
with 10 m of reflex the AV is not distinguishable from one with clean sensors, though 12 crashes in the two arms cannot rule
out a ratio up to 5.5. The 5 m cell (45 crashes) shows that the benefit grows steeply with range.

**Limits.** The reflex sensor is perfect inside its range (no noise, no misses) and covers only the same-lane leader. One random
stream. The 2.0 s delay applies to the leader only, not to signals or pedestrians.

**Next.** A noisy, missing reflex sensor (combine with `avlab.sensornoise` / `avlab.tracker`); the smallest range that matches
clean sensors at 1.0 and 1.4 s delays (a range-delay map); the reflex for pedestrians and junction conflicts.

Figures: `docs/img/reflex_cutin.gif`, `docs/img/reflex.png`. Results: `results/reflex/*.json`.

---

## 2026-11-27 (third run) - cross-comparable failure logs in 10 AV tool formats

**What changed.** New `avlab/failurelog.py` (simulate a city with a 30 s history ring and cut every crash into an 11 s, 10 Hz
scenario in one schema), `avlab/failure_export.py` (Waymo Open Motion proto JSON and TFRecord, Argoverse 2, ScenarioNet,
GPUDrive, CommonRoad, OpenSCENARIO + OpenDRIVE, CARLA replay, BEV tensors, Parquet), `avlab/failure_dataset.py` (index, rates,
exports, figure, atlas GIF), `tests/test_failurelog.py` (4 tests), [FAILURE_LOGS.md](FAILURE_LOGS.md). `xnet/` is untouched.

**How it works.** The same settings run in every city: 16 copies × 600 s, calibrated humans, 25 % rule-based AVs, dry (friction
1.0) and wet (0.5). Each new wreck is grouped into an event (25 m chain). The event is typed with the simulator's own rules,
including the network's conflict type for junction hits. Its window [−8 s, +3 s] is interpolated to 10 Hz, with tracks within 60 m
and the map within 120 m. Each format crops the window to its own convention.

**Result.** 889 scenarios (260 with an AV) from 21,543 vehicle-hours over 11 city areas. The types match the simulator's counters
to within 21 (15 are uncut edge crashes). Every scenario passes Waymo's protos (strict parse), the official `av2` loaders,
MetaDrive's sanity check, CommonRoad's reader and an XML parse. Dry crash rates differ 7-fold between cities (Chicago Loop 5.9, downtown
Los Angeles 43.1 per 1000 vehicle-hours). Wet roads give 2.74 times the dry rate (95 % 2.36-3.19); after a Holm correction it is
significant in 8 of 11 cities.

**Limits.** City differences come from geometry and inferred control under one US-calibrated behaviour model. GPUDrive,
OpenSCENARIO and CARLA files were not run in those tools.

**Next.** Run the cut with learned AV policies and the perception-fault models (latency, sensor noise) to get policy-specific
failure sets; near misses (time-to-collision under 1 s) as a second event class; load the GPUDrive and OpenSCENARIO exports in
their simulators.

Figures: `docs/img/failures_atlas.gif`, `docs/img/failures_rates.png`.

---

## 2026-11-27 (second run) - learned sim agents, five new cities, a research map

**What changed.** New `dwm/simagents.py`: a next-token behaviour model for every vehicle in a city, run in closed loop inside
the simulator and scored with a WOSAC-style realism metric. New: `dwm/simagents_plot.py` (GIF, figure),
`tests/test_simagents.py` (5 tests). Five more cities from Overture release 2026-11-18.0 in `xnet/cities.py`: San Francisco,
Phoenix, Austin, Los Angeles, Paris (`tests/test_cities.py`, [CITIES.md](CITIES.md)). A cited research map,
[WORLD_MODELS_RESEARCH.md](WORLD_MODELS_RESEARCH.md). `xnet/` simulation code is untouched.

**Why.** Learned traffic simulation now models every agent with next-token prediction ([MotionLM](https://arxiv.org/abs/2309.16534),
[SMART](https://arxiv.org/abs/2405.15677)) and scores it in closed loop ([WOSAC](https://arxiv.org/abs/2305.12032)). av_world has
a calibrated simulator, so it can measure a learned model's realism against a known truth.

**How it works.** With $o$ the 28 observation features of a vehicle and $a$ the acceleration it applied:

```
data    : 8 Oakland copies x 600 s, humans only (seed 11), every 5th step: (o, token(a)), 32 bins on [-8, 3] m/s^2
model   : MLP 28-256-256-32, cross-entropy, 6000 AdamW steps
rollout : every vehicle policy-driven (p_av = 1, envelope off); sample a token (or arg-max) each 0.2 s step
realism : L_f = exp(mean_x log q_f(x)) over held-out real samples x (seed 12), q_f the rollout histogram;
          meta = mean of L_f over speed, acceleration, jerk, gap, headway
```

**Experiment** (pre-registered in `results/daily/2026-11-27/predictions_simagents.md`). Cells on seed 13, 8 copies x 600 s
each. H1: meta(sampled) > meta(IDM rule), difference of per-copy means, bootstrap 95 % interval, permutation p < 0.05.
Secondary (Holm, $m = 2$): S1 sampled > arg-max; S2 rerun of the real drivers > sampled.

**Result** (`results/simagents/realism.json`).

| who drives every vehicle | meta | crashes (per 1000 veh-h) | speed (km/h) |
|---|---|---|---|
| real drivers, rerun | 0.117 | 2 (3.2) | 15.49 |
| IDM rule | 0.113 | 1 (1.5) | 13.07 |
| learned, sampled | 0.104 | 3875 (5712) | 7.25 |
| learned, arg-max | 0.068 | 883 (1375) | 4.67 |
| learned + DAgger (added after the run) | 0.097 | 11 (17.2) | 15.22 |

| test | difference (95 %) | p |
|---|---|---|
| **H1: sampled - IDM** | **-0.0082 (-0.0086 to -0.0079)** | **0.0003** |
| S1: sampled - arg-max | +0.0365 (+0.0350 to +0.0381) | Holm 0.0006 |
| S2: rerun - sampled | +0.0127 (+0.0124 to +0.0131) | Holm 0.0006 |

**Not successful**: H1 went the wrong way. The model predicts held-out steps well (93 % top-1, 0.21 vs 2.17 nats for the
marginal), but in closed loop its errors compound into chain crashes in queues. One DAgger round (states the sampled model
visits, labelled with the rule's action) cut crashes from 3875 to 11 and restored speed, but lowered the meta-metric through
jerk. So the kinematic meta-metric does not see the failure that matters; it needs a collision term.

**Limits.** Policy-driven rows that spawn mid-run get the AV's driver parameters. One random stream per cell. The DAgger cell
was not pre-registered.

**Next.** Add collision and time-to-collision terms to the meta-metric and rescore the saved cells; CAT-K-style closed-loop
fine-tuning; predict 5-step token patches (BehaviorGPT) to cut the jerk.

Figures: `docs/img/simagents_rollout.gif`, `docs/img/simagents.png`, `docs/img/city_{san_francisco,phoenix,austin,los_angeles,paris}.png`.

---

## 2026-11-26 - where long perception-delay crashes come from

**What changed.** New `avlab/latencyattr.py`: it runs the `avlab.latency` AV and, at every 0.2 s step, compares the delayed view
of the leader with the truth. Each AV step goes into one of five states, and the step's AV-seconds and AV crashes are added to that
state. New: `avlab/latencyattr_plot.py` (cut-in GIF, figure), `tests/test_latencyattr.py` (3 tests; per-state crashes equal the
simulator's `av_crash` counter). `xnet/` is untouched and the AV drives exactly as in `avlab.latency.run`.

**Why.** On 2026-11-24 constant-acceleration prediction did not remove the 2.0 s residual, so braking leaders seemed not to be the
cause. Cut-ins with a sensing delay are a known failure of car following ([arXiv 2411.13456](https://arxiv.org/abs/2411.13456));
injected latency raises collision risk in a full stack ([arXiv 2510.07749](https://arxiv.org/abs/2510.07749)). We needed a tool
that says which kind of wrong view precedes the crashes.

**How it works.** With $e = \hat g - g$, the shown gap minus the true gap (m), and TOL = 2 m:

```
for each step, for each alive non-wrecked AV row:
    obs_shown, mem = latency.perceive(obs_true, mem)       # the AV acts on obs_shown
    state = none   if no true leader and none shown
            ok     if true leader shown and |e| <= 2
            new    if true leader, none shown              (leader arrived during the delay)
            over   if true leader shown and e > 2          (gap over-estimated)
            other  otherwise
    seconds[state] += 0.2;  crashes[state] += 1 if the row becomes a wreck in this step
```

$\lambda_s = k_s / t_s$ (AV crashes per AV-hour in state $s$).

**Experiment** (pre-registered in `results/daily/2026-11-26/predictions.md`). Same keys and setup as 2026-11-22 (Oakland, 16 copies,
keys 43000+i, half AVs, friction 1.0, envelope off, IDM, constant-velocity prediction, 120 s warm-up, 600 s). H1: at 2.0 s,
$\lambda_\text{new}/\lambda_\text{ok} > 1$, exact conditional Poisson test, two-sided $p < 0.05$. Secondary (Holm, $m = 3$): S1 the share of
`new` among `new`+`over` crashes differs from 0.5 (expected above 0.5); S2 $\lambda_\text{over}/\lambda_\text{ok} > 1$; S3 H1 at 1.4 s.
Power: ~270 crashes in the cell; 30 per state detect an RR of 3 with power above 0.95.

**Result** (`results/latencyattr/attr.json`). Both cells reproduce the saved 2026-11-22 counts (272 and 73 AV crashes), and the
per-state crashes equal the simulator's counter in every copy.

| state (2.0 s) | share of AV time | AV crashes | per AV-hour (95 %) |
|---|---|---|---|
| none | 41.3 % | 11 | 0.046 |
| ok | 45.9 % | 97 | 0.366 |
| new | 3.5 % | 26 | 1.28 |
| over | 2.7 % | 104 | 6.70 |
| other | 6.6 % | 34 | 0.89 |

| test | estimate (95 %) | p |
|---|---|---|
| **H1: new / ok, 2.0 s** | **RR 3.50 (2.18-5.44)** | **4.8e-7** |
| S1: share new among new+over | 0.20 (0.14-0.28) | Holm 6.1e-12 |
| S2: over / ok, 2.0 s | RR 18.3 (13.7-24.4) | Holm 4.2e-74 |
| S3: new / ok, 1.4 s | RR 3.34 (1.36-7.16) | Holm 0.005 |

**Successful**: H1 met its bar and the tool check holds. The direction of S1 was wrong: an unseen new leader explains only 26 of
272 crashes. The largest share, 104 (38 %), comes from steps where the AV believes the gap is more than 2 m larger than it is,
which is 2.7 % of AV time. A cut-in shows up in this state, not in `new`, because the delayed view still shows the old, farther
leader (GIF). Since constant-acceleration prediction did not help on 2026-11-24, these over-estimates are more likely leader swaps
than braking leaders. This does not prove that: the states do not record whether the shown car is the current leader.
97 crashes (36 %) happen while the view is right within 2 m, likely when it became right too late.

**Limits.** One random stream (the saved one). The state at the crash step only; a crash right after a wrong view counts as `ok`.
The 2 m tolerance is a choice; leader identity is not tracked.

**Next.** Record leader identity in the state (swap vs braking) via `diag=True`; count `ok` crashes that had an `over`/`new`
step in the previous 2 s; a delay-aware guard: when the shown gap jumps down in the delayed stream, assume the jump happened
D steps ago and brake on the predicted gap.

Figures: `docs/img/latencyattr_cutin.gif`, `docs/img/latencyattr.png`. Results: `results/latencyattr/attr.json`, `cv2.0.json`, `cv1.4.json`.

---

## 2026-11-25 - the crash log names the other car in a rear-end

**What changed.** `avlab.crashlog` rows now carry the other party of each crash: `partner` (the slot of the leader for a
rear-end striker, of the striker for the struck car, -2 for a pedestrian strike, -1 otherwise), and that vehicle's AV flag
`p_av`, kind `p_kind`, speed before contact `p_v` and `p_wreck` (it was already a wreck). Two helpers: `pair_rest` pairs the
remaining rows (junction, lane change) post hoc with the nearest crash row of the same copy and step, and `rear_pairs` returns
striker / struck pairs. New: `avlab/rearpartner.py` (experiment), `avlab/rearpartner_plot.py` (figure, GIF), two tests in
`tests/test_crashlog.py`. `xnet/` is untouched; the log still reads `xnet.sim.step(diag=True)` only.

**Why.** Foundations backlog 1 left the other party open, so no one could ask *who hit whom*. In California's AV collision
reports, AVs are most often the car struck from behind ([Favaro et al. 2017, PLOS ONE](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0184952);
[US DOT HASS COE 2024](https://www.transportation.gov/sites/dot.gov/files/2024-10/HASS_COE_Understanding_Safety_Challenges_of_Vehicles_Equipped_with_ADS_Aug2024_rev.pdf)), so that is the first question.

**How it works.** At step $t$, with diag masks `rear` (a striker), `lead` (its leader) and `ped_hit`:

```
struck_by[lead[i]] = i      for every striker i
partner[i] = lead[i] if rear[i] else struck_by[i]       (-1 if none)
partner[i] = -2 if ped_hit[i]
p_av, p_kind, p_v = av, kind, v of partner (state before the step); p_wreck = partner.wreck_t > 0
```

**Experiment** (pre-registered in `results/daily/2026-11-25/predictions.md`). Oakland, 96 copies (3 x 32, stream 51), half AVs
(IDM policy, envelope off), friction 0.4, 120 s warm-up then 600 s. H1: among rear-end pairs with exactly one AV (struck car
not already a wreck), the share $q$ with the AV struck is above 0.5; exact two-sided binomial test, bar $p < 0.05$. Expected
$q \approx 0.8$; power 0.97 at $n = 30$ for $q = 0.8$. Secondary (Holm, $m = 2$): S1 the AV share among cars hit by a human
against the AV share of live vehicles; S2 the human striker's closing speed, AV vs human in front (Mann-Whitney).

**Result** (`results/rearpartner/run.json`). 682 crash rows; all 259 rear-end strikers named a partner; 9 hit a car that was
already a wreck, leaving 250 pairs.

| striker -> struck | pairs |
|---|---|
| human -> human | 199 |
| human -> AV | 17 |
| AV -> human | 17 |
| AV -> AV | 17 |

| test | estimate (95 %) | p |
|---|---|---|
| **H1: AV struck, share of mixed pairs** | **0.50 (0.32-0.68), 17 / 34** | **1.0** |
| S1: AV share among cars a human hit | 0.079 (0.047-0.123), 17 / 216, vs 0.43 of live vehicles | Holm 3e-30 |
| S2: closing speed, human striker (median) | 13.6 km/h with an AV in front vs 7.5 km/h with a human | Holm 1.4e-6 |

**Not successful**: H1 missed its bar. In a mixed pair the AV is the striker as often as the struck car, unlike the field
reports (most AV rear-ends there are humans striking the AV). AVs in front are hit far less than their share of the traffic (S1), but when a human does hit an AV the closing speed is
higher (S2). S1's reference share is a crude snapshot of live vehicles at the end of each batch, not the exposure of being a
leader, so it is indicative only.

**Limits.** No GIF today: `python -m avlab.rearpartner_plot gif` hunted 12 seeds (8 copies x 300 s each) for a human-on-AV
rear-end and found none, which fits their rarity (17 in 96 copy-runs). Friction 0.4 everywhere, one city, the IDM AV policy without the envelope. Junction and lane-change partners come
from distance, not from the step. The field share of AVs struck from behind (about 64-73 % in the studies above) includes many AVs stopped at junctions, where this simulator's queues may
differ.

**Next.** (1) Repeat at friction 1.0 with the envelope on (needs ~10x the copies, or `avlab.rare`). (2) Where do the 17 AV-strikes-
human pairs happen, and do they need the latency/sensor models to appear? (3) Export the partner in `crashlog.quick()`.

---

## 2026-11-24 - constant-acceleration prediction for perception latency

**What changed.** `avlab.latency.Latency` has a new option `accel=True`. With it, the forward prediction of a delayed leader
also uses the leader's last measured acceleration, not only its last speed. New: `avlab/latency_accel_plot.py` (GIF, figure),
two cells `ca1.4` and `ca2.0` in `avlab/latencybench.py`, two tests in `tests/test_latency.py` (the prediction is exact for a
leader braking at a constant rate; `accel=False` keeps the old path). Also new and kept as a null tool: `avlab/sightmemory.py`
(a phantom that remembers the last seen leader speed) with `tests/test_sightmemory.py`. `xnet/` is untouched.

**Why.** On 2026-11-22 constant-velocity prediction cut 1.0 s-delay crashes 53-fold, but at 2.0 s the AV still crashed 55x
as often as with clean sensors. Leaders that brake during the delay are the obvious suspect. Predictor feedback for delayed
car following usually propagates the full model state over the delay ([arXiv 2404.15958](https://arxiv.org/abs/2404.15958),
[arXiv 2603.24566](https://arxiv.org/abs/2603.24566)); sensing delay in cut-ins is studied in
[arXiv 2411.13456](https://arxiv.org/abs/2411.13456).

**How it works.** Per AV row and per 0.2 s step, with delay $D$ steps, delayed gap $g_{t-D}$, delayed leader speeds
$v_{\ell,t-D}$ and $v_{\ell,t-D-1}$, and own speeds $v_j$:

$$a = \mathrm{clip}\!\left(\frac{v_{\ell,t-D} - v_{\ell,t-D-1}}{0.2},\,-9,\,3\right),\qquad u_k = \max(v_{\ell,t-D} + a\,k\,0.2,\;0),\quad k = 0..D-1$$
$$\hat g_t = g_{t-D} - 0.2\sum_{k=0}^{D-1}\left(v_{t-D+k} - u_k\right),\qquad \hat v_{\ell,t} = \max(v_{\ell,t-D} + a\,D\,0.2,\;0)$$

```
a = 0 when step t-D or t-D-1 had no leader, or the ring is fresh
memory adds (v_l of step t-D-1, has_leader of step t-D-1): the observation dropped from the ring last step
```

**Experiment** (pre-registered in `results/daily/2026-11-24/predictions.md`). Same setup and keys as 2026-11-22 (Oakland,
16 copies, keys 43000+i, half AVs, friction 1.0, envelope off, IDM policy, 120 s warm-up then 600 s), so the saved
constant-velocity cells are the comparison. H1: at 2.0 s delay $\mathrm{RR} = \lambda_\text{CA} / \lambda_\text{CV} < 1$,
$\lambda$ = AV crashes per AV-hour; exact conditional Poisson test, two-sided $p < 0.05$. Power: about 270 crashes in the
reference arm; an RR of 0.7 needs about 123 per arm. Expected RR about 0.6. Secondary (Holm, $m = 2$): S1 the same ratio at
1.4 s; S2 CA at 2.0 s vs clean (expected $> 1$).

**Result** (`results/latency/accel.json`).

| cell | AV crashes / AV-hours | per AV-hour (95 %) | AV speed (km/h) | hard brakes |
|---|---|---|---|---|
| clean sensors | 5 / 582.4 | 0.009 (0.003-0.020) | 14.44 | 15080 |
| 1.4 s, constant velocity | 73 / 581.6 | 0.126 (0.098-0.158) | 14.07 | 13521 |
| 1.4 s, constant acceleration | 78 / 583.0 | 0.134 (0.106-0.167) | 14.11 | 15824 |
| 2.0 s, constant velocity | 272 / 576.7 | 0.472 (0.417-0.531) | 13.67 | 13190 |
| 2.0 s, constant acceleration | 236 / 576.9 | 0.409 (0.359-0.465) | 13.90 | 16391 |

| test | RR (95 %) | p |
|---|---|---|
| **H1: CA / CV, 2.0 s** | **0.87 (0.73-1.04)** | **0.11** |
| S1: CA / CV, 1.4 s | 1.07 (0.76-1.49) | Holm 0.74 |
| S2: CA 2.0 s / clean | 47.7 (20.1-148) | Holm 1.5e-63 |

**Not successful**: H1 missed its bar. The point estimate is a 13 % cut at 2.0 s, and the interval allows anything from a 27 %
cut to a 4 % rise; at 1.4 s there is no sign of an effect. Leaders that change speed during the delay are therefore not the
main source of the residual: the expected RR of 0.6 is outside the interval. Acceleration prediction also made the AV
brake hard 24 % more often at 2.0 s (16391 vs 13190), because a single 0.2 s speed difference is a noisy acceleration
estimate. In the scripted lane (GIF), where the leader brakes at a constant 6 m/s^2, it works as intended: the AV keeps 2.55 m
instead of 1.45 m.

**Also tried (null, dropped in the search).** A phantom that remembers the last seen leader speed (`avlab.sightmemory`).
Quick probe at 8 m sight, 2 copies x 80 s: AV speed 7.91 km/h with a stopped phantom and 7.97 km/h even with perfect memory
($b_\text{ph} = 0$). The phantom's speed cost comes from roads with no leader in sight, which memory cannot help.

**Limits.** One random stream; the acceleration estimate uses one difference with no filter; leader changes (a new car
cutting in) produce acceleration spikes that the clip only bounds.

**Next.** Find what the 2.0 s residual is: run `avlab.crashlog` on the CV 2.0 s cell and split crashes by whether the leader
changed (cut-in, junction) during the delay window; a filtered acceleration (mean over 3-5 delayed steps).

Figures: `docs/img/latency_accel_lane.gif`, `docs/img/latency_accel.png`. Results: `results/latency/accel.json`, `ca1.4.json`, `ca2.0.json`.

---

## 2026-11-23 - AV sight distance and a phantom obstacle

**What changed.** AV policies can now have a limited sight distance (fog, night, heavy rain). `avlab/visibility.py` hides the
AV's leader when it is farther than $s$ metres, and can instead show a stopped *phantom* obstacle at distance $s$ whenever no
leader is seen. It plugs into the stateful policy loop of `avlab.tracker.run`. New: `avlab/visibilitybench.py` (experiment),
`avlab/visibility_plot.py` (GIF, figure), `tests/test_visibility.py` (5 tests; one shows unlimited sight reproduces the clean
tracker run). `xnet/` is untouched; human drivers see as before.

**Why.** Planners for automated driving treat the edge of what the sensors can see as a possible obstacle, so that the car can
always stop within the visible range (Orzechowski et al., [arXiv 1807.01262](https://arxiv.org/abs/1807.01262), which covers
both occlusion and sensor range; phantom agents set speed limits in Park et al., [arXiv 2306.07004](https://arxiv.org/abs/2306.07004)).
This is the AV half of backlog item 3.

**How it works.** Per AV row and per 0.2 s step, with sight $s$ (m), true leader gap $g$ (m) and leader speed $v_\ell$ (m/s):

```
seen = has_leader and g <= s
if seen:        show the leader exactly as the simulator gives it
elif phantom:   show a leader at gap s with speed 0; recompute closing speed, needed decel and headway
else:           show "no leader"
```

The IDM policy then follows what it is shown. With the phantom it settles at the speed where IDM's desired gap to a stopped
object equals $s$.

**Experiment** (pre-registered in `results/daily/2026-11-23/predictions.md`). Oakland, 16 copies per cell, keys 44000+i
(new stream), half AVs, friction 1.0, envelope off, IDM policy, 120 s warm-up then 600 s. H1: at $s = 8$ m the phantom
lowers the AV crash rate, $\mathrm{RR} = \lambda_\text{phantom} / \lambda_\text{blind} < 1$, with $\lambda = k / t$ (AV crashes per
AV-hour); exact conditional Poisson test, two-sided $p < 0.05$. Power: the probe implied ~700 blind crashes; an RR of 0.5
needs ~33 per arm. Secondary (Holm, $m = 2$): S1 blind 8 m vs clear (expected $> 1$); S2 phantom 8 m vs clear (expected not
rejected).

**Result.**

| cell | AV crashes / AV-hours | per AV-hour (95 %) | AV speed (km/h) | per 1000 AV-km |
|---|---|---|---|---|
| clear sight | 1 / 585.2 | 0.002 (0.000-0.010) | 14.32 | 0.12 |
| blind, 14 m | 243 / 571.9 | 0.425 (0.373-0.482) | 14.30 | 29.7 |
| blind, 10 m | 630 / 551.3 | 1.14 (1.06-1.24) | 13.95 | 81.9 |
| blind, 8 m | 2064 / 485.8 | 4.25 (4.07-4.44) | 13.57 | 313 |
| blind, 6 m | 3007 / 430.7 | 6.98 (6.73-7.24) | 13.45 | 519 |
| phantom, 14 m | 4 / 680.4 | 0.006 (0.002-0.015) | 9.84 | 0.60 |
| phantom, 8 m | 5 / 721.0 | 0.007 (0.002-0.016) | 7.02 | 0.99 |

| test | RR (95 %) | p |
|---|---|---|
| **H1: phantom / blind, 8 m** | **0.0016 (0.0005-0.0038)** | **< 1e-300** |
| S1: blind 8 m / clear | 2486 (446-98249) | Holm < 1e-300 |
| S2: phantom 8 m / clear | 4.06 (0.45-192) | Holm 0.23 |

**Success**: H1 met its bar, S1 was rejected and S2 was not, as written in advance. An AV blind beyond its sight crashes into
stopped or slower cars it sees too late: even at 14 m it crashes about 250 times as often as with clear sight, and its speed barely
drops (14.30 vs 14.32 km/h), so it does not slow down for fog. The phantom returns the crash rate to the clear-day range, but
it halves the AV's speed at 8 m (7.02 km/h) and cuts it by 31 % at 14 m. In the scripted lane (GIF), the blind AV at 8 m hits a
stopped car at 17 km/h; the phantom AV creeps at about 2 m/s and stops in time.

**Limits.** Only the AV's leader is hidden; signals, stop lines and pedestrians are still seen at any distance, and human
drivers see everything. The envelope is off in every cell. Phantom cells have more AV-hours because slow AVs stay in the city
longer; per AV-km the phantom is still 300x safer than blind at 8 m (0.99 vs 313 per 1000 km) and 8x the clear rate per AV-km, a
comparison of 5 crashes with 1 that is too small to test.

**Next.** A phantom that remembers the last seen leader speed; sight limits for humans in `xnet/` (default off); the envelope
with limited sight.

Figures: `docs/img/visibility_lane.gif`, `docs/img/visibility_bench.png`. Results: `results/visibility/`.

---

## 2026-11-22 - AV perception latency and forward prediction

**What changed.** AV policies can now see their leader late. `avlab/latency.py` keeps a ring of the last
$D = d / 0.2\,\mathrm{s}$ leader observations in the policy memory (carried through `aux`, as in `avlab.tracker`) and shows
the policy the leader from $d$ seconds ago, optionally predicted forward to now. `avlab.tracker.run` now takes any stateful
perception model (`perceive_fn`, `init_fn`), and `avlab.tracker.leader_cols` computes the leader features once for both
modules. New: `avlab/latencybench.py` (experiment), `avlab/latency_plot.py` (GIF, figure), `tests/test_latency.py`
(4 tests; one shows delay 0 reproduces the clean tracker run). `xnet/` is untouched.

**Why.** Perception latency of a few hundred milliseconds already breaks closed-loop lane keeping in simulation
([arXiv 2603.06850](https://arxiv.org/abs/2603.06850)), and delay-compensating car-following controllers predict the state
forward to restore stability ([arXiv 2604.05667](https://arxiv.org/abs/2604.05667)). This closes backlog item 4.

**How it works.** Per AV row and per 0.2 s step, with the ring holding steps $t-D, \dots, t-1$, gap $g$ (m), leader speed
$v_\ell$ and own speed $v$ (m/s):

$$\hat g_t = g_{t-D} - 0.2 \sum_{j=t-D}^{t-1} \left(v_j - v_{\ell,\,t-D}\right) \quad\text{(compensated)}, \qquad \hat g_t = g_{t-D} \quad\text{(raw)}$$

```
show leader exists, gap g_hat, leader speed v_l(t-D); recompute closing speed, needed decel and headway
push (exists, g, v_l, v) of step t; drop step t-D
a fresh ring (new AV, reused slot) is filled with the current observation, which is shown as it is
```

The prediction assumes the leader kept its delayed speed; own speed is known without delay.

**Experiment** (pre-registered in `results/daily/2026-11-22/predictions.md`). Oakland, 16 copies per cell, keys 43000+i,
half AVs, friction 1.0, envelope off, IDM policy, 120 s warm-up then 600 s. H1: at 1.0 s delay, prediction lowers the AV crash
rate, $\mathrm{RR} = \lambda_\text{comp} / \lambda_\text{raw} < 1$; exact conditional Poisson test, two-sided $p < 0.05$.
Power: the probe implied ~900 raw crashes; an RR of 0.8 needs 315 per arm. Secondary (Holm, $m = 2$): S1 raw 1.0 s vs clean;
S2 compensated 2.0 s vs clean (expected: not rejected).

**Result.**

| delay | raw: AV crashes / AV-hours | per AV-hour (95 %) | predicted: AV crashes / AV-hours | per AV-hour (95 %) |
|---|---|---|---|---|
| 0 (clean) | 5 / 582.4 | 0.009 (0.003-0.020) | | |
| 0.6 s | 10 / 582.3 | 0.017 (0.008-0.032) | 7 / 581.2 | 0.012 (0.005-0.025) |
| 1.0 s | 1832 / 490.3 | 3.74 (3.57-3.91) | 41 / 583.2 | 0.070 (0.050-0.095) |
| 1.4 s | 5780 / 207.8 | 27.8 (27.1-28.5) | 73 / 581.6 | 0.126 (0.098-0.158) |
| 2.0 s | 6171 / 172.4 | 35.8 (34.9-36.7) | 272 / 576.7 | 0.472 (0.417-0.531) |

| test | RR (95 %) | p |
|---|---|---|
| H1 predicted / raw, 1.0 s | 0.019 (0.013-0.026) | < 1e-300 |
| S1 raw 1.0 s / clean | 435 (186-1342) | Holm < 1e-300 |
| S2 predicted 2.0 s / clean | 54.9 (23.3-171) | Holm 2e-74 |

H1 holds: prediction cut crashes at a 1.0 s delay 53-fold. **Success.** The raw IDM AV tolerates 0.6 s and fails sharply
between 0.6 and 1.0 s. S2 went against my expectation: prediction does not restore the clean rate, and the residual grows with
delay (0.07, 0.13, 0.47 per AV-hour at 1.0, 1.4, 2.0 s), as expected when leaders change speed during the blind interval.
In the scripted lane (`python -m avlab.latency_plot`) a leader braking at 6 m/s^2 is hit at 19 km/h with a raw 1.4 s delay;
with prediction the AV stops 2.5 m behind, as with clean sensors.

![latency lane](img/latency_lane.gif) ![latency bench](img/latency_bench.png)

**Limits.** The envelope is off in every cell. Only the leader is delayed; signals and the stop line are seen at once.
Crashes remove AVs, so raw cells at 1.4 and 2.0 s have under 40 % of the AV-hours, and the survivors drive faster.

**Next.** (1) Latency with the envelope on. (2) A constant-acceleration prediction, to test whether braking leaders explain
the residual. (3) Delay on every observation feature.

---

## 2026-11-21 - AV perception with memory: bursty misses and a tracker

**What changed.** AV policies can now carry memory from step to step without any change to `xnet/`. `avlab/tracker.py`
returns the policy's new memory as `aux`; `xnet.sim.step` already hands `aux` back in the transition, and the driving loop
`tracker.run` feeds it into the next step. On top of that memory: missed detections that come in runs (a two-state Markov
chain) and a tracker that keeps predicting a lost leader for `hold_s` seconds. New: `avlab/trackerbench.py` (experiment),
`avlab/tracker_plot.py` (GIF, figure, scripted-lane check), `tests/test_tracker.py` (4 tests, one shows the clean model
reproduces a plain IDM run).

**Why.** Real detection failures are correlated in time; perception error models treat "detected" as a hidden Markov state
(Piazzoni et al., [PEM, arXiv 2302.11919](https://arxiv.org/abs/2302.11919)) or a continuous-time Markov chain
([arXiv 2509.12137](https://arxiv.org/abs/2509.12137)). Yesterday's model drew misses independently and named this as its main limit.

**How it works.** Per AV row and per 0.2 s step, with miss state $m_t$, mean burst $L = $ `burst_s` $/ 0.2$ steps and miss share $p$:

$$P(m_t \mid m_{t-1}) = 1 - 1/L, \qquad P(m_t \mid \neg m_{t-1}) = q = \frac{p}{L(1-p)},$$

so the long-run miss share is $q/(q + 1/L) = p$; `burst_s = 0.2` gives independent misses. The tracker:

```
if leader exists and not m_t:  show the true leader; store (g, v_lead); age = 0
elif age < hold_s / 0.2:      g <- g - (v - v_lead) * 0.2; age += 1; show (g, v_lead) as a detected leader
else:                          show "no leader"
memory of rows that are not alive AVs is cleared after every step (a reused slot starts empty)
```

**Experiment** (pre-registered in `results/daily/2026-11-21/predictions.md`). Oakland, 16 copies per cell, keys 43000+i,
half AVs, friction 1.0, envelope off, IDM policy, 120 s warm-up then 600 s. H1: with independent misses ($p = 0.15$) the 1 s
hold lowers the AV crash rate, $\mathrm{RR} = \lambda_\text{hold} / \lambda_\text{none} < 1$; exact conditional Poisson test,
two-sided $p < 0.05$. Power: an RR of 0.8 needs 315 crashes per arm; yesterday's comparable cell had 1603. Secondary (Holm,
$m = 2$): S1 bursty (mean 1 s) vs independent misses at the same share; S2 the 1 s hold under bursty misses.

**Result.**

| cell | AV-hours | AV crashes | per AV-hour (95 %) |
|---|---|---|---|
| clean sensors | 582.4 | 5 | 0.009 (0.003-0.020) |
| independent misses | 532.1 | 1293 | 2.43 |
| independent + 1 s hold | 582.9 | 2 | 0.003 (0.0004-0.012) |
| bursty misses (1 s) | 276.4 | 5336 | 19.3 |
| bursty + 1 s hold | 384.8 | 4159 | 10.8 |
| bursty + 2 s hold (exploratory) | 502.2 | 2179 | 4.34 |

| test | RR (95 %) | p |
|---|---|---|
| H1 hold vs none, independent | 0.0014 (0.0002-0.0051) | < 1e-300 |
| S1 bursty vs independent | 7.95 (7.48-8.45) | Holm < 1e-300 |
| S2 hold vs none, bursty | 0.56 (0.54-0.58) | Holm 8e-175 |

H1 holds: a 1 s hold removed the independent-miss crashes (2 vs 1293), back to the clean rate. **Success.** The same 15 % miss
share is 8x as dangerous when misses come in 1 s runs, and the same tracker then removes only 44 % of the crashes; a 2 s hold
removes 78 %. In the scripted lane (`python -m avlab.tracker_plot --creep`, 40 noise seeds, `results/tracker/creep.json`)
85 % of bursty followers touched the stopped leader by 40 s, 37.5 % with the 1 s hold and none with independent misses; the
mean standing gap at 40 s was -0.06, 1.07 and 1.15 m.

![tracker lane](img/tracker_lane.gif) ![tracker bench](img/tracker_bench.png)

**Limits.** The envelope is off in every cell. Yesterday it absorbed independent misses; bursty misses with the envelope on are untested. Only the leader is
corrupted, and the tracker holds the old leader even when a new car cuts in. Crashes remove AVs, so the bursty cells have
fewer AV-hours.

**Next.** (1) Latency: a ring buffer of the last $d$ leader observations in the same memory. (2) A tracker that does not
creep: hold the last gap at standstill indefinitely (the creep survives because the hold expires). (3) Learned policies
behind bursty misses on AVBench, unaided and with the envelope.

---

## 2026-11-20 (second run) - AV sensor noise and missed detections

**What changed.** A perception error model for AV policies, `avlab/sensornoise.py`. `noisy(policy, SensorModel(...))` wraps any
policy in the simulator's policy slot and corrupts what it sees of its leader: range error, leader-speed error and missed
detections. The safety envelope inside `xnet.sim.step` still sees the truth. New: `avlab/sensorbench.py` (the experiment),
`avlab/sensornoise_plot.py` (GIF, figure, standstill-creep check), `tests/test_sensornoise.py` (5 tests). `xnet/` is untouched.

**Why.** Real AVs plan on detections, not on ground truth. Perception error models inject object-level errors into a simulator
instead of simulating sensors (Piazzoni et al., [PEM, arXiv 2302.11919](https://arxiv.org/abs/2302.11919)). This was backlog item 4.

**How it works.** Per AV and per 0.2 s step, independently, with the noise key `fold_in(step key, 0x5E05)`:

$$\text{detected} = h \wedge (u \ge p_m),\quad g' = g\, e^{\sigma_r \varepsilon_1},\quad v_\ell' = \max(v_\ell + \sigma_v \varepsilon_2, 0),\quad u \sim U(0,1),\ \varepsilon_i \sim N(0,1)$$

where $h$ says a leader exists, $g$ is the gap (m) and $v_\ell$ the leader's speed (m/s). Closing speed, needed deceleration and
time headway are recomputed from $g'$ and $v_\ell'$ with the simulator's formulas. A missed leader looks like no leader.
Levels $(\sigma_r, \sigma_v, p_m)$: mild (0.05, 0.25, 0.02), moderate (0.10, 0.5, 0.05), severe (0.20, 1.0, 0.15).

```
for cell in {envelope off} x {clean, mild, moderate, severe, range only, speed only, missed only} + {envelope on} x {clean, severe}:
    X.SHIELD = "off" or "idm"
    16 Oakland copies, keys 41000+i, half AVs, friction 1.0, AV policy = noisy(IDM, level)
    run 120 s warm-up, then 600 s; save per-copy AV crashes, AV-seconds, envelope cuts
```

**Experiment** (pre-registered in `results/daily/2026-11-20b/predictions.md`). H1: with severe noise, the AV crash rate ratio
$\mathrm{RR} = \lambda_\text{on} / \lambda_\text{off}$ is below 1; exact conditional Poisson test, two-sided $p < 0.05$. Secondary,
Holm with $m = 3$, envelope off, each against clean: severe, missed only, range only. I expected ~63 AV-hours per cell; the runs
had 496-575, so the test had more power than planned.

**Result.**

| cell | AV-hours | AV crashes | per AV-hour (95 %) | vs clean, envelope off |
|---|---|---|---|---|
| off, clean | 575.0 | 4 | 0.007 (0.002-0.018) | 1 |
| off, mild | 573.6 | 4 | 0.007 | 1.00 (0.19-5.38) |
| off, moderate | 570.3 | 92 | 0.161 | 23.2 (8.8-86.9) |
| off, severe | 496.4 | 1842 | 3.71 | 533 (208-1960), Holm p < 1e-300 |
| off, range only | 575.0 | 6 | 0.010 | 1.50 (0.36-7.23), Holm p 0.55 |
| off, speed only | 575.1 | 5 | 0.009 | 1.25 (0.27-6.30) |
| off, missed only | 508.5 | 1603 | 3.15 | 453 (177-1665), Holm p < 1e-300 |
| on, clean | 572.1 | 4 | 0.007 | |
| on, severe | 572.5 | 3 | 0.005 | |

H1 holds: with severe noise the envelope cut the AV crash rate to 0.0014x (95 % 0.0003 to 0.0041; 3 vs 1842 crashes;
$p$ below floating-point resolution). **Success.** Missed detections carry the effect; range and speed error alone do nothing
measurable. With the envelope on, severe noise left crashes and AV speed unchanged (3 vs 4 crashes; 14.67 vs 14.58 km/h) but
the envelope cut the AV's command 19x as often (3.3 % vs 0.17 % of AV time). The crashes are rear-ends (1623 of the typed AV
crashes in the severe cell). The scripted lane (`python -m avlab.sensornoise_plot --creep`, `results/sensor/creep.json`) shows the
mechanism: at standstill a too-short perceived gap cannot push a car back because speed is clipped at 0, while a missed leader
or a too-long gap moves it forward, so the standing gap ratchets down: 2.06 m at 16 s to 0.64 m at 40 s (severe, mean of 40
noise seeds; clean holds 2.50 m), with contact in 2 of 40 seeds.

![sensor noise lane](img/sensornoise_lane.gif) ![sensor noise bench](img/sensornoise_bench.png)

**Limits.** Errors are independent per step; real misses come in runs (tracks drop for seconds), which this model understates,
and a tracker would smooth them away. Only the leader is corrupted; stop lines, signals and junction gaps are exact. The IDM policy
has no filtering; a policy with memory would behave differently.

**Next.** (1) Correlated misses (a two-state Markov dropout) and latency; both need a per-AV state, which the policy slot does not
carry. (2) A tracker baseline: hold the last detection for $k$ steps; does it remove the creep? (3) Run AVBench's learned
policies behind the severe model, unaided.

---

## 2026-11-20 - Timed Elastic Band as an AV planning rule

**What changed.** A new AV planner, `avlab/teb.py`: a one-dimensional Timed Elastic Band that runs in the simulator's policy slot
with the same 28 features as the IDM baseline. `teb_policy` plans every row; `teb_policy_masked` plans only the AV rows (up to 256 per
copy). New: `avlab/tebbench.py` (experiments), `avlab/teb_plot.py`, `tests/test_teb.py` (3 tests). `xnet/` is untouched.

**Why.** TEB (Rösmann et al.: [ROBOTIK 2012](https://jake-ketchum.squarespace.com/s/06309484.pdf),
[ECMR 2013](https://rst.etit.tu-dortmund.de/storages/rst-etit/r/Global/Paper/Roesmann/2013_Roesmann_ECMR.PDF),
[ROS teb_local_planner](https://index.ros.org/p/teb_local_planner)) is a widely used local planner that optimises poses *and* the time
between them, so it can trade travel time against comfort and obstacle limits. The question: does it plan better than IDM here?

**How it works.** Band: $N = 8$ intervals with mean speeds $v_i \ge 0$ and durations $\Delta T_i \in [0.1, 1.5]$ s; positions
$s_i = \sum_{j \le i} v_j \Delta T_j$, accelerations from consecutive $v_i$. Cost (sum of squared residuals, as in g2o):

$$J = \sum \Delta T_i^2 + 0.5 (s_N - D)^2 + 20 \sum [v_i - v_0]_+^2 + 10 \sum ([a_i - 1.5]_+^2 + [-a_i - 3]_+^2)
 + 60 \sum [s_i + 2.5 + 1.2 v_i - x_\text{lead}(t_i)]_+^2 + 60 \sum [s_i - (g_\text{stop} - 1)]_+^2 + 5 v_N^2 + 0.5 \sum (a_i - a_{i-1})^2$$

where $D$ is the stop target minus 1 m (or $v_0 \cdot 4$ s), the leader moves at constant speed, and the stop terms apply only with an
active stop target.

```
teb_policy(obs):
    f = speeds, desired speed (junction cap included), leader gap and speed, stop-target gap   # same features as careful_idm
    z = IDM rollout over 4 s                                  # warm start
    repeat 10: Levenberg-Marquardt step on the residuals; keep it only if J falls
    a = 2 (v_1 - v) / dT_1, clipped to [-8, 3]               # first command; u0 = a/3 or a/8
```

A first version used 30 Adam steps and did not converge (from rest a lone car stalled at 1.7 m/s). Levenberg-Marquardt, TEB's own
solver, fixed it: a lone car reaches its 13 m/s desired speed, stops 1.0 m before a red line and 2.5 m behind a stopped car.

**Experiment** ([predictions, written before the runs](../results/daily/2026-11-20/predictions.md)). E1: Oakland, half AVs, friction
1.0, 24 copies per policy on the same keys (stream 31), 360 s, both policies under the usual envelope. H1: AV mean speed TEB > IDM,
paired t-test, two-sided $p < 0.05$. H2: AV crash rate ratio, upper 95 % bound below 2. Success needs both. Secondary (Holm, m = 2):
hard brakes, jerk. E2 (descriptive): AVBench scorecards on six scenarios, where safety is scored *without* the envelope.

**Result** ([teb.json](../results/teb/teb.json)).

| E1, with the envelope | IDM | TEB | TEB vs IDM |
|---|---|---|---|
| AV speed (km/h) | 16.1 | 17.8 | **+1.68 km/h (+1.50 to +1.85), p 5e-16** |
| AV crashes / AV-hours | 3 / 429 | 5 / 415 | **1.72 (0.34 to 11.1)**, p 0.50 |
| hard brakes per AV-hour | 27.8 | 21.5 | 0.77 (0.75 to 0.80), Holm p 1e-74 |
| jerk RMS (m/s$^3$) | 3.88 | 2.23 | -1.65, Holm p 5e-27 |
| AV trips finished | 1971 | 2246 | |
| share of AV time the envelope cut the command | 0.2 % | 12.6 % | |

| E2 AVBench scenario | rule-based AV | IDM | TEB | IDM crashes/AV-h unaided | TEB crashes/AV-h unaided | TEB envelope share |
|---|---|---|---|---|---|---|
| nominal | 72.2 | 81.0 | 0.5 | 0.000 | 0.707 | 12.3 % |
| rush_hour | 68.0 | 84.1 | 1.7 | 0.000 | 0.417 | 11.8 % |
| red_runners | 90.3 | 41.2 | 0.6 | 0.047 | 0.807 | 11.6 % |
| jaywalkers | 24.1 | 70.7 | 0.2 | 0.022 | 2.315 | 14.8 % |
| wet_road | 89.6 | 65.7 | 0.7 | 0.000 | 0.734 | 11.8 % |
| cut_in | 60.5 | 79.7 | 0.9 | 0.000 | 0.634 | 12.4 % |

![TEB band GIF](img/teb_band.gif)

![TEB vs IDM](img/teb_bench.png)

**The experiment failed (H1 held, H2 failed).** With the envelope, TEB AVs were 10 % faster than IDM AVs, finished 14 % more trips,
braked hard 23 % less often and had 43 % less jerk. Crashes were too few to judge safety (5 against 3; the bound of 11 is far above
the margin of 2, because I expected 15 to 30 crashes per arm and got 3 to 5). Without the envelope, TEB crashed 0.4 to 2.3 times per
AV-hour, while IDM had none in four of six scenarios and at most 0.05 in the other two. Its AVBench score is near 0 (mean 0.8 against
70.4 for IDM and 67.5 for the rule-based AV). The envelope cut TEB's command in 12 % of AV time.
So TEB's gains come with the filter doing safety work. On its own it does not plan better here.

A post-hoc check (labelled, not pre-registered; `--diag`, [diag.json](../results/teb/diag.json)): fixing the first interval at the
0.2 s control step and raising the obstacle and stop weights tenfold left unaided crashes at 0.68 per AV-hour on nominal (score 0.7).
Those two suspects are ruled out.

**Limits.** The band is one-dimensional: crossing traffic at junctions, pedestrians and merges reach it only through the stop-target
features, as for IDM. One tuning, one network, one stream for E1; AVBench uses 8 copies per scenario.

**Next.** (1) Run the crash log (`avlab.crashlog`) on unaided TEB to see which crash types it causes. (2) Add hard feasibility (a
stopping-distance check on the first pose, as `teb_local_planner` does) or the proved barrier condition from `formal/` as a
constraint, then re-test unaided. (3) A powered safety test (about 120 copies per arm) if (2) fixes the unaided crashes.

Commands: `python -m avlab.tebbench [--quick|--e1|--e2|--diag]`, `python -m avlab.teb_plot [--bench]`.

---

## 2026-11-19 (second run) - A machine-checked limit of the AV barrier on ice

**What changed.** The repository has its first formal proofs. `formal/AvFormal/Barrier.lean` (Lean 4.25 + Mathlib) states the
AVs' longitudinal barrier from `xnet.sim.cbf_bound` and proves, over the reals, when it can be obeyed on a road whose braking
cap is $9\mu$. New: `formal/` (Lake project, README), `avlab/barrierfriction.py` (+ `_plot`), `tests/test_barrier_formal.py`
(the Lean definitions checked against the code on random states). `xnet/` is untouched.

**Why.** The barrier $h = g - d_0 - \tau v - (v^2 - v_l^2)/(2b)$ assumes braking $b = 6$ m/s$^2$ for the AV and the obstacle,
while the road gives $9\mu$. ROADMAP item 4 asks for the braking assumption to adapt to the road; the proof says exactly when it must.

**How it works.** With $B$ the road's braking, $\alpha \ge 0$, $a_l \ge -b$:

| theorem | statement |
|---|---|
| `bound_feasible` | $B \ge b,\ h \ge 0 \Rightarrow$ cap $> -B$ |
| `bound_infeasible` | $B < b,\ v > v_{feas} = B b \tau/(b - B) \Rightarrow$ on $h = 0$ with a stopped obstacle, cap $< -B$ |
| `stop_gap_sound` | $B_f \ge b \ge B_l,\ h \ge 0 \Rightarrow$ gap after both stop $\ge d_0$ |
| `stop_gap_unsound` | $B_f < b \Rightarrow \exists$ state with $h = 0$ ending in contact |
| `friction_threshold` | $b = 6,\ \tau = 1/2,\ B = 9\mu$: feasible on every $h \ge 0$ state $\iff \mu \ge 2/3$ |

$v_{feas}$ is 27, 9 and 4.5 m/s at $\mu$ = 0.6, 0.5, 0.4. Contact from $h = 0$ starts above the root of
$k v^2 = \tau v + d_0$, $k = 1/(18\mu) - 1/12$: 12 m/s at $\mu = 0.4$.

```
avlab.barrierfriction: X.SHIELD = "cbf" (every AV filtered), half-AV Oakland, calibrated humans
E1: b = 6, friction 1.0 / 0.8 / 0.7 / 0.6 / 0.5 / 0.4, 12 copies each, stream 21, warm 60 s, 300 s
    per moving AV step (v > 2): inside = bar_h < 0; over = v > v_feas(mu)
E2: friction 0.4, X.CBF["b"] = 6 vs 3.6 (= 9 mu), 40 copies each, stream 22, warm 120 s, 480 s, two compiles
    AV crashes / AV-hours, exact conditional Poisson
```

**Experiment** ([predictions, written before the run](../results/daily/2026-11-19b/predictions.md)). H1: the friction-aware
barrier ($b = 9\mu = 3.6$) has an AV crash rate ratio below 1 against $b = 6$ at friction 0.4, two-sided $p < 0.05$. About 35 AV
crashes per arm give 80 % power only for RR $\le 0.51$. P1 (E1): the inside share is flat from 1.0 to 0.7 (ratio within
0.67-1.5) and at 0.4 at least twice the 0.7 share (bar: copy-bootstrap interval of the ratio above 1). S2: speed cost under 15 %.
One secondary (S1, inside share across arms) was dropped before the run because $h$ uses each arm's own $b$.

**Result** ([barrierfriction.json](../results/barrierfriction/barrierfriction.json)).

| friction | 1.0 | 0.8 | 0.7 | 0.6 | 0.5 | 0.4 |
|---|---|---|---|---|---|---|
| moving AV steps inside the barrier | 0.12 % | 0.15 % | 0.16 % | 0.19 % | 0.22 % | 0.28 % |
| moving AV steps faster than $v_{feas}$ | 0 | 0 | 0 | 0 | 55 % | 85 % |

| test | estimate (95 %) | p |
|---|---|---|
| **H1: AV crashes, b 3.6 / b 6 at friction 0.4** | **0.98 (0.62 to 1.53)**; 42 vs 43 crashes, 996 vs 998 AV-hours | **1.0** |
| P1: inside share 0.7 / 1.0 | 1.30 | |
| P1: inside share 0.4 / 0.7 | 1.73 (copy bootstrap 1.54 to 1.96) | |
| S2: AV speed cost | 0.1 % (17.13 vs 17.14 km/h) | |
| city crashes, b 3.6 / b 6 (not pre-registered) | 0.86 (0.66 to 1.13) | 0.26 |

![barrier phase diagram](img/barrier_phase.png)

![barrier GIF](img/barrier_phase.gif)

![barrier in the simulator](img/barrierfriction.png)

**The experiment failed.** The proof holds and the simulator shows its premise: at friction 0.4, 85 % of moving AV time is spent
faster than the speed above which the barrier can demand impossible braking. But the friction-aware barrier changed nothing
measurable (0.98) and cost no speed, so the barrier is rarely the binding constraint on these AVs: they are inside it for under
0.3 % of moving steps, and their crashes on ice are mostly merges (2026-11-14), which a longitudinal barrier does not govern.
P1 held on its bar but not on its "twice" wording (1.73), and the inside share rises smoothly with no bend at 2/3. The threshold
$\mu^* = 2/3$ lies inside the humans-only friction knee's range (0.57-0.72); that is a coincidence of numbers here, since human
drivers do not use this barrier.

**Limits.** The theorems are kinematic (constant braking, no reaction lag beyond $\tau$, one dimension). The simulation filters the
rule-based AV only; a learned policy that leans on the barrier may behave differently.

**Next.** (1) Prove the lane-change barriers `h_b`, `h_f` (`xnet/sim.py:589`, they assume 3 and 6 m/s$^2$) and the junction
time margin. (2) Re-run E2 with a learned policy behind the barrier (`SHIELD = "cbf"`, `rl=`). (3) A Lean proof that the IDM
of the human drivers is collision-free iff its deceleration term stays above $-9\mu$, to test whether 2/3 is more than a coincidence.

Commands: `python -m avlab.barrierfriction [--quick|--run]` (~8 min), `python -m avlab.barrierfriction_plot [--sim]`,
`cd formal && lake build`.

---

## 2026-11-19 - A per-crash event log, and where patchy-ice crashes happen

**What changed.** The repository can now say where and when each crash happened. `avlab.crashlog.Logger` runs the unchanged
simulator step with `diag=True` inside a scan and writes one row per vehicle that becomes a wreck: time, copy, slot, track,
position, speed just before contact (impact speed), AV flag, kind, role (rear-end striker, junction conflict, lane change,
pedestrian, other) and reference link. It also sums vehicle-seconds per link, so rates per street need no second run.
`events()` groups rows of one copy and time step that are within a 25 m chain into one crash. New: `avlab/crashlog.py`,
`avlab/icemap.py` (+ `_plot`), `tests/test_crashlog.py`. `xnet/` is untouched. This is foundations backlog item 1.

**Why.** Crash counters per copy cannot test anything about place, and several open next steps (14, 16, 20) need it. Studies of
real icy roads report crash risk per exposure on snow or ice about 15 to 20 times that on dry pavement
([Marquette, wet-pavement report](https://www.eng.mu.edu/drakopoa/web_documents/Wet%20pavement%20MU%20report/PCC%20and%20asphalt%20pavement%20texture%20relation%20to%20accidents.pdf),
per vehicle-mile; search snippet only), so a per-street rate is the quantity worth comparing.

**How it works.**

```
log_step(state, net, beh):                         # vmapped over copies, scanned over steps
    out, d = xnet.sim.step(state, net, beh, nh, diag=True)
    link = state.trk // 2 if on a link else mov_in[box move]       # reference link
    new = d.crashed & (state.wreck_t <= 0)                         # vehicles that become wrecks this step
    role = pedestrian if d.ped_hit else lane_change if d.ss else junction if d.in_hit else rear if d.rear else other
    rows[n : n + sum(new)] = (t, slot, trk, s, v, av, kind, role, link, link_patch[link])   # fixed capacity per copy
    expo[link of every alive vehicle] += DT
events(rows): union rows with the same copy and step whose positions are < 25 m apart
```

Checks (tests/test_crashlog.py): the final state of a logged run equals that of a plain run leaf by leaf; events per copy equal the
simulator's crash counters summed over types; exposure equals `veh_s`. In today's run the events matched the counters in all
96 copies (269 = 269) and exposure matched `veh_s` to 6e-5. The logged run took 14.3 s against 13.4 s for a plain run of 4 copies
over 300 s (compile included); the simulator itself is unchanged.

**Experiment** ([predictions, written before the run](../results/daily/2026-11-19/predictions.md)). Three cells, 32 copies each,
humans-only Oakland, random stream 11, warm-up 120 s, 600 s logged, the 2026-11-18 mask (292 of 622 links, half the length):
P (friction 1.0, x 0.4 on the mask), D (1.0 everywhere), I (0.4 everywhere). H1: inside P, the rate ratio
$\mathrm{RR} = (k_{ice}/t_{ice}) / (k_{dry}/t_{dry}) > 1$, where $k$ is crash events and $t$ vehicle-hours on masked and unmasked
links. Test: exact conditional Poisson, $k_{ice} \sim \mathrm{Bin}(k_{ice} + k_{dry},\, t_{ice}/(t_{ice} + t_{dry}))$, bar two-sided
$p < 0.05$. Expected RR about 11; power above 0.9. Secondary (Holm, m = 2): S1, masked links P / I, predicted interval contains 1;
S2, unmasked links P / D (spillover), low power.

**Result** ([icemap.json](../results/icemap/icemap.json)).

| cell | masked links: crashes, veh-h, per 1000 veh-h | other links: crashes, veh-h, per 1000 veh-h |
|---|---|---|
| D, dry everywhere | 10, 1401, 7.1 | 0, 1102, 0 |
| P, ice on the mask | 91, 1382, 65.9 | 6, 1111, 5.4 |
| I, ice everywhere | 87, 1337, 65.1 | 75, 1111, 67.5 |

| test | estimate (95 %) | p |
|---|---|---|
| **H1: P, icy / dry links** | **12.2 (5.4 to 34.1)**; copy bootstrap 6.0 to 43.2 | **5e-17** |
| S1: masked links, P / I | 1.01 (0.75 to 1.37) | 0.94 (Holm 0.94) |
| S2: other links, P / D | 6 vs 0 crashes; lower bound 1.17 | 0.031 (Holm 0.063) |
| post hoc: D, masked / other links | 10 vs 0 crashes; lower bound 1.76 | 0.003 |
| post hoc: I, masked / other links | 0.96 (0.70 to 1.33) | 0.81 |

![crash rates by street](img/icemap.png)

![crash map GIF](img/icemap.gif)

**The experiment succeeded.** In the patchy city, a vehicle-hour on an icy street carried 12 times the crash risk of one on a dry
street, close to the 11.6 that the uniform cities of 2026-11-18 predicted. The icy streets in the patchy city crashed at the same
rate as the same streets in an all-ice city (1.01), so the risk is local to the ice. The six crashes on dry streets of the patchy city
against none in the dry city hint at spillover but do not pass Holm. Median impact speed of rear-end strikers was 8 km/h on ice
against 18 km/h in the dry city: ice crashes here are more frequent and slower.

**Limits.** The mask is not risk-neutral when dry: in the dry city all 10 crashes fell on masked links (p 0.003, post hoc), while at
uniform ice the two link sets match (0.96). The dry-city rates are small (7 per 1000 veh-h) next to the icy rates (65), so this does
not explain a 12x ratio, but a ratio adjusted for dry risk cannot be estimated with zero crashes. One mask, one stream, one network,
and drivers do not see the ice.

**Next.** (1) Use the log on next step 14 (what capped braking fails to stop) and 16 (which merges caution prevents). (2) Find why
the masked links are riskier when dry, then repeat with a mask matched on dry risk. (3) Record the other party of each crash in the row.

Commands: `python -m avlab.icemap [--quick|--run]` (~5 min run), `python -m avlab.icemap_plot [--no-gif]`.

---

## 2026-11-18 - Friction that varies by street, and a patchy-ice test

**What changed.** The simulator can now give each street its own friction. `xnet.sim.patch_links(net, share, seed)` returns a
mask over links covering `share` of the network's length; put it in the jnp network as `J["link_patch"]`, and on those links the
friction becomes $\mu \cdot m$, where $\mu$ is `Behaviour.friction` and $m$ is the new field `Behaviour.patch_friction` (default 1).
A car inside a junction box uses its approach link. With no mask in the network the new code is never traced. New: `avlab/patchyice.py`
(+ `_plot`), `avlab/speedcheck.py` (the 200-step timing used by the rule for `xnet/` changes), `tests/test_daily_1118.py`.
This is foundations backlog item 2.

**Why.** Road friction in real cities is patchy: black ice forms on bridges, in shade and on some streets before others. Iowa State
work maps spatial pavement friction to crash probability per road section
([InTrans](https://www.intrans.iastate.edu/wp-content/uploads/2018/07/Impact-of-Spatial-Pavement-Friction-on-Crash-Risk-Assessment-_04252017.pdf)),
and a microsimulation digital twin found lower friction raises conflict measures ([arXiv 2502.09561](https://arxiv.org/pdf/2502.09561)),
but I found no city-scale test of patchy against uniform friction at the same mean. (Search snippets only.)

**How it works.**

```
xnet.sim.step (only when "link_patch" in net):
    a_min = -9 * friction                                   # the hardest braking the road allows, as before
    patched = link_patch[link if on a link else approach link of the junction move]
    a_min = a_min * (patch_friction if patched else 1)      # per car; every later use of a_min is elementwise
avlab.patchyice.run: one compiled program, humans-only Oakland, calibrated drivers, seed 9, warm 120 s, score 600 s, 40 copies per cell
    U1.0, U0.7, U0.4: friction 1.0 / 0.7 / 0.4, patch_friction 1      P: friction 1.0, patch_friction 0.4
    mask = patch_links(net, 0.5, seed 0): 292 of 622 links, 49.8 % of length (length-weighted mean friction 0.70)
    w = P's share of vehicle-steps on patched links (from st.link_n after the warm-up)
```

Checks for the `xnet/` change (default off): per-copy counters for 200 steps of 16 Oakland copies (seed 0) are bit-identical before and
after; the median of 5 timings went from 2.311 s to 2.178 s ($t_1/t_0 = 0.94 \le 1.05$). Tests also show that a mask with $m = 1$
changes nothing and that a full mask with $\mu = 1, m = 0.5$ equals scalar friction 0.5.

**Experiment** ([predictions, written before the run](../results/daily/2026-11-18/predictions.md)). H1: the crash rate ratio
$\mathrm{RR} = \lambda_P / \lambda_{U0.7} > 1$, where $\lambda = k/t$ is crashes per vehicle-hour. Test: exact conditional Poisson,
$k_P \sim \mathrm{Bin}(k_P + k_{U0.7},\, t_P/(t_P + t_{U0.7}))$ under RR = 1, bar two-sided $p < 0.05$. Expected RR about 4 by Jensen's
inequality on a convex crash curve; power about 0.88 even at RR = 2 with ~30 crashes in U0.7. Secondary (Holm, m = 2): S1, P against the
mixture $E = t_P\,(w\,\lambda_{0.4} + (1 - w)\,\lambda_{1.0})$, predicted $O/E$ in 0.75-1.33, delta method on $\log(O/E)$;
S2, $\lambda_P / \lambda_{U0.4} < 1$.

**Result** ([patchyice.json](../results/patchyice/patchyice.json)).

| cell | crashes | vehicle-hours | per 1000 veh-h | share of vehicle-steps on patched links |
|---|---|---|---|---|
| U1.0 | 17 | 3113 | 5.5 | 0.558 |
| U0.7 | 30 | 3103 | 9.7 | 0.557 |
| P (0.4 on half the streets) | 101 | 3126 | 32.3 | 0.562 |
| U0.4 | 201 | 3143 | 64.0 | 0.555 |

| test | estimate (95 %) | p |
|---|---|---|
| **H1: P / U0.7** | **3.34 (2.20 to 5.21)** | **4e-10** |
| S1: P / mixture of U0.4 and U1.0 | 0.84 (0.67 to 1.07); 101 observed, 119.8 expected | 0.16 (Holm 0.16) |
| S2: P / U0.4 | 0.51 (0.39 to 0.64) | 9e-9 (Holm 2e-8) |

![patchy ice](img/patchyice.png)

![patchy ice GIF](img/patchyice.gif)

**The experiment succeeded.** Ice on half of Oakland's streets gave 3.3 times the crash rate of friction 0.7 everywhere, although
the mean friction by length is the same. Patchy ice cost about what a mixture of the all-dry and all-ice cities predicts (0.84 of it,
interval includes 1), so in this simulator the risk comes from the time spent on ice and the transitions add nothing measurable.
Speeds hardly moved (15.6-15.8 km/h in every cell).

**Limits.** Traffic is not spread evenly: 56 % of vehicle-steps fell on the patched 50 % of length, so the exposure-weighted mean
friction in P is 0.66, not 0.70; the effect is far larger than the 0.65-0.7 difference (stream 5: 41 vs 40 crashes). Drivers here
do not see ice, so this tests the braking cap only. One random mask, one stream, one network.

**Next.** (1) Put the mask where ice forms: bridges and shaded links, or a contiguous zone, and compare with a random mask of equal length.
(2) Give AVs a sensed patch map (`avlab.stopline.tomography` per link) and test gap caution only on icy links. (3) A one-line
`av_world` option for patchy ice.

Commands: `python -m avlab.patchyice [--quick|--run]` (~10 min run with the GIF job alongside), `python -m avlab.patchyice_plot --gif`,
`python -m avlab.speedcheck [--save f.json]`.

---

## 2026-11-17 - Gap caution on ice, a powered test (it shrank). And the friction knee's empty cells, filled

**Ideas kept** (14 candidates; [search](../results/daily/2026-11-17/search.json)): (1) the powered confirmation asked for in next
step 16: one pre-registered test of gap caution at friction 0.4 on a third random stream (seed 8) with 120 copies per cell, three
times the earlier runs; (2) next step 17, "place the knee with data": a fifth random stream (seed 5) with 48 copies at the two
frictions no run had, 0.65 and 0.75, scored against what each four-stream model predicted; (3) small: the README install section now
says to use one interpreter for pip and python (next step 19). Tools: `avlab/gappowered.py` (+ `_plot`), `avlab/knee5.py` (+ `_plot`).
Prior art: the Mantel-Haenszel rate ratio pools stratified person-time as sum(a_i T0_i / T_i) / sum(b_i T1_i / T_i)
([MetricGate](https://metricgate.com/docs/mantel-haenszel-rate-ratio/)); the exact single-pair test conditions on the total count
(`poisson.test`), and I found no packaged exact *stratified* version, so `stratified_rr` convolves the per-stratum binomials (it
reproduces 2026-11-16's merge pooling, 0.36, 0.20-0.64). On where to put design points to locate a breakpoint I found only
estimation work with fixed, evenly spaced designs ([Chen, LSE](https://personal.lse.ac.uk/CHENY100/JumpKink.pdf);
[arXiv 2408.13751](https://arxiv.org/abs/2408.13751)), no optimal-design result. (Search snippets only.)

### Pseudocode

```
avlab.gappowered (xnet/ untouched; reuses avlab.gapconfirm.run: IDM AVs through the policy slot, gsc = 1.15 + 0.35 tanh(u1))
  cells (one compiled program, copy i of both cells on key 8000 + i; half-AV Oakland, calibrated humans, friction 0.4;
         warm 120 s, score 480 s): blind (gsc 1.15) and gap (gsc 1.495), 120 copies each
  the ONE pre-registered test: AV crashes per AV-hour, gap vs blind, exact conditional Poisson, bar two-sided p < 0.05
  post hoc (labelled): seeds 6, 7, 8 pooled: MH rate ratio; exact stratified test (convolve Bin(n_s, r t_a/(r t_a + t_b)) over
         streams; interval inverts the two 2.5 % tails); Cochran's Q on log rate ratios for "do the streams differ?"

avlab.knee5 (humans-only Oakland, calibrated drivers, the knee.replicate protocol: warm 120 s, 600 s scored)
  stream 5 = seed 5: 48 copies at friction 0.75 and 0.65
  predictions (from the four saved streams, before the run): rate(0.65)/rate(0.75) under power law / hinge 0.64 / 0.7 / 0.8
  stream 5 alone: exact rate ratio; Poisson likelihood of its two cells under each predicted ratio (level profiled out)
  five streams: avlab.kneeprofile.analyse(load=load_all5): profile on h = 0.42..0.96, copy bootstrap B 999, kink vs quadratic
```

### Predictions, written before the full runs ([file](../results/daily/2026-11-17/predictions.md))

* G1 (confirmatory): gap vs blind at 0.4, rate ratio < 1 with p < 0.05. G2: merge rate ratio <= 0.5. G3: speed cost < 5 %.
* K1: stream 5's ratio 0.65/0.75 > 1 (point estimate). K2: with five streams the 3.84 set stays wider than 0.15. K3: kink vs smooth
  quadratic p < 0.1.

### Results ([gappowered.json](../results/frictionmerge/gappowered.json), [knee5.json](../results/knee/knee5.json), [stream5.json](../results/knee/stream5.json))

| gap caution at friction 0.4 | AV crashes gap vs blind | AV rate ratio (95 %) | p | merge crashes | merge rate ratio (95 %) |
|---|---|---|---|---|---|
| seed 6 (2026-11-15, 40 copies/cell) | 20 vs 37 | 0.54 (0.29-0.95) | | 6 vs 22 | 0.27 (0.09-0.69) |
| seed 7 (2026-11-16, 40 copies/cell) | 24 vs 38 | 0.63 (0.36-1.07) | 0.076 | 12 vs 27 | 0.44 (0.20-0.90) |
| **seed 8 (today, 120 copies/cell, pre-registered)** | **70 vs 86** | **0.81 (0.58-1.12)** | **0.20** | 29 vs 38 | 0.76 (0.45-1.26) |
| three streams pooled (post hoc) | 114 vs 161 | 0.70 (0.55-0.90) | 0.005 | 47 vs 87 | 0.54 (0.37-0.77), p 0.0006 |
| streams differ? (Cochran's Q, 2 df) | | Q 1.9, p 0.39 | | | Q 4.5, p 0.11 |

Today's cells: about 3,200 AV-hours each; AV speed ratio 0.975 (2.5 % slower), AV trips 0.97x, city-wide crash rate ratio 0.92
(0.78-1.08).

| friction knee | estimate |
|---|---|
| stream 5 crashes (per 1000 veh-h), 0.75 / 0.65 | 40 (10.6) / 41 (11.0) |
| stream 5 rate ratio 0.65 / 0.75 | 1.03 (0.65-1.64) |
| four-stream predictions (relative likelihood on stream 5) | hinge 0.64: 1.16 (1.00); hinge 0.7: 1.33 (0.60); power law: 1.49 (0.29); hinge 0.8: 1.59 (0.18) |
| five streams: copies, crashes | 620, 961 |
| best hinge; hinges within 3.84 of the best | 0.65; **0.57-0.72** (was 0.56-0.84) |
| copy bootstrap of the best hinge (B 999) | median 0.64, 95 % 0.58-0.94; 82 % of draws in 0.6-0.8 (was 72 %) |
| kink vs smooth quadratic | T 6.9 (null 95 % point 4.7), p 0.014 (Holm 0.014); power ~52 % |
| curvature (quadratic vs power law) | p 1e-5 (Holm 2e-5) |
| extra slope at fixed hinge 0.6 / 0.7 / 0.8 | 2.1 / 2.8 / 4.3 |

![gap caution, three streams](img/gappowered.png)

![knee, fifth stream](img/knee5.png)

![sliding the knee, five streams](img/knee5.gif)

**G1, G2 failed; G3 held. K1 held (barely), K2 failed in the useful direction, K3 held.** With three times the copies, the gap-cautious
AV had 70 AV crashes to the blind AV's 86 (rate ratio 0.81, 0.58-1.12, p 0.20): the pre-registered test failed, and the point
estimate has moved toward 1 on every new stream (0.54, 0.63, 0.81), the pattern expected when an effect is first noticed on a lucky
draw. The streams do not differ significantly (Q p 0.39), so the best summary is the post hoc pooled 0.70 (0.55-0.90): gap caution
probably helps on ice, by about 30 % rather than the 46 % first seen, at 2.5 % of speed. **The knee:** stream 5 is flat between 0.75
and 0.65 (41 vs 40 crashes), which is what a knee near 0.64 predicts and what a knee at 0.8 or a plain power law does not (relative
likelihoods 0.18 and 0.29). With it, the set of hinges that fit narrows from 0.56-0.84 to 0.57-0.72, and a kink beats a smooth
curve more clearly (p 0.014). The bootstrap still has a thin second mode at 0.80-0.96, because no run lies between 0.85 and 1.0.

**What failed / limits.** The confirmatory gap test failed; the pooled number is post hoc. Stream 5's ratio alone is not significant
(81 crashes); its weight comes from the comparison of four pre-computed predictions, and those predictions came from the same model
family the profile uses. The 3.84 set is descriptive, not a calibrated interval. One network (Oakland), one AV policy.

**Tests**: `tests/test_daily_1117.py` (exact stratified rate ratio matches the single-pair test and tightens with more strata;
Cochran's Q; model-predicted ratios recover planted power laws and hinges; the two-cell likelihood peaks at the observed ratio).

Commands: `python -m avlab.gappowered [--quick|--plot]` (~12 min full with another job running; ~9 alone),
`python -m avlab.knee5 [--quick|--run]` (~10 min run with another job running; analysis 35 s).

---

## 2026-11-16 - Gap caution on ice, confirmed on a fresh stream? And where is the friction knee, and is it a knee at all?

**Ideas kept** (15 candidates; [search](../results/daily/2026-11-16/search.json)): (1) the confirmation asked for in next step 16:
one pre-registered test of gap caution at friction 0.4 on a new random stream (seed 7), plus its cost at friction 0.6 and 1.0;
(2) next step 17 without simulation: a profile likelihood and a copy bootstrap for the knee's position on the four pooled streams,
and a test of whether a kink beats a smooth curve; (3) small: `av-world doctor` now warns when `python` on PATH is a different
interpreter from the one with the packages (today's setup: `pip` and `av-world` on Python 3.13, a bare `python` 3.11 without jax).
Tools: `avlab/gapconfirm.py` (+ `_plot`), `avlab/kneeprofile.py` (+ `_plot`).
Prior art: breakpoint intervals are non-standard because the breakpoint is not identified under the no-break null (Davies test);
Muggeo's `segmented` package offers delta, score and gradient intervals, and finds smoothed score intervals better than Wald or
likelihood-ratio ones in practice ([confint.segmented](https://rdrr.io/cran/segmented/man/confint.segmented.html)); a nonparametric
bootstrap gave less biased and narrower breakpoint intervals than the piecewise-linear approach in small samples
([PMC7713952](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7713952/)). On AV gap acceptance in low friction I again found no
study that counts city crashes; a U.S. DOT report says weather can enter gap-acceptance models but found no suitable empirical data
for lane changes and gap acceptance in adverse weather ([ROSA P dot/4003](https://rosap.ntl.bts.gov/view/dot/4003/dot_4003_DS1.pdf)).
(Search snippets only.)

### Pseudocode

```
avlab.gapconfirm (xnet/ untouched; AVs through the policy slot, IDM T = 1.5 s, u[:, 1] sets the gap scale gsc = 1.15 + 0.35 tanh(u1))
  cells (one compiled program, copy i of every cell on key 7000 + i; half-AV Oakland, calibrated humans; warm 120 s, score 480 s):
     blind@0.4, gap@0.4 (40 copies each)  <- the ONE pre-registered test: AV crashes per AV-hour, exact conditional Poisson, bar p < 0.05
     blind@0.6, gap@0.6, blind@1.0, gap@1.0 (20 copies each)   <- cost of caution (speed, trips); crash ratios reported, not tested
     blind: gsc 1.15 (u1 = 0); gap: gsc 1.495 (the slot's maximum, which is what 2026-11-15's clip(1.15/mu) gave at mu 0.4)
  post hoc (labelled as such): fixed-effect pooling of the 0.4 cells with 2026-11-15's stream (seed 6)

avlab.kneeprofile (no simulation; 524 copies, 880 crashes from four streams; copies summed into 25 (run, friction) cells)
  model: log rate = a_run + b log mu [+ c max(log h - log mu, 0)]          (quasi-Poisson IRLS, as in avlab.knee)
  profile: deviance drop over the power law for h = 0.42 .. 0.96 step 0.01; 'set' = {h : drop >= max - 3.84} (descriptive only)
  copy bootstrap (B 999): resample copies within each cell, refit on h step 0.02, keep the best h -> 2.5 / 97.5 % quantiles
  knee vs curve: T = dev(power + c (log mu - log 0.7)^2) - dev(best hinge); p from 999 Poisson draws under the fitted quadratic
                 (power: share of draws under the best hinge with T above the null's 95 % point); curvature: quadratic vs power, LR chi^2 1 df
  Holm over {knee vs curve, curvature}
```

### Predictions, written before the full runs ([file](../results/daily/2026-11-16/predictions.md))

* C1 (confirmatory): gap vs blind at 0.4, rate ratio < 1 with p < 0.05. C2: merge rate ratio <= 0.5. C3: caution costs < 5 % of AV
  speed and < 8 % of AV trips at 0.6 and 1.0. C4: at 1.0 the crash ratio's interval includes 1.
* K1: the hinge's profile is flat (set wider than 0.2 in friction; half-known from a probe). K2: a kink does **not** beat a smooth
  quadratic (p > 0.05). K3: the bootstrap interval of the best hinge is wider than 0.6-0.8.

### Results ([gapconfirm.json](../results/frictionmerge/gapconfirm.json), [kneeprofile.json](../results/knee/kneeprofile.json))

| cell (seed 7) | AV crashes / AV-h | of which merges | per 1000 AV-h | AV speed km/h | AV trips |
|---|---|---|---|---|---|
| blind@0.4 | 38 / 1065 | 27 | 35.7 | 15.2 | 5365 |
| gap@0.4 | 24 / 1073 | 12 | 22.4 | 14.8 | 5174 |
| blind@0.6 | 3 / 527 | 1 | 5.7 | 15.3 | 2702 |
| gap@0.6 | 9 / 528 | 3 | 17.0 | 15.0 | 2614 |
| blind@1.0 | 2 / 526 | 0 | 3.8 | 15.2 | 2669 |
| gap@1.0 | 2 / 530 | 0 | 3.8 | 14.9 | 2604 |

| comparison | AV rate ratio (95 %) | p | merge rate ratio (95 %) | AV speed ratio | AV trip ratio |
|---|---|---|---|---|---|
| **gap vs blind, 0.4 (confirmatory)** | **0.63 (0.36-1.07)** | **0.076** | 0.44 (0.20-0.90) | 0.98 | 0.96 |
| gap vs blind, 0.6 | 2.99 (0.75-17.2) | 0.15 | 3 vs 1 crashes | 0.98 | 0.97 |
| gap vs blind, 1.0 | 0.99 (0.07-13.7) | 1.0 | 0 vs 0 | 0.98 | 0.98 |
| 0.4, both streams pooled (post hoc) | 0.58 (0.39-0.86) | 0.004 | 0.36 (0.20-0.64) | | |

| knee | estimate |
|---|---|
| best hinge (profile, step 0.01) | 0.64, deviance drop 23.7 over the power law |
| hinges within 3.84 of the best | 0.56-0.84 |
| copy bootstrap of the best hinge (B 999) | median 0.66, 95 % 0.58-0.96; 72 % of draws in 0.6-0.8 |
| curvature at all (quadratic vs power law) | drop 17.8, p 2e-5 (Holm 5e-5) |
| kink vs smooth curve | T = 5.8 (null 95 % point 5.3), bootstrap p 0.037 (Holm 0.037); power of this test about 38 % |
| fixed hinges 0.6 / 0.7 / 0.8: extra slope | 2.1 / 2.8 / 4.5 |

![gap caution, fresh stream](img/gapconfirm.png)

![knee profile](img/kneeprofile.png)

![sliding the knee](img/kneeprofile.gif)

**C1 failed, C2-C4 held; K1 and K3 held, K2 failed.** On a fresh random stream the gap-cautious AV again had fewer crashes on ice
(24 vs 38, rate ratio 0.63) and fewer merge crashes (12 vs 27, 0.44, 0.20-0.90), for 2 % of speed and 4 % of trips, but the
pre-registered test missed its bar (95 % 0.36-1.07, p 0.076): two streams, two point estimates in the same direction (0.54 and 0.63),
neither alone decisive after correction. Pooled after the fact the two streams give 0.58 (0.39-0.86, p 0.004); that number was not
pre-registered and should be read as a meta-analytic summary, not a confirmation. At friction 0.6 the cautious AV had 9 crashes to
the blind AV's 3 (n.s., interval 0.75-17): caution where it is not needed did not help, and may cost. **The knee** is real
curvature (p 2e-5), and a kink fits a little better than a smooth quadratic (p 0.037), so "knee" survives as the better description,
but *where* is not pinned down: every hinge from 0.56 to 0.84 fits within 3.84 deviance of the best, and the bootstrap puts the best
hinge anywhere from 0.58 to 0.96 (bimodal: a mode at 0.60-0.66 and a second at 0.76-0.84).

**What failed / limits.** The confirmatory test failed its bar; 40 copies per cell detect a 0.5 ratio but not 0.6. The 0.6 cost cells
are small (12 AV crashes). The knee-vs-curve test is weak (power ~38 % under the fitted hinge), only one smooth alternative was tried,
and the 3.84 set is descriptive, not a calibrated interval (the hinge is not a regular parameter). The profile flattens above 0.85
because no data lie between 0.85 and 1.0. Setup note: `python` and `pip` were different interpreters in this environment; all runs
used `python3.13`.

**Tests**: `tests/test_daily_1116.py` (aggregation preserves deviance differences; the profile finds a planted hinge; knee vs curve
on synthetic data; the gap-confirm summary and u1 map; the doctor's interpreter check).

Commands: `python -m avlab.gapconfirm [--quick|--plot]` (~6 min full), `python -m avlab.kneeprofile [--quick]` (~1 min).

---

## 2026-11-15 - The merge channel: an AV that is more careful at gaps on ice. And the friction knee on a fourth stream

**Ideas kept** (14 candidates; [search](../results/daily/2026-11-15/search.json)): (1) give the friction-aware AV of 2026-11-14 the
policy slot's second output, the gap-acceptance scale, because 13 of its 21 crashes at friction 0.4 were merges (next step 16);
(2) a fourth random stream with 32 copies at 0.85 / 0.7 / 0.6, to see whether stream 3's high 0.7 cell was a fluke (next step 17);
(3) cleanup with no simulation: the three daily branches that were never merged (2026-11-05, -07, -09) are now on `main` (next step 18).
Tools: `avlab/frictionmerge.py` (+ `_plot`), `avlab/knee4.py`.
Prior art: drivers accept longer gaps in rain, about 10 % longer at roundabout entries with 10-20 % lower acceptance probability for
the same gap ([J. Adv. Transp. 2018, logit model](https://pure.uos.ac.kr/en/publications/evaluation-of-the-rain-effects-on-gap-acceptance-behavior-at-roun/)),
and longer left-turn gaps as rain gets heavier ([TRID 1091714](https://trid.trb.org/view/1091714)); a Virginia Tech dissertation finds
drivers less aggressive as rain increases ([VTechWorks](https://vtechworks.lib.vt.edu/server/api/core/bitstreams/2ceb9c12-3c3d-4df5-b082-457f160e086b/content)).
These are measurements of human drivers; I found none that changes an AV's gap acceptance with friction and counts crashes in a city
(search snippets only). Pooling random streams is a fixed-effects count meta-analysis; random-effects Poisson pooling is the usual
choice when the studies differ ([PMC8985876](https://pmc.ncbi.nlm.nih.gov/articles/PMC8985876)). The heterogeneity test below checks
whether they do.

### Pseudocode

```
avlab.frictionmerge (xnet/ untouched; AVs driven through the policy slot X.step(..., rl=(policy, key)), under the usual envelope)
  xnet: gsc = 1.15 + 0.35 tanh(u[:, 1]) multiplies the AV's critical gap at junctions and its lane-change / zipper gaps
        (the example IDM sends u1 = 0 -> gsc 1.15, i.e. less cautious than the rule-based AV's 1.25)
  policy = avlab.frictionaware.aware_idm (T = 1.5 s * T_scale) with u[:, 1] = u1
     blind        T_scale 1,    u1 0
     headway      T_scale 1/mu, u1 0
     gap          T_scale 1,    u1 = arctanh((clip(1.15/mu, 1.15, 1.495) - 1.15) / 0.35)    (at mu 0.4: gsc 1.495, the slot's maximum)
     headway+gap  both
  all at friction 0.4, p_av 0.5, calibrated humans; 40 copies per cell, copy i of every cell on key (6000 + i); one compiled program;
  warm 120 s, score 480 s
  tests: 4 pre-registered rate ratios of AV-involved crashes per AV-hour (exact conditional Poisson), Holm over 4;
         merge-only rate ratios and city rate ratios reported, not tested
  GIF: blind AVs, 8 copies, seed 11: run 20 s chunks until an AV crash; fork the state at that chunk's start; replay it once with
       blind and once with headway+gap (same cars, signals, random numbers), zoomed side by side

avlab.knee4
  run: avlab.knee.replicate(E = 32, mus = (0.85, 0.7, 0.6), seed = 4)     (humans only, warm 120 s, 600 s scored)
  stream 4 alone: rate(0.7) / rate(0.6), one-sided exact test that it is < 1; fixed 0.7 hinge (one-sided)
  four streams (kneepool's runs 0-3 + stream 4 as run 4): fixed 0.7 hinge; sup over 0.45..0.8 (1999 parametric bootstrap draws);
     heterogeneity: one extra slope per stream vs one common, LR chi^2 with 3 df; Holm over the three one-sided tests
```

### Predictions, written before the full runs ([file](../results/daily/2026-11-15/predictions.md))

* P1: `gap` cuts AV merge crashes vs `blind` by >= 50 %.
* P2: `headway+gap` vs `blind`: rate ratio <= 0.6 with Holm-corrected p < 0.05.
* P3: `headway+gap` vs `headway`: rate ratio < 1.
* P4: `gap` costs < 10 % of AV speed.
* P5: stream 4's 0.7 cell is below its 0.6 cell. P6: pooled over four streams, c > 0 with p < 0.001. P7: streams do not differ (p > 0.05).

### Results ([frictionmerge.json](../results/frictionmerge/frictionmerge.json), [knee4.json](../results/knee/knee4.json))

| cell (friction 0.4) | AV crashes / AV-h | of which merges | per 1000 AV-h | AV speed km/h | city crashes per 1000 veh-h | AV trips |
|---|---|---|---|---|---|---|
| blind | 37 / 1076 | 22 | 34.4 | 15.3 | 46.0 | 5423 |
| headway | 28 / 1112 | 10 | 25.2 | 13.8 | 45.0 | 4785 |
| gap | 20 / 1085 | 6 | 18.4 | 14.8 | 42.9 | 5232 |
| headway+gap | 21 / 1116 | 6 | 18.8 | 13.5 | 37.9 | 4686 |

| test | AV rate ratio (95 %) | p (Holm) | merge rate ratio (95 %) | AV speed ratio |
|---|---|---|---|---|
| headway vs blind | 0.73 (0.43-1.23) | 0.22 (0.44) | 0.44 (0.19-0.97) | 0.90 |
| gap vs blind | 0.54 (0.30-0.95) | 0.024 (0.097) | 0.27 (0.09-0.69) | 0.97 |
| headway+gap vs blind | 0.55 (0.30-0.96) | 0.026 (0.097) | 0.26 (0.09-0.67) | 0.89 |
| headway+gap vs headway | 0.75 (0.40-1.36) | 0.32 (0.44) | 0.60 (0.18-1.82) | 0.98 |

| knee test | copies (crashes) | estimate (95 %) | one-sided p (Holm) |
|---|---|---|---|
| stream 4 cells: 0.85 / 0.7 / 0.6 | 96 (84) | 8.1 / 12.1 / 13.8 per 1000 veh-h | |
| stream 4: rate 0.7 / rate 0.6 | | 0.87 (0.52-1.47) | 0.31 (0.62) |
| stream 4 alone, fixed hinge 0.7 | | extra slope -1.2 (-6.4 to 4.0) | 0.67 (0.67) |
| four streams pooled, fixed hinge 0.7 | 524 (880) | **2.8 (1.6 to 3.9)** | 2e-6 (6e-6); searched hinge 0.6, bootstrap p 0.0005 |
| streams differ? | | c = 2.8 / 3.1 / 2.4 / 1.1 (SE 0.6 / 0.9 / 0.8 / 1.7) | LR p 0.45 (3 df) |

![merge channel](img/frictionmerge.png)

![counterfactual black box: blind vs headway+gap](img/frictionmerge.gif)

![knee on four streams](img/knee4.png)

**P1 held, P2 failed (narrowly), P3 held as a point estimate only, P4 held; P5 held (not significantly), P6 held, P7 held.** Asking
the AV to accept only longer gaps on ice (gap scale 1.15 -> 1.5) cut its merge crashes from 22 to 6 (rate ratio 0.27, 0.09-0.69) and
all its crashes by 46 % (0.54, 0.30-0.95) for 3 % of speed; on its own that interval excludes 1 (p 0.024), but after Holm over the
four pre-registered tests it is p 0.097, so the pre-registered bar (Holm p < 0.05) was missed. Lengthening the headway on top added
little (0.75 vs headway alone, n.s.) and cost 11 % of speed. In the counterfactual GIF, the same city, forked at the start of the 20 s chunk that holds a blind
AV's merge crash, replays with no AV crash once the AV is gap-cautious. **The fourth stream** puts its 0.7 cell (12.1) below 0.6
(13.8), as predicted, but the rise is in 0.85 -> 0.7, not below 0.7, so stream 4 on its own shows no knee at 0.7 either (its
three cells span too little friction to tell); pooled over four streams the knee stays (2.8, 1.6-3.9), the streams still do not
differ (p 0.45), and the searched hinge moves from 0.7 to 0.6. The knee exists over the wide range; where exactly it sits
between 0.6 and 0.85 the data do not pin down.

**What failed / limits.** One friction (0.4), one network, one stream for the merge run; the gap scale saturates at the slot's
maximum (1.495) for every mu below 0.77, so this is "maximum gap caution", not a calibrated 1/mu law. Headway alone also cut merges
(0.44, unadjusted p 0.033), so part of what looks like a merge effect may be the AV leaving more room for merging humans. Slower,
more careful AVs finished 12-14 % fewer trips with headway; gap alone cost 3.5 %. The GIF is one hand-picked crash (the first one
found with seed 11) and illustrates, it does not test.

**Tests**: `tests/test_daily_1115.py` (the u1 -> gap-scale map, including the clip; merge_idm only changes u[:, 1]; the four-stream
loader and tests on a synthetic stream). The ported branches' tests (`test_daily_1105/1107/1109.py`, 11 tests) pass on `main`.

Commands: `python -m avlab.frictionmerge [--quick|--plot]` (~9 min full), `python -m avlab.knee4 [--quick|--run]` (~6 min run,
~1 min tests).

---

## 2026-11-14 - Does an AV that knows the road's friction crash less? And the friction knee on three random streams

**Ideas kept** (14 candidates; [search](../results/daily/2026-11-14/search.json)): (1) give the AVs the friction estimate that 2026-11-13 showed the fleet can read in 10-20 s, and measure what it buys in a half-AV city (next step 16, ROADMAP item 1); (2) pool 2026-11-13's third random stream into the knee test and ask whether the knee differs by stream (next step 17). Tools: `avlab/frictionaware.py` (+ `_plot`), `avlab/kneepool.py`.
Prior art: adjusting the ACC following interval with the road's friction is an old patent family ([US 6208106](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/6208106)); a Hyundai patent sets a minimum safety distance from estimated peak friction ([US 7739023](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/7739023)); a 2025 Chalmers thesis builds a friction- and curvature-aware ACC with robust MPC ([odr.chalmers.se](https://odr.chalmers.se/bitstreams/8b2704ac-ae40-433b-8b52-7997f84bfee6/download)). These evaluate single vehicles in simulation; I found none that measured crashes city-wide with mixed traffic (search snippets only). The hinge test is a threshold (broken-stick) Poisson regression; the searched-hinge p-value uses a parametric bootstrap for the Davies problem, as in `avlab.knee` (cf. the hinge models of the R package [chngpt](https://cran.nics.utk.edu/cran/web/packages/chngpt/chngpt.pdf)).

### Pseudocode

```
avlab.frictionaware (xnet/ untouched; AVs driven through the policy slot X.step(..., rl=(policy, key)), under the usual envelope)
  policy = examples/my_policy.careful_idm with T = 1.5 s * T_scale, v0 = v0 * v_scale       (mu assumed known exactly: 2026-11-13)
     blind   T_scale 1,     v_scale 1
     headway T_scale 1/mu,  v_scale 1
     slow    T_scale 1/mu,  v_scale sqrt(mu)        (keeps the dry road's stopping distance v^2 / 2a)
  cells: blind@1.0, {blind, headway, slow} @ 0.6 and @ 0.4; 24 copies each, p_av 0.5, calibrated humans,
         copy i of every cell uses key (5000 + i), one compiled program; warm 120 s, score 480 s
  per cell: AV-involved crashes / AV-hours, AV km / AV-hours, city crashes / vehicle-hours, trips
  tests: aware vs blind at the same mu, exact conditional Poisson rate ratio (avlab.whocrashes.rate_ratio), Holm over 4

avlab.kneepool (no simulation)
  per-copy humans-only crashes, hours, mu from: stream 0 (friction.json p_av 0 + cliff.json, 2 run dummies),
     stream 1 (knee/replicate.json), stream 3 (stopline/stopline.json, NEW, includes mu 0.4)
  log rate = run dummy + b log mu + c max(log 0.7 - log mu, 0)    quasi-Poisson IRLS (avlab.knee.fixed_hinge), one-sided on c > 0
  tests: stream 3 alone (all mu; mu >= 0.5); all pooled (fixed 0.7; sup over 0.45..0.8 with 1999 bootstrap draws);
         heterogeneity: one c per stream vs a common c, LR chi^2 with 2 df
```

### Predictions, written before the runs ([file](../results/daily/2026-11-14/predictions.md))

* P1: at friction 0.4, `headway` cuts the AV-involved crash rate by >= 30 % with the rate ratio's 95 % upper bound below 1.
* P2: `slow` cuts it more than `headway` at 0.4 and 0.6.
* P3: `headway` costs < 10 % of AV speed at 0.4; `slow` 25-40 %.
* P4: city crash rate falls with `slow` at 0.4 (rate ratio < 1), by less than the AV rate.
* P5: pooled with stream 3, the fixed 0.7 hinge keeps c > 0 with one-sided p < 0.05; stream 3 alone (mu >= 0.5) has c > 0.

### Results ([frictionaware.json](../results/frictionaware/frictionaware.json), [kneepool.json](../results/knee/kneepool.json))

| cell | AV crashes / AV-h | per 1000 AV-h | AV speed km/h | city crashes per 1000 veh-h | AV trips |
|---|---|---|---|---|---|
| blind @ 1.0 | 0 / 643 | 0 | 15.2 | 3.5 | 3194 |
| blind @ 0.6 | 8 / 641 | 12.5 | 15.2 | 9.8 | 3175 |
| headway @ 0.6 | 5 / 651 | 7.7 | 14.6 | 8.3 | 3056 |
| slow @ 0.6 | 3 / 680 | 4.4 | 13.1 | 8.1 | 2579 |
| blind @ 0.4 | 21 / 641 | 32.7 | 15.2 | 47.6 | 3169 |
| headway @ 0.4 | 15 / 660 | 22.7 | 13.8 | 40.6 | 2802 |
| slow @ 0.4 | 18 / 708 | 25.4 | 11.3 | 42.1 | 2053 |

| test | rate ratio vs blind (95 %) | p (Holm) | AV speed ratio |
|---|---|---|---|
| headway @ 0.6 | 0.62 (0.16-2.13) | 0.42 (0.96) | 0.96 |
| slow @ 0.6 | 0.35 (0.06-1.47) | 0.14 (0.54) | 0.86 |
| headway @ 0.4 | 0.69 (0.33-1.41) | 0.32 (0.96) | 0.91 |
| slow @ 0.4 | 0.78 (0.39-1.53) | 0.52 (0.96) | 0.74 |

| knee test | copies (crashes) | extra slope c below 0.7 (95 %) | one-sided p |
|---|---|---|---|
| stream 3 alone, mu 0.4-1.0 | 96 (113) | 1.9 (-1.3 to 5.2) | 0.12 |
| stream 3 alone, mu 0.5-1.0 | 80 (62) | 0.15 (-4.2 to 4.5) | 0.47 |
| three streams pooled | 428 (796) | **2.9 (1.7 to 4.1)** | 5e-6 (Holm 1e-5); searched hinge 0.7, bootstrap p 0.0005 |
| pooled, mu >= 0.45 only | 384 | 2.7 (1.1 to 4.3) | 0.0005 |
| streams differ? | | c = 3.0 / 3.4 / 2.6 (SE 0.6 / 1.0 / 0.8) | LR p 0.49 (2 df) |

![friction-aware AV](img/frictionaware.png)

![cumulative AV crash rate GIF](img/frictionaware.gif)

![knee on three streams](img/kneepool.png)

**P1 failed, P2 failed, P3 held, P4 failed, P5 held (weakly).** Knowing the friction and lengthening the headway as 1/mu lowered the AV-involved crash rate at friction 0.4 by 31 % (0.69) for 9 % less AV speed, but with 21 and 15 crashes the interval runs from 0.33 to 1.41, so this run cannot tell it from no effect; slowing down as well (v0 x sqrt(mu)) cost 26 % of AV speed and 35 % of AV trips and did no better at 0.4 (0.78). The reason is visible in the crash types: at 0.4, 13 of the blind AVs' 21 crashes were **merges** (and 11 of 18 for `slow`), which a longer car-following headway does not reach; rear-end crashes went 4 -> 0 with `headway` but 4 -> 6 with `slow`. **The friction knee is not a one-stream artefact**: pooled over three streams it is sharp (extra slope 2.9, 1.7-4.1) and still there without friction below 0.45 (2.7), and the streams' slopes do not differ significantly (p 0.49). But stream 3 on its own does not show it (p 0.12; within 0.5-1.0 c = 0.15), because its 0.7 cell is high (15.6 per 1000 vehicle-h, above 0.6's 13.2), so the knee's position is less sure than its existence.

**Overlap found after the run.** The 2026-11-09 run did a similar test on the **rule-based AV** (its headway and desired-speed state clamped after each step, friction 0.45, 16 copies), but that work is on branch `claude/exciting-bohr-cmq43w` and was never merged into `main`, so today's run (which starts from `main`) did not see it; I found it in the daily artifact's history while publishing. The two runs agree on headway (0.67, 95 % 0.33-1.32 then; 0.69, 0.33-1.41 today, both not significant) and **disagree on speed**: capping the rule-based AV's speed at sqrt(friction) cut its AV-involved crashes to 0.12x (0.02-0.40, 3 crashes), while today's IDM policy with the same sqrt(friction) speed scale gave 0.78x (0.39-1.53). So the benefit of slowing down depends on the AV's policy (and maybe on 0.45 vs 0.4, and on 3 crashes in one cell). That branch should be reviewed and merged, or its results copied into `main` (next step 18).

**What failed / limits.** The AV policy is the example IDM, not the rule-based AV or a learned one (the rule-based AV's headway is internal to xnet/ and was not touched); mu is given exactly, not estimated online; 24 copies per cell, one stream (seed 5), one network; the AV-hours differ by cell because slower AVs stay longer, which the rate ratio accounts for but the trip counts do not. The heterogeneity test assumes a common power slope b across streams.

**Tests**: `tests/test_daily_1114.py` (policy scales; the aware IDM equals the example policy at mu 1 and never asks for more acceleration; the hinge and heterogeneity tests on synthetic data; the stream-3 loader).

Commands: `python -m avlab.frictionaware [--quick|--plot]` (~8 min full), `python -m avlab.kneepool` (~30 s).

---

## 2026-11-13 - Is the friction knee the stop-line rule? And friction tomography: reading the road from braking

**Ideas kept** (14 candidates; [search](../results/daily/2026-11-13/search.json)): (1) count the cars in each of friction's three channels in the simulator, with a dry-road counterfactual computed on the same state, and ask which channel the crash-involved cars had just been in (next step 14); (2) friction tomography: estimate the road's friction from the braking of the fleet alone, with and without sensor noise (next step 16). Both come from one run (shared sub-result). Tools: `avlab/stopline.py`, `avlab/stopline_plot.py`.
Prior art: the dilemma zone, where a driver can neither stop before the line nor clear the junction, depends on approach speed and the maximum deceleration ([FHWA EAR 15082](https://www.fhwa.dot.gov/publications/research/ear/15082/002.cfm)), and wet pavement changes both deceleration and reaction (Rakha et al., Virginia Tech, [thesis](https://vtechworks.lib.vt.edu/server/api/core/bitstreams/625e7311-0884-49d9-ae3b-40ec6645f6bb/content)). Fleet friction maps aggregate per-vehicle friction estimates from connected vehicles ([RSS 2022](https://www.nrso.ntua.gr/rss2022/wp-content/uploads/2022/06/RSS2022_Presentation_141.pdf), [NSF PAR](https://par.nsf.gov//servlets/purl/10395516)); a patent estimates friction from a short brake pulse until ABS engages ([US 9156447](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/9156447)). I found no work that reads friction off the *fleet's* braking histogram (search snippets only).

### Pseudocode (what `avlab/stopline.py` does)

```
friction enters xnet/sim.py three times (grep): braking cap clip(acc, -9 mu, .); can_stop (commitment) uses min(4, 9 mu),
    so it is identical to the dry road for every mu >= 4/9; stoppable (overrun) uses 9 mu
for mu in 1.0 0.85 0.7 0.6 0.5 0.4: 16 copies of humans-only Oakland, calibrated drivers, seed 3 (fresh stream), warm 120 s, count 480 s
    each 0.1 s step (X.step(..., diag=True); xnet/ untouched), human moving cars (as on 2026-11-12):
        told_stop    = at a link end with a next movement, not allowed to enter, not distracted
        overrun      = told_stop & ~stoppable(mu);     fric_overrun = overrun & stoppable(mu = 1)     (would have stopped on a dry road)
        blind_commit = entered without a clear gap because ~can_stop(mu); fric_commit = blind_commit & can_stop(mu = 1)
        sat          = braking at the cap
        per slot: seconds since the car was last in each channel; crash-involved cars: in that channel within 2 s?
        per copy and per 10 s: histogram of braking in 0.05 m/s^2 bins
tomography, per copy, using the first W seconds of its city (W = 10 ... 320):
    exact:  mu_hat = (upper edge of the hardest braking bin) / 9
    noisy:  jitter every braking sample by N(0, sigma), sigma = 0.3 or 0.5 m/s^2; mu_hat = argmax over >= 3 m/s^2 of
            log(narrow Gaussian smoothing) - log(wide smoothing) (the spike at the cap over its background) / 9
    share of copies within 0.05 of the true mu
```

The noisy estimator was tuned on the 2-copy probe (seed 0): the first two versions failed there (they picked the histogram's cut at 2 m/s^2), so the full run (seed 3) is the held-out test.

### Predictions, written before the full run ([file](../results/daily/2026-11-13/predictions.md))

* P1: friction-caused overruns bend at 0.7 (log-log slope below 0.7 steeper than above by >= 1).
* P2: crash-involved cars were in a friction-caused overrun within 2 s far more often than moving cars (mu <= 0.6: enrichment lower bound > 1, share >= 10 %).
* P3 (code check): the commitment channel adds no blind entries for mu >= 0.5.
* P4: Spearman(friction-overrun rate, crash rate) >= 0.8.
* P5: exact estimator within 0.05 for >= 95 % of copies after 10 s at every mu; with 0.3 m/s^2 noise, >= 90 % by 80 s.

### Results ([stopline.json](../results/stopline/stopline.json))

| friction | 1.0 | 0.85 | 0.7 | 0.6 | 0.5 | 0.4 |
|---|---|---|---|---|---|---|
| crashes (per 1000 vehicle-h) | 8 (8.6) | 6 (6.6) | 14 (15.6) | 12 (13.2) | 22 (23.8) | 51 (56.5) |
| braking at the cap, per 100,000 moving car-steps | 145 | 199 | 285 | 395 | 588 | 1002 |
| overruns (any), per 100,000 | 9.9 | 16.2 | 26.1 | 37.5 | 56.6 | 110.8 |
| friction-caused overruns, per 100,000 | 0 | 4.1 | 12.4 | 22.6 | 40.0 | 89.9 |
| friction-caused blind commitments, per 100,000 | 0 | 0 | 0 | 0 | 0 | 0.31 |
| crash-involved human cars | 12 | 10 | 20 | 19 | 34 | 79 |

| test | result | p (Holm over P2, P4) |
|---|---|---|
| P1 overruns bend at 0.7 | **failed**: log-log slope -5.7 above 0.7 and -3.5 below (steeper *above*, from a near-zero start); no bend | - |
| P2 crash cars in a friction overrun within 2 s | **failed**: mu <= 0.6, 1 of 132 (0.8 %) vs 0.20 % of moving car-steps, enrichment 3.9 (0.55-27); any overrun 3 of 132 | 0.23 (Holm 0.23) |
| P3 no blind commitment above 0.44 | held: exactly 0 for mu >= 0.5, 0.31 per 100,000 at 0.4, 0 crash cars | - |
| P4 Spearman(overrun rate, crash rate) | held, rho 0.89, but uninformative: braking at the cap has the same rho, as both are monotone in mu | 0.019 (Holm 0.038) |
| P5 tomography | held on the held-out run: exact, 16 of 16 copies within 0.05 after 10 s at every mu; 0.3 m/s^2 noise, 14 to 16 of 16 at 10 s and 16 of 16 from 20 s; 0.5 m/s^2 noise, 11 to 16 at 10 s, 16 of 16 by 80 s | - |

![stopline](img/stopline.png)

![friction tomography GIF](img/tomography.gif)

(GIF: one copy per friction, braking with 0.3 m/s^2 sensor noise, accumulating 10 s per frame; orange is the estimate, dotted the truth.)

**The knee is not the stop-line rule, and not the commitment rule.** Cars told to stop that physically cannot do so on a slick road become more common smoothly (4 to 90 per 100,000 moving car-steps from 0.85 to 0.4), but only 1 of 132 crash-involved human cars at friction <= 0.6 had been in one in the 2 s before, while 77 of 132 (58 %) had braked at the cap, which replicates 2026-11-12's "half" on a fresh stream (17 of 42 at mu >= 0.7). The commitment rule is identical to a dry road above 0.44 by construction. So of friction's three channels only the braking cap is present before crashes, yet its rate has no bend: the knee must be in what capped braking *fails to prevent*, which this run did not measure. **Friction is easy to read from braking**: because the simulator clips braking at 9 mu, the hardest braking seen by a city's fleet gives mu exactly within 10 s, and a spike detector still finds it within 20 s with 0.3 m/s^2 sensor noise. This is easier than in reality, where braking is not clipped this cleanly (ABS, tyres, slopes). Caveats: one network, 16 copies per cell, 113 crashes; the 2 s window is a choice; the tomography uses only what the simulator logs (no measurement model beyond Gaussian noise).

**Tests**: `tests/test_daily_1113.py` (the commitment rule is dry above 4/9, stoppable is monotone in mu, both estimators recover mu on a synthetic clipped histogram, the ratio interval and the log-log slopes).

---

## 2026-11-12 - Why is there a friction knee near 0.7? Braking at the road's limit, cell by cell. And an index of results/

**Ideas kept** (14 candidates; [search](../results/daily/2026-11-12/search.json)): (1) log the braking human drivers actually do at six frictions and test whether the knee is where braking starts to hit the road's cap, 9 mu m/s^2 (next step 14); (2) a results index: every tracked `results/` file, the docs and code that mention it, orphans and broken links (next step 15). Tools: `avlab/brakedemand.py` (+ `brakedemand_plot.py`) and `avlab/resultsindex.py`.
Prior art: surrogate safety analysis compares the deceleration a conflict needs (DRAC) with the maximum the road allows (MADR); wet roads give more DRAC > MADR conflicts ([Castelo Branco group, UFC](https://repositorio.ufc.br/ri/bitstream/riufc/55714/1/2020_dis_rsm.pdf); a digital-twin study adding tyre-road friction to microsimulation finds lower minimum TTC and higher DRAC as mu falls, [arXiv 2502.09561](https://arxiv.org/pdf/2502.09561)). Here the simulator lets us count the cap being hit directly, rather than infer it from trajectories (search snippets only).

### Pseudocode (what `avlab/brakedemand.py` does)

```
for mu in 1.0 0.85 0.7 0.6 0.5 0.4: 10 copies of humans-only Oakland, calibrated drivers, seed 2 (a fresh stream), warm 120 s, count 480 s
    (one compiled vmapped run of X.step(..., diag=True); xnet/ untouched)
    each 0.1 s step, per copy:
        moving    = alive & human & not wrecked & not halted & v > 0.5 m/s     (state before the step)
        acc       = applied acceleration after the step (already clipped to a_min = -9 mu)
        histogram of -acc over braking moving cars (0.25 m/s^2 bins); saturated = acc <= a_min + 0.01
        sat_age   = seconds since this slot's car last braked at the cap (reset when the slot empties)
        involved  = diag 'crashed' & human & not already a wreck; recent = sat_age <= 1 s
per cell: saturated share (bootstrap over copies), dry-road prediction = share of mu=1.0 braking steps at or beyond 9 mu,
          enrichment = P(recent | involved) / P(recent | moving car-step) with a Katz log interval; Spearman(saturated share, crash rate)
```

### Predictions, written before the run ([file](../results/daily/2026-11-12/predictions.md))

* P1 (mechanical knee): saturated share changes < 1.5x from mu 1.0 to 0.7 and at least doubles from 0.7 to 0.5.
* P2 (no adaptation): the dry-road histogram predicts the saturated share at every mu within 2x.
* P3: crash-involved cars braked at the cap in the 1 s before far more often than moving cars (pooled mu <= 0.6, lower bound > 1).
* P4: crash rate and saturated share rank together across cells (Spearman >= 0.8).

### Results ([brake.json](../results/brakedemand/brake.json))

| friction | 1.0 | 0.85 | 0.7 | 0.6 | 0.5 | 0.4 |
|---|---|---|---|---|---|---|
| cap (m/s^2) | 9.0 | 7.65 | 6.3 | 5.4 | 4.5 | 3.6 |
| moving car-steps braking at the cap (%, 95 % CI) | 0.153 (0.148-0.158) | 0.191 (0.183-0.199) | 0.298 (0.290-0.306) | 0.396 (0.384-0.408) | 0.590 (0.574-0.603) | 0.980 (0.957-1.004) |
| observed / dry-road prediction | 1.00 | 1.06 | 1.31 | 1.36 | 1.39 | 1.58 |
| crashes (per 1000 vehicle-h) | 3 (5.3) | 2 (3.5) | 7 (12.3) | 17 (29.1) | 11 (19.2) | 30 (52.7) |

| test | result | p (Holm over P3, P4) |
|---|---|---|
| P1 knee in braking at the cap | **failed**: x1.94 from 1.0 to 0.7, x1.98 from 0.7 to 0.5; log-log slope -1.87 above 0.7 and -2.14 below (-2.05 overall) | - |
| P2 dry-road histogram predicts it within 2x | held (ratio 1.00 to 1.58), but the ratio grows as mu falls | - |
| P3 crash-involved cars at the cap within 1 s | held: mu <= 0.6, 47 of 92 (51 %) vs 1.3 % of moving car-steps, enrichment 39 (32-48); mu >= 0.7, 8 of 18 (44 %) vs 0.6 % | < 1e-10 |
| P4 Spearman(saturated share, crash rate) | held: rho 0.89 | 0.019 (Holm 0.019) |

![brakedemand](img/brakedemand.png)

![brakedemand GIF](img/brakedemand.gif)

(GIF: the braking histogram per friction; the cap moves left and the mass beyond it piles up at the cap.)

**The knee is not where braking starts to hit the road's limit.** Braking at the cap is rare (0.15 % of moving car-steps on a dry road) and grows smoothly, about mu^-2.1, with no bend at 0.7 (P1 failed). The dry-road braking histogram has a smooth tail beyond 4 m/s^2, so lowering the cap from 9 to 6.3 catches only a little more braking. What the cap does matter for is crashes: about half of the human cars involved in a crash were braking at the cap in the second before (55 of 110 over all cells), against about 1 % of moving cars in general. Hard braking just before a crash is also what a driver does when a crash is coming, so this is not proof that the cap caused them. Drivers on slick roads also end up braking at the cap more than dry-road braking predicts (1.58x at 0.4), so slick roads create harder situations, not only weaker brakes. So the knee must come from somewhere else. Friction's other channel, whether a car can still stop before a line (`stoppable`), is the next candidate. Caveats: 70 crashes in all, 10 copies per cell, so the crash rates here are noisy (0.5 lower than 0.6); the enrichment interval treats car-steps as independent and is too narrow; one network, one seed.

**Results index**: `python -m avlab.resultsindex` writes [RESULTS_INDEX.md](RESULTS_INDEX.md) (479 tracked files in 94 directories; 375 mentioned by no doc or code path, most of them written by tools through a directory variable). `--check` exits 1 if a doc links a `results/` file that does not exist. Git-ignored outputs (notebook runs) are allowed. Today: 0 broken links.

**Tests**: `tests/test_daily_1112.py` (exceedance from a histogram, the ratio interval, the per-cell summary, and the index on a throwaway git repo: citation, use, a broken link, an ignored output).

---

## 2026-11-11 - Does the friction knee replicate on a fresh random stream? And is there a speed-limit knee?

**Ideas kept** (14 candidates; [search](../results/daily/2026-11-11/search.json)): (1) a pre-registered replication of the knee at friction 0.7 (next step 12): a new humans-only run on a fresh random stream with the hinge fixed in advance; (2) a search-corrected p-value for the pooled hinge of 2026-11-10, whose F-test ignored that the hinge was picked from six positions; (3) the same corrected test on the pooled speed-limit runs (next step 13). One tool, `avlab/knee.py`.
Prior art: testing a breakpoint is Davies' problem, a nuisance parameter that exists only under the alternative (Davies 1987, *Biometrika* 74:33-43; implemented as [segmented::davies.test](https://rdrr.io/cran/segmented/man/davies.test.html)); here a parametric bootstrap of the sup statistic plays that role. Pavement studies look for friction thresholds below which crash rates rise ([FDOT BE385](https://fdotwww.blob.core.windows.net/sitefinity/docs/default-source/research/reports/fdot-be385-rpt.pdf), [FHWA 2023](https://highways.dot.gov/sites/fhwa.dot.gov/files/2023-06/FHWA%20Characterizing%20Road%20Safety%20Performance%20Using%20Pavement%20Friction.pdf)), and FDOT recommends checking such thresholds further; I found no study that confirms one out of sample (search summaries only).

### Pseudocode (what `avlab/knee.py` does)

```
model:  log E[crashes_i] = log hours_i + a + r*run_i + b*log x_i + c*max(log h - log x_i, 0)     # 'above' knee for speed limits: max(log x - log h, 0)
replicate: humans-only Oakland, 36 copies at friction 1.0 0.85 0.7 0.6 0.5, run_copies(seed=1) (earlier runs: seed 0), warm 120 s, count 600 s
fixed hinge (h = 0.7, chosen before the run): quasi-Poisson fits with and without the hinge term; LR = deviance drop / dispersion;
           one-sided p = P(N(0,1) > sign(c) sqrt(LR))
search-corrected: S = max over the hinge grid of the Poisson deviance drop vs the power law
           null: 1999 parametric bootstrap draws y* ~ Poisson(fitted power law), refit every hinge, p = (1 + #{S* >= S}) / 2000
           friction pool (152 copies, grid 0.45-0.8); speed-limit pool (196 human-only copies, x0.7-1.3, knee above 0.85 / 1.0 / 1.15)
Holm over the three primary p-values (replication fixed hinge, friction pool, speed-limit pool)
```

### Predictions, written before the run ([file](../results/daily/2026-11-11/predictions.md))

* P1: in the new run the extra slope below 0.7 is positive with one-sided p < 0.05. P2: the slope above 0.7 has a 95 % interval that includes 0.
* P3: the pooled friction hinge survives the search correction (p < 0.05). P4: the speed-limit pool shows no knee (corrected p > 0.05).

### Results ([knee.json](../results/knee/knee.json), [replicate.json](../results/knee/replicate.json))

| friction (new run, 36 copies each) | 1.0 | 0.85 | 0.7 | 0.6 | 0.5 |
|---|---|---|---|---|---|
| crashes (per 1000 vehicle-h) | 23 (8.2) | 15 (5.3) | 26 (9.4) | 39 (14.0) | 84 (29.4) |

| test | statistic | p | Holm p |
|---|---|---|---|
| new run, hinge fixed at 0.7 | extra slope 3.42 (SE 1.30; 95 % 0.86 to 5.98); slope above 0.7 -0.39 (SE 0.80) | 0.0039 (one-sided) | 0.012 |
| friction pool, hinge searched | deviance drop 9.2 at 0.7; null 95 % quantile 5.7 | 0.010 (bootstrap) | 0.020 |
| speed-limit pool, knee searched | deviance drop 1.1 at x1.0; null 95 % quantile 5.5 | 0.54 (bootstrap) | 0.54 |

![knee](img/knee.png)

![knee GIF](img/knee.gif)

(GIF: the fixed-hinge test on the new run as copies are added. The p-value is recomputed at each step, so the animation shows how the evidence builds, not an anytime-valid sequential test.)

**All four predictions held.** On a fresh random stream the crash rate is again flat from friction 1.0 to 0.7 (8.2, 5.3, 9.4 per 1000 vehicle-h; slope -0.39, SE 0.80) and then steepens. The extra slope, 3.42 (SE 1.30), is almost the same as the pooled estimate from the old runs (3.47, SE 1.08), and the one-sided p is 0.004 (Holm 0.012). The old pooled hinge also survives the correction for having searched six positions (bootstrap p 0.010 against the nominal 0.003). The speed-limit curve has no knee (p 0.54): crash rate ~ limit^4.5 (SE 0.5) across x0.7 to x1.3. So friction has a knee and speed has a power law. Caveats: the new run's own searched hinge lands at 0.85, not 0.7, because the 0.85 cell is low (15 crashes). The data say a knee somewhere in 0.7 to 0.85, not exactly at 0.7. Dry cells have 15 to 26 crashes each. This is one network, and the bootstrap assumes Poisson counts (dispersion 1.0 to 1.05).

**Tests**: `tests/test_daily_1111.py` (hinge design, a known knee recovered by the fixed test, and a bootstrap that leaves a pure power law alone but flags a planted knee).

---

## 2026-11-10 - Do AVs strike fewer road users than humans on the same roads? And is the friction cliff real?

**Ideas kept** (14 candidates; [search](../results/daily/2026-11-10/search.json)): (1) in a half-AV Oakland, compare AV and human drivers on pedestrian and bicycle strikes per vehicle-hour at friction 1.0 / 0.6 / 0.4 and at a x1.3 speed limit (merges next steps 8 and 10 of 2026-11-08); (2) pool the two human-only friction runs and test a cliff against a power law (no new simulation).
Prior art: an observational California matched case-control study finds highly automated vehicles about a third as likely to crash in rain and pedestrians in 3 % of AV crashes against 15 % for humans, though as shares and not per-mile rates ([Nature Communications 2024](https://media.springernature.com/original/springer-static/esm/art%3A10.1038%2Fs41467-024-48526-4/MediaObjects/41467_2024_48526_MOESM1_ESM.pdf), snippet only); skid-resistance studies report thresholds in wet crash rates ([Texas CRR thesis](https://tdl-ir.tdl.org/handle/2152/23567), a Spanish SCRIM threshold near 55 by Mayora and Pina, 2008, via [SWOV](https://swov.nl/en/publicatie/assessment-skid-resistance-effect-traffic-safety-under-wet-pavement-conditions)). I found no simulation study that compares AV and human strike rates inside one mixed city.

### Pseudocode (what the code does)

```
1. avlab/whocrashes.py   for (mu, s) in (1.0,1) (0.6,1) (0.4,1) (1.0,1.3):   # friction, speed-limit scale (a copy of the net dict; xnet/ untouched)
                           48 copies of Oakland, calibrated humans, p_av=0.5, warm 120 s, count 600 s (one compiled run per scale)
                           strikes = pedestrian + bicycle crashes; AV strikes = av_pedestrian + av_bicycle; AV hours = sum av_veh_s / 3600
                           AV rate = AV strikes / AV hours; human rate = (strikes - AV strikes) / (hours - AV hours)
                           ratio with exact conditional interval (binomial on the AV share); Holm over the four cells
2. avlab/frictionpool.py  per-copy (crashes, hours, friction, run) from results/friction and results/cliffcause, humans only: 152 copies, 496 crashes, 9 frictions
                           quasi-Poisson fits with a run indicator: power law, + quadratic, + hinge (best of 0.45-0.8), exponential in mu
                           F-type test of each bend against the power law; leave-one-friction-out predicted deviance
```

### Predictions, written before the runs ([file](../results/daily/2026-11-10/predictions.md))

* P1: at friction 1.0 the AV strike rate is lower than the humans' (upper bound < 1). P2: the ratio moves to 1 on slick roads (AVs do not read friction). P3: the AV advantage persists at limit x1.3.
* P4: pooled data support no cliff (no bend passes an F-test at 0.05; the power law is within 10 % of the best leave-one-out deviance). P5: the two runs' elasticities agree within 2 SE.

### Results ([who](../results/whocrashes/who.json), [pool](../results/frictionpool/pool.json))

| cell | AV strikes / all | AV rate | human rate (per 1000 vehicle-h) | ratio AV / human (95 % interval) | Holm p |
|---|---|---|---|---|---|
| friction 1.0, limit x1 | 2 / 10 | 1.2 | 3.8 | 0.32 (0.03-1.62) | 0.61 |
| friction 0.6 | 11 / 29 | 6.8 | 8.6 | 0.79 (0.34-1.77) | 1 |
| friction 0.4 | 28 / 139 | 17.4 | 52.9 | **0.33 (0.21-0.50)** | < 0.001 |
| friction 1.0, limit x1.3 | 25 / 61 | 16.0 | 17.6 | 0.91 (0.53-1.56) | 1 |

![who crashes](img/whocrashes.png)

![black box, AV crash at friction 0.4](img/whocrashes.gif)

(GIF: one AV crash on a slick road, a left-turn crash at 59 km/h closing speed; one case, not the statistic.)

**P1, P2 and P3 all failed as stated.** At friction 1.0 the ratio is 0.32 but only 10 strikes occurred, so the interval (0.03 to 1.62) includes 1. P2 failed the other way: on the slickest road (0.4) AVs still strike 3x fewer road users per vehicle-hour (28 of 139 strikes with 43 % of the hours). Instead the advantage vanishes at a x1.3 speed limit (0.91, interval 0.53 to 1.56). The 0.6 cell (0.79) sits between, with wide intervals, so the ratio is not a smooth function of friction here. Reading: whatever helps the AV (0.3 s reaction, 1.3 s headway) matters on slick roads, and a fast city makes pedestrian conflicts so frequent that it is swamped, but the data do not test that mechanism. Caveats: one network, one seed stream, 10-139 events per cell, strikes are all severities, and the AV and human drivers share the same roads but not the same decisions per vehicle (AVs have a different car-following parameter set, so this is a comparison of the two driver models, not of the real world).

**Pooled friction** (152 copies, 496 crashes): elasticity -3.05 (SE 0.17); the two runs give -2.95 (SE 0.19) and -3.69 (SE 0.48), so **P5 held** (difference 0.74, SE 0.52). **P4 failed in sample, held out of sample.** A hinge at 0.7 (flat above, extra slope -3.5, SE 1.1 below) beats the power law (F-test p = 0.003, 0.017 after multiplying by the 6 hinge positions tried; quadratic p = 0.03); but in leave-one-friction-out prediction the plain power law is best (deviance 29 against 43 for the hinge, 283 for the quadratic, 141 for an exponential), partly because held-out end points make the bends extrapolate. So: the data are flat from 1.0 to 0.7 (8.8, 12, 8.6 per 1000 vehicle-h) and then rise as friction^-3.5; a bend near 0.7 is likely, a "cliff" (step) is not, and 8-15 crashes per dry cell cannot settle it.

![pooled friction](img/frictionpool.png)

**Tests**: `tests/test_daily_1110.py` (rate ratio, Holm, hinge recovery).

---

## 2026-11-09 - Do AVs that read the road friction crash less? And where do kicked twins first diverge?

**Ideas kept** (13 candidates, short paper search; [search](../results/daily/2026-11-09/search.json)): (1) make the AV friction-aware from outside the simulator (next step 10 of 2026-11-08); (2) 24 kicked twins instead of one (next step 3). A grep showed that `xnet/sim.py` uses friction only in the braking cap `a_min = -9 x friction`: an AV keeps its 1.3 s headway and its desired speed on any road.
Prior art: friction-adaptive headway and braking thresholds are standard in patents and ACC papers ([patent 7739023](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/7739023), [friction-aware policy preprint 2605.08528](https://arxiv.org/pdf/2605.08528)); disturbance growth through intersections ([Treiber and Kesting simulator notes](https://arxiv.org/pdf/1012.4913)). I read search snippets only.

### Pseudocode

```
frictionav.py: half-AV Oakland, mu = 0.45, 16 copies per cell (same initial states), 4 cells: base | headway | speed | both
               after every X.step:  av slots:  T = max(T, 1.3/mu)   [headway, 2.9 s]   v0f = min(v0f, sqrt(mu))   [speed, 0.67]   (xnet/ untouched)
               warm 120 s, count 600 s; AV-involved crashes per AV vehicle-hour vs base: exact conditional rate ratio, Holm over 3 cells
twinkicks.py:  12 copies warmed 120 s; per mode (fastest car / random moving car) a twin with that car +3 m/s; 300 s at 1 s resolution
               displaced = alive in both and (|ds| > 1 m or other track); first other displaced car: following (same track <= 30 m) / box (kicked or it in a junction box) / other
```

### Predictions ([1](../results/daily/2026-11-09/predictions.md), [2](../results/daily/2026-11-09/predictions2.md)) and results ([frictionav](../results/frictionav/frictionav.json), [twinkicks](../results/twinkicks/twinkicks.json))

![friction-aware AVs](img/frictionav.png)

| cell | all crashes (per 1000 veh-h) | AV-involved crashes (per 1000 AV-h) | AV-involved ratio vs base (95 %), Holm p | AV mean speed |
|---|---|---|---|---|
| base | 49 (39.3) | 23 (42.0) | 1 | 16.6 km/h |
| headway 2.9 s | 41 (32.2) | 16 (28.0) | 0.67 (0.33-1.32), p 0.26 | 15.3 |
| speed x0.67 | 37 (28.6) | 3 (5.1) | 0.12 (0.02-0.40), p 1e-4 | 14.8 |
| both | 28 (21.2) | 5 (8.2) | 0.20 (0.06-0.53), p 4e-4 | 13.6 |

**P1 held, P2 failed, P3 failed.** Slowing the AVs' desired speed (or both) cuts AV-involved crashes by 80-90 %; all crashes fall to 0.54 (0.33-0.87) with both changes (unadjusted p 0.009; Holm over 3 cells 0.026). Headway alone gives 0.67 but its interval includes 1 (P2 predicted > 0.8: the point estimate is lower, so P2 failed, though it is not significant). The speed price is 11 % for the speed cell (16.6 to 14.8 km/h), 18 % for both (to 13.6), so P3 (> 15 % for the speed cell) failed. Human-involved crashes are not changed by design, so the city total falls less than the AV part.
Caveat: 3 and 5 AV crashes per cell, one network, one initial-state set, clamp values chosen once (no tuning); `finished` trips also fall (7397 to 6430 with both).

![kicked twins](img/twinkicks.png)

**Q1 inconclusive, Q2 failed.** Only 3 of 24 kicks (1 of 12 fastest-car, 2 of 12 random-car) spread to >= 25 cars within 300 s; of those, 2 began through a junction box and 1 through car-following (2/3, interval 0.09-0.99). Kicking the fastest car did not diverge more often (1/12 vs 2/12). Two random-car twins displaced 348 and 360 cars, so when a divergence happens it spreads city-wide; most +3 m/s kicks (21 of 24) never move another car in 300 s, which says the earlier single diverging twin was a lucky draw, not the typical case.

**Tests**: `tests/test_daily_1109.py`. No new GIF today (time); `img/twintrace.gif` shows the divergence mechanism.

### Next
* Tune the AV clamp: speed-only with sqrt(mu)^k, k in 0.25..1, to draw the safety-vs-speed frontier; more copies (48) per cell.
* Does an AV that slows only near pedestrian crossings keep the gain at a smaller speed price?
* 100+ kicks (cheap: 1-2 s per pair) to settle box vs following, and kick size vs divergence probability.

### Follow-up (same day): can an AV learn the friction from its own braking?

Question from the review of the first result: the clamp above was an oracle (`mu` read from the config). `avlab/frictionsense.py` asks whether it can be *measured*. xnet has one city-wide friction value that only caps braking (`a = max(a_cmd, -9 x friction)`), so the patches here are **patches in time** (1.0 -> 0.45 -> 0.7 -> 0.3 -> 1.0, 50 s ramps), not in space; spatial patches would need a per-road friction inside `xnet/sim.py`, which we do not change. Prior art on road-friction estimation from vehicle braking and slip is large (tyre-force and slip-slope methods); this is the simplest version, a cap detector, and I did not review the literature further.

```
frictionsense.py: 8 copies of half-AV Oakland, friction = mu(t) interpolated inside the scan; each second keep, per slot, the largest deceleration
                  applied by an AV moving > 1 m/s (st.acc); the estimator never sees mu
estimate(W = 30 s): f = largest deceleration of the fleet in the window; n = events within 3 % of f; n >= 3 -> mu_hat = f / 9, else only mu >= f / 9
```

Predictions ([file](../results/daily/2026-11-09/predictions3.md)) and results ([json](../results/frictionsense/frictionsense.json)):

![friction sense](img/frictionsense.png)

![friction sense animation](img/frictionsense.gif)

* **R1 held.** On slick road (mu < 0.6) the estimate is identified 87 % of the time, within 0.1 of the truth in 84 % of those seconds (median error ~0: the cap is exact).
* **R2 failed.** On dry road it is identified 88 % of the time, not < 20 %: AVs brake at the 9 m/s^2 limit often enough (emergency stops) that the floor is visible even when dry. I checked that the scripted "halted" branch (where xnet sets acc = cap) is not the source: it accounts for 1e-5 of floor events.
* **R3 failed on the fleet size.** One AV alone identifies the floor in 1.1 % of seconds (3 AVs 4 %, 10 AVs 12 %, 30 AVs 21 %); the full fleet (807 slots that were ever an AV braking) 88 %. So the information is a fleet or cloud one, not a single vehicle's.
* **Delay.** After a ramp ends the estimate needs 19 to 28 s to reach the new value going to 0.45 (median 23 s) and 16 to 19 s going to 0.3, mostly the 30 s window; ramp-downs are tracked with a lag, ramp-ups (to 0.7, 1.0) show a bound before an identified value.
* **Noise.** Adding accelerometer noise (sigma 0.2 / 0.5 m/s^2) to the recorded decelerations: the naive largest-value estimator is identified only 55 % / 23 % of slick seconds; a robust one (mean of the top 5, band 2 sigma) stays at 100 % with a bias of +0.04 / +0.11 in mu.
Caveats: the simulator's cap is exact and noise-free, which flatters the estimator; patches are temporal and city-wide; one network, 8 copies; real tyres have a slip-dependent curve, not a hard cap. **Test**: `tests/test_daily_1109.py`.

**Next:** feed the estimate back into the AV (clamp with `mu_hat` instead of `mu`) and re-run the crash comparison; spatial patches (needs per-road friction in xnet, a design change to discuss); a noise-aware floor detector (mode of the top cluster rather than top-5 mean).

*Ported on 2026-11-15 from branch `claude/exciting-bohr-cmq43w`, which was never merged into `main`; its files are now on `main` unchanged.*

---

## 2026-11-08 - What is behind the friction cliff? And do AVs flatten the speed-limit curve?

**Ideas kept** ([search](../results/daily/2026-11-08/search.json), only 8 candidates and a short search today): (1) humans-only Oakland at friction 0.7, 0.6, 0.55, 0.5, 0.45, 0.4 (12 copies each) with crashes split by type
(next step 7 of 2026-11-06); (2) speed limit x0.85 / 1.0 / 1.3 with 0 and 50 % AVs (12 copies per cell; next step 5). Prior art: skid-resistance studies find
wet-crash rates rise faster at low friction, with thresholds that vary by method ([Texas CRR thesis](https://tdl-ir.tdl.org/handle/2152/23567), [SWOV review](https://swov.nl/en/publicatie/assessment-skid-resistance-effect-traffic-safety-under-wet-pavement-conditions));
Nilsson's exponents and their weaker fit on urban roads ([ACRS](https://archive.acrs.org.au/article/nilssons-power-model-connecting-speed-and-road-trauma-does-it-apply-on-urban-roads)); I found no study of the power model in AV mixed traffic (search snippets only).

### Pseudocode (what `avlab/cliffcause.py` does)

```
cliff: for mu in 0.7..0.4: 12 copies, calibrated humans, friction=mu, one compiled run (examples._common.run_copies), warm 120 s, count 600 s
       sum the seven crash-type counters per mu; rear-end share; hinge model: grid over mu of a quasi-Poisson fit with an extra slope below the hinge
limit: for scale in .85 1 1.3: link_v *= scale (copy of the net dict); 12 copies with p_av=0 and 12 with p_av=0.5; slope of log rate on log scale per share,
       and the slope difference (interaction)
```

### Predictions (written before the runs, [file](../results/daily/2026-11-08/predictions.md))

* P1: rear-end share rises from < 35 % at friction >= 0.6 to > 50 % at <= 0.5.  * P2: a hinge between 0.5 and 0.6 with extra slope whose interval excludes 0.  * P3: half-AV elasticity smaller than humans' (interaction < 0, interval excludes 0).

### Results ([cliff](../results/cliffcause/cliff.json), [limit](../results/cliffcause/limit.json))

![cliff cause](img/cliffcause.png)

| friction | 0.7 | 0.6 | 0.55 | 0.5 | 0.45 | 0.4 |
|---|---|---|---|---|---|---|
| crashes (per 1000 vehicle-h) | 8 (8.6) | 16 (17.1) | 17 (18.4) | 30 (31.8) | 33 (34.8) | 67 (71.4) |

**All three predictions failed.** (P1) Rear-end crashes are a small part of the slick-road crashes: 21 % of crashes at friction >= 0.6 (5 of 24; the 0.7 cell alone is 4 of 8) and 6 % at <= 0.5 (8 of 130).
What grows is merge, pedestrian and, from 0.5 on, bicycle crashes (0, 0, 0, then 6, 9, 21). So the 9 x friction braking cap is not biting car-following; it is the other conflict types that get worse. (P2) On this
finer grid there is no sharp cliff: the rate climbs steadily (8.6, 17, 18, 32, 35, 71) and the best hinge (at 0.45) has an extra slope of -2.4 with SE 2.1, not distinguishable from 0; yesterday's "flat to 0.6, then 3.5x" came from a 16-copy cell with 17 crashes and is not
reproduced as a step (here 0.7 to 0.6 doubles). (P3) The half-AV city's speed-limit elasticity is 7.1 (SE 1.7) against 4.4 (SE 1.1) for humans, the opposite sign to the prediction (interaction +2.7, SE 2.0, not significant): at x1.3 both cities have 25 crashes (27.7 vs 27.5 per 1000 vehicle-h) while at x1.0 it is 1 against 6.
Caveats: 8-67 crashes per cell, one network, one seed stream; type counts per cell are small. Whether the AV planner reads the friction value is still unchecked.

**Tests**: `tests/test_daily_1108.py`. No new GIF today (the existing `img/friction_blackice.gif` shows one slick-road crash).

---

## 2026-11-07 - Which crashes make the friction cliff, and do pedestrian violators carry the speed-limit effect?

**Ideas kept** (from 13 candidates; [search](../results/daily/2026-11-07/search.json)): (1) the friction sweep again on a finer grid, crash counts split by type (next step 7);
(2) speed limit x1.0 and x1.3 with pedestrian violators on or off (next step 6). Prior art: collision risk is commonly framed as the braking a follower
*needs* against the braking the road *allows* (DRAC against maximum available deceleration, [arXiv 1810.04776](https://arxiv.org/pdf/1810.04776)); jaywalking raises conflict risk and one Seoul
study put 40 % of pedestrian fatalities on jaywalkers ([SWOV](https://swov.nl/nl/publicatie/pedestrian-crashes-during-jaywalking-can-we-afford-overlook); search snippets only, full texts not read).

### Pseudocode (what `avlab/crashmix.py` does)

```
A. for mu in 1.0 0.8 0.7 0.6 0.55 0.5 0.45 0.4 0.3: 12 copies of Oakland, calibrated humans, friction=mu, warm 120 s, count 600 s (one compiled run)
     per cell: crashes by type, vehicle-hours, rear-end closing speed (imp_rear_closing / imp_rear_n)
     single power law vs power law with one hinge (hinge tried at each interior grid value), Poisson deviance + 2 x parameters
B. for limit scale in 1.0 1.3 (net link_v *= scale): 24 copies with p_ped_violate 0.03 and 24 with 0; same protocol
     rate ratio x1.3 / x1.0 per violator setting (exact conditional interval), elasticity = ln(ratio) / ln 1.3
```

### Predictions ([written before the runs](../results/daily/2026-11-07/predictions.md)) and results

| prediction | result |
|---|---|
| A1 rear-ends carry > 50 % of the extra crashes from friction 0.6 to 0.45 | **failed**: 12 % (2.2 of 17.5 extra crashes per 1000 vehicle-h); cyclist crashes 11.9, merge 8.7, pedestrian -4.1 |
| A2 a hinge beats one power law, break at 0.5-0.6 | **failed**: best hinge at 0.8, delta AIC 2.6 (search not paid for), so no evidence for a break on this grid |
| A3 rear-end closing speed rises as friction falls | **failed**: Spearman 0.19 (p 0.65); closing speeds 2.9-6.9 m/s with no trend, from 0-26 rear-ends per cell |
| B1 no violators: pedestrian crashes at x1.3 fall by > 70 % | **point estimate held, not established**: ratio 0.23 (95 % 0.08-0.53), 7 against 31 crashes; the interval includes a 47 % fall |
| B2 limit elasticity falls below 3 without violators | **failed**: 5.2 (1.7-9.4) without violators against 5.7 (3.2-8.6) with them; crashes 6 -> 23 and 11 -> 48 |

![crash types](img/crashmix.png)

![crash types GIF](img/crashmix.gif)

Per-1000-vehicle-hour totals along the friction grid: 6.4, 4.3, 9.7, 15.9, 17.9, 34.4, 33.4, 53.8, 184 (1.0 down to 0.3). The cliff here sits between 0.55 and 0.5 (17.9 to 34.4), not between 0.6 and 0.45 as yesterday's coarser grid suggested; with 4 to 17 crashes per cell
at 0.6 and above, the location is not pinned down. The one sharp feature is the cyclist type: 0 crashes in each of the six cells from 1.0 to 0.55, then 12 at 0.5, 11 at 0.45, 15 at 0.4, 28 at 0.3. That was seen after the fact, so it is a hypothesis
(a car closing on a slow cyclist needs braking the road no longer gives; `bicycle` bundles rear-end, junction and side-swipe events with cyclists), not a finding. Rear-end closing speed is an indirect proxy for "braking needed";
the simulator does not record needed deceleration at a crash. Violators matter for pedestrian crashes (31 -> 7 at x1.3) but the speed-limit effect on all crashes survives without them, so the speed power law is not mainly a violator story.
Caveat: 11 crashes at limit x1.0 with violators here against 14 in the 2026-11-04 run (32 copies), consistent with Poisson noise. `results/crashmix/crashmix.json`.

**Tests**: `tests/test_daily_1107.py` (hinge fit finds a planted break and does not favour one for a pure power law, rate-ratio interval, type counts).

**What to try next**: (a) test the cyclist hypothesis: friction grid with `p_bike=0` (does the 0.5 jump vanish?), 9 cells x 12 copies, ~8 min; (b) a 16-copy rerun of friction 0.6, 0.55, 0.5 only to place the cliff; (c) add a needed-deceleration recorder as a read-only counter ratio outside `xnet/` (replay with `avlab.blackbox`).

*Ported on 2026-11-15 from branch `claude/exciting-bohr-e6iwkj`, which was never merged into `main`; its files are now on `main` unchanged.*

---

## 2026-11-07 - Which crashes make the friction cliff, and do pedestrian violators carry the speed-limit effect? (alternative run of the same day, from an unmerged branch)

**Ideas kept** (from 13 candidates; [search](../results/daily/2026-11-07/search.json)): (1) the friction sweep again on a finer grid, crash counts split by type (next step 7);
(2) speed limit x1.0 and x1.3 with pedestrian violators on or off (next step 6). Prior art: collision risk is commonly framed as the braking a follower
*needs* against the braking the road *allows* (DRAC against maximum available deceleration, [arXiv 1810.04776](https://arxiv.org/pdf/1810.04776)); jaywalking raises conflict risk and one Seoul
study put 40 % of pedestrian fatalities on jaywalkers ([SWOV](https://swov.nl/nl/publicatie/pedestrian-crashes-during-jaywalking-can-we-afford-overlook); search snippets only, full texts not read).

### Pseudocode (what `avlab/crashmix.py` does)

```
A. for mu in 1.0 0.8 0.7 0.6 0.55 0.5 0.45 0.4 0.3: 12 copies of Oakland, calibrated humans, friction=mu, warm 120 s, count 600 s (one compiled run)
     per cell: crashes by type, vehicle-hours, rear-end closing speed (imp_rear_closing / imp_rear_n)
     single power law vs power law with one hinge (hinge tried at each interior grid value), Poisson deviance + 2 x parameters
B. for limit scale in 1.0 1.3 (net link_v *= scale): 24 copies with p_ped_violate 0.03 and 24 with 0; same protocol
     rate ratio x1.3 / x1.0 per violator setting (exact conditional interval), elasticity = ln(ratio) / ln 1.3
```

### Predictions ([written before the runs](../results/daily/2026-11-07/predictions.md)) and results

| prediction | result |
|---|---|
| A1 rear-ends carry > 50 % of the extra crashes from friction 0.6 to 0.45 | **failed**: 12 % (2.2 of 17.5 extra crashes per 1000 vehicle-h); cyclist crashes 11.9, merge 8.7, pedestrian -4.1 |
| A2 a hinge beats one power law, break at 0.5-0.6 | **failed**: best hinge at 0.8, delta AIC 2.6 (search not paid for), so no evidence for a break on this grid |
| A3 rear-end closing speed rises as friction falls | **failed**: Spearman 0.19 (p 0.65); closing speeds 2.9-6.9 m/s with no trend, from 0-26 rear-ends per cell |
| B1 no violators: pedestrian crashes at x1.3 fall by > 70 % | **point estimate held, not established**: ratio 0.23 (95 % 0.08-0.53), 7 against 31 crashes; the interval includes a 47 % fall |
| B2 limit elasticity falls below 3 without violators | **failed**: 5.2 (1.7-9.4) without violators against 5.7 (3.2-8.6) with them; crashes 6 -> 23 and 11 -> 48 |

![crash types](img/crashmix.png)

![crash types GIF](img/crashmix.gif)

Per-1000-vehicle-hour totals along the friction grid: 6.4, 4.3, 9.7, 15.9, 17.9, 34.4, 33.4, 53.8, 184 (1.0 down to 0.3). The cliff here sits between 0.55 and 0.5 (17.9 to 34.4), not between 0.6 and 0.45 as yesterday's coarser grid suggested; with 4 to 17 crashes per cell
at 0.6 and above, the location is not pinned down. The one sharp feature is the cyclist type: 0 crashes in each of the six cells from 1.0 to 0.55, then 12 at 0.5, 11 at 0.45, 15 at 0.4, 28 at 0.3. That was seen after the fact, so it is a hypothesis
(a car closing on a slow cyclist needs braking the road no longer gives; `bicycle` bundles rear-end, junction and side-swipe events with cyclists), not a finding. Rear-end closing speed is an indirect proxy for "braking needed";
the simulator does not record needed deceleration at a crash. Violators matter for pedestrian crashes (31 -> 7 at x1.3) but the speed-limit effect on all crashes survives without them, so the speed power law is not mainly a violator story.
Caveat: 11 crashes at limit x1.0 with violators here against 14 in the 2026-11-04 run (32 copies), consistent with Poisson noise. `results/crashmix/crashmix.json`.

**Tests**: `tests/test_daily_1107.py` (hinge fit finds a planted break and does not favour one for a pure power law, rate-ratio interval, type counts).

**What to try next**: (a) test the cyclist hypothesis: friction grid with `p_bike=0` (does the 0.5 jump vanish?), 9 cells x 12 copies, ~8 min; (b) a 16-copy rerun of friction 0.6, 0.55, 0.5 only to place the cliff; (c) add a needed-deceleration recorder as a read-only counter ratio outside `xnet/` (replay with `avlab.blackbox`).

---

## 2026-11-06 - Where is the friction cliff, and a cheaper AVBench

**Ideas kept** (from 14 candidates; [search](../results/daily/2026-11-06/search.json)): (1) a friction dose-response in a human-only and a half-AV
Oakland (child of H3 and of the speed-limit run), with a black-box GIF of a crash on slick road; (2) which few AVBench scenarios predict the whole board
(follow-up of H5; no simulation, uses `results/bench/leaderboard.json`). Prior art: friction and crash risk are linked but hard to quantify, with
threshold-like behaviour reported below some skid number ([review notes via SWOV](https://swov.nl/en/publicatie/friction-measurement-methods-and-correlation-between-road-friction-and-traffic-safety),
[TRB report](https://www.nap.edu/read/23038/chapter/4); I read search snippets only); benchmark reduction by anchor points and tinyBenchmarks
([Vivek et al.](https://arxiv.org/pdf/2309.08638), [Polo et al.](https://ar5iv.labs.arxiv.org/html/2402.14992)), and a caution that rank correlation alone overstates agreement
([arXiv 2510.08730](https://arxiv.org/pdf/2510.08730v2)).

### Pseudocode (what the code does)

```
1. avlab/friction.py   for mu in 1.0 0.8 0.6 0.45 0.3, p_av in 0, 0.5:  16 copies of Oakland, Behaviour(calibrated humans, friction=mu, p_av=p_av)
                         all 160 copies in ONE compiled run (examples._common.run_copies), warm 120 s, count 600 s
                         quasi-Poisson regression (offset log vehicle-hours): slope on log mu per share, curvature (log mu)^2, slope difference between shares
                         exact conditional rate ratio (half-AV / humans) per friction, Holm-adjusted over the 5 frictions
2. avlab/minibench.py  M[driver, scenario] = av_score, 15 drivers x 18 scenarios; target = row mean
                         for k = 1..4, every k-subset: nested leave-one-driver-out (choose the subset on 14 drivers by smallest LOO RMSE of a line
                         target ~ subset mean, predict the held-out driver); compare with random k-subsets
```

### Predictions, written before the full runs ([friction](../results/daily/2026-11-06/predictions.md), [minibench](../results/daily/2026-11-06/predictions2.md))

* P1: humans-only crash rate rises as friction falls, elasticity b < -1.
* P2: a cliff: the log-rate is convex in log friction (curvature > 0, interval excludes 0).
* P3: a half-AV city is hurt more by slick roads (interaction < 0, interval excludes 0).
* P4: a 3-scenario subset chosen by nested CV gives Spearman >= 0.9 and an RMSE >= 25 % below a random 3-subset's.

### Results

| friction | humans only: crashes per 1000 vehicle-h | half AVs | rate ratio (95 % interval), Holm p |
|---|---|---|---|
| 1.0 | 8.8 (11 crashes) | 4.9 (6) | 0.55 (0.17-1.62), p 1 |
| 0.8 | 12.0 (15) | 7.9 (10) | 0.66 (0.27-1.57), p 1 |
| 0.6 | 13.8 (17) | 13.9 (17) | 1.01 (0.49-2.11), p 1 |
| 0.45 | 47.7 (59) | 45.1 (56) | 0.94 (0.64-1.39), p 1 |
| 0.3 | 176 (223) | 167 (210) | 0.95 (0.78-1.15), p 1 |

![friction](img/friction.png)

![black ice](img/friction_blackice.gif)

(GIF: a left-turning car at 37 km/h strikes a pedestrian on a slick road, friction 0.35; its peak braking, 3.2 m/s^2, is at the road's limit of 9 x 0.35 = 3.15. One crash from `avlab.blackbox`, not a statistic.)

**P1 held, P2 held, P3 failed.** Humans only: elasticity **-2.95** (SE 0.19; the rate goes as friction^-3). Curvature **+1.25** (SE 0.51, 95 % interval 0.24 to 2.25): the rate
is nearly flat from 1.0 to 0.6 (8.8 to 13.8) and then jumps 3.5x to 0.45 and 3.7x again to 0.3. The slope difference between the half-AV and the human-only city is
**-0.27** (SE 0.28), not distinguishable from 0; the half-AV city's lower crash rate in dry weather (rate ratio 0.55) is not significant at any friction after Holm
correction, and it disappears at 0.6 and below. So today's data do not say that AVs are hurt more by slick roads, only that the half-AV advantage was not seen once
friction is 0.6 or lower. Caveats: 16 copies per cell and 6 to 17 crashes per cell at friction 0.6 and above; one network; friction changes humans' and AVs' braking limit (9 x friction) but we did not check which knobs the AV's own planner reads, so "AVs do not adapt" is a hypothesis. `results/friction/friction.json`.

| scenarios in the subset | nested Spearman | nested RMSE (points) | random subset RMSE | in-sample RMSE |
|---|---|---|---|---|
| 1 | 0.83 | 15.5 | 14.8 | 9.2 |
| 2 | 0.96 | 11.6 | 11.2 | 4.6 |
| 3 | 0.94 | 8.5 | 9.1 | 3.1 |
| 4 | 0.99 | 4.8 | 8.2 | 1.8 |

![minibench](img/minibench.png)

**P4 half failed.** At 3 scenarios the nested Spearman is 0.94 (>= 0.9, held) but the RMSE is only 7 % below a random 3-subset's (8.5 against 9.1), not 25 %. Rank is cheap: the leaderboard's
score is one dominant factor (first principal component 71 % of variance, spread of the target 22 points), so even a random 3-subset has median Spearman 0.94. Predicting the *value* needs more:
a 4-scenario subset (rush_hour, squirrel_hill, downtown, cut_in when picked on all 15 drivers) has nested RMSE 4.8 against 8.2 for random (41 % lower), but the same subset was picked in 67 % of leave-one-out rounds, and in-sample RMSE (1.8) is far below nested, so selection on 15 drivers overfits.
Single scenario scores are themselves draws (2026-11-03), which sets a floor. `results/minibench/minibench.json`.

**Tests**: `tests/test_daily_1106.py` (Poisson fit recovers a known slope and slope difference, summary shapes, subset helpers).

---

## 2026-11-05 - Does a city with AVs pay less for a higher speed limit? (No measurable difference)

**Ideas kept** (from 12 candidates; [search](../results/daily/2026-11-05/search.json)): (1) repeat the speed-limit sweep with about half of the cars AVs and compare the
crash-rate elasticity, overall and by crash type (next step 5 of yesterday, merged with step 6's by-type question); (2) a zoomed black-box GIF of a
pedestrian crash at x1.3 limits. Prior art: the power model (Nilsson; Elvik) is for human traffic, and a 2025 review of speed and crash
models says mixed-traffic effects on it are neglected ([ITF, speed changes and crash risk](https://www.itf-oecd.org/sites/default/files/docs/speed-changes-crash-risk.pdf)); a standard web search found nothing on AV share and the exponent, so as far as I can tell this has not been measured.

### Pseudocode (what the code does)

```
avlab/speedlimit.py --p-av 0.5   (the saved 0 % run is unchanged)
    for scale in 0.7 0.85 1.0 1.15 1.3:   net["link_v"] *= scale;  32 copies, calibrated humans with Behaviour.p_av = 0.5 (rule-based AV under its envelope),
                                          warm 120 s, count 600 s; record crashes, vehicle-hours, by crash type
avlab/speedshare.py
    b, se   = quasi-Poisson regression of crashes on log(scale), offset log vehicle-hours, per copy, for each world
    per type: the same on the 5 scale totals, SE x sqrt(dispersion of the all-types fit)   (per-copy type counts are not stored)
    z = (b_0 - b_50) / sqrt(se_0^2 + se_50^2); two-sided p; Holm correction over the 5 comparisons (all types + 4 types with crashes at >= 3 scales)
    --gif: hunt (blackbox.hunt, new `types` filter) for a pedestrian crash with all limits x1.3, replay it, zoomed GIF
```

### Prediction, written before the full run

P1: with half the cars AVs, the elasticity is lower than 4.5 by at least 1 (the difference significant at 95 %), because AV share halves crashes in the AV-share sweep and AVs keep a longer headway. (Quick probe at x0.7 showed no visible AV effect, 5 against 4 crashes, but that is a few crashes.)

### Result

| limit | crashes, 0 % AVs | crashes, ~45 % AVs | rate per 1000 vehicle-h, 0 % | rate, ~45 % |
|---|---|---|---|---|
| x0.70 | 4 | 5 | 1.5 | 1.9 |
| x0.85 | 10 | 6 | 3.9 | 2.4 |
| x1.00 | 14 | 11 | 5.6 | 4.4 |
| x1.15 | 31 | 26 | 12.6 | 10.7 |
| x1.30 | 57 | 59 | 23.5 | 24.6 |

(AV share measured on a probe run: 41-47 % of the alive vehicles are AVs through the 12 minutes; buses, vans and cyclists are never AVs.)

![speed limit x AV share](img/speedshare.png)

**P1 failed.** Elasticity 4.5 (SE 0.6) with no AVs and **5.1 (SE 0.7)** with about half: the difference is -0.6 (p = 0.53), so the data cannot tell the two
apart and the point estimate goes the wrong way. The interval of the difference is roughly +-1.8, so an effect of 1 or less is not excluded.
By crash type (totals-based SEs, Holm over 5 comparisons, all adjusted p = 1.0): pedestrian 7.2 (SE 1.1) against 8.1 (SE 1.3); rear-end 3.9 against 1.9 (the one hint of an AV effect: p = 0.26 unadjusted); left-turn and merge are too sparse.
Pedestrian crashes at x1.3 are 38 against 41: the AVs do not remove the crashes that carry the speed effect. At the standard limit the AVs have fewer crashes (14 to 11), which is within the noise of yesterday's AV-share sweep. `results/speedlimit/speedshare.json`, `results/speedlimit/speedlimit_av50.json`.

![pedestrian crash at x1.3](img/speedshare.gif)

The GIF is one pedestrian crash with every limit x1.3 (102 s in; a car at 57 km/h three seconds before, 37 km/h at impact after braking at -9 m/s^2, hitting a pedestrian who started crossing without WALK). One example, not a sample.

**Tests**: `tests/test_daily_1105.py` (Holm, the elasticity fit recovers a known power, the comparison detects a real difference and not an absent one). Health check at the start: `tests/test_ideas.py tests/test_easy.py tests/test_examples.py` 27 passed, 1 skipped.

*Ported on 2026-11-15 from branch `claude/exciting-bohr-eetr4g`, which was never merged into `main`; its files are now on `main` unchanged.*

---

## 2026-11-05 - Does a city with AVs pay less for a higher speed limit? (No measurable difference) (alternative run of the same day, from an unmerged branch)

**Ideas kept** (from 12 candidates; [search](../results/daily/2026-11-05/search.json)): (1) repeat the speed-limit sweep with about half of the cars AVs and compare the
crash-rate elasticity, overall and by crash type (next step 5 of yesterday, merged with step 6's by-type question); (2) a zoomed black-box GIF of a
pedestrian crash at x1.3 limits. Prior art: the power model (Nilsson; Elvik) is for human traffic, and a 2025 review of speed and crash
models says mixed-traffic effects on it are neglected ([ITF, speed changes and crash risk](https://www.itf-oecd.org/sites/default/files/docs/speed-changes-crash-risk.pdf)); a standard web search found nothing on AV share and the exponent, so as far as I can tell this has not been measured.

### Pseudocode (what the code does)

```
avlab/speedlimit.py --p-av 0.5   (the saved 0 % run is unchanged)
    for scale in 0.7 0.85 1.0 1.15 1.3:   net["link_v"] *= scale;  32 copies, calibrated humans with Behaviour.p_av = 0.5 (rule-based AV under its envelope),
                                          warm 120 s, count 600 s; record crashes, vehicle-hours, by crash type
avlab/speedshare.py
    b, se   = quasi-Poisson regression of crashes on log(scale), offset log vehicle-hours, per copy, for each world
    per type: the same on the 5 scale totals, SE x sqrt(dispersion of the all-types fit)   (per-copy type counts are not stored)
    z = (b_0 - b_50) / sqrt(se_0^2 + se_50^2); two-sided p; Holm correction over the 5 comparisons (all types + 4 types with crashes at >= 3 scales)
    --gif: hunt (blackbox.hunt, new `types` filter) for a pedestrian crash with all limits x1.3, replay it, zoomed GIF
```

### Prediction, written before the full run

P1: with half the cars AVs, the elasticity is lower than 4.5 by at least 1 (the difference significant at 95 %), because AV share halves crashes in the AV-share sweep and AVs keep a longer headway. (Quick probe at x0.7 showed no visible AV effect, 5 against 4 crashes, but that is a few crashes.)

### Result

| limit | crashes, 0 % AVs | crashes, ~45 % AVs | rate per 1000 vehicle-h, 0 % | rate, ~45 % |
|---|---|---|---|---|
| x0.70 | 4 | 5 | 1.5 | 1.9 |
| x0.85 | 10 | 6 | 3.9 | 2.4 |
| x1.00 | 14 | 11 | 5.6 | 4.4 |
| x1.15 | 31 | 26 | 12.6 | 10.7 |
| x1.30 | 57 | 59 | 23.5 | 24.6 |

(AV share measured on a probe run: 41-47 % of the alive vehicles are AVs through the 12 minutes; buses, vans and cyclists are never AVs.)

![speed limit x AV share](img/speedshare.png)

**P1 failed.** Elasticity 4.5 (SE 0.6) with no AVs and **5.1 (SE 0.7)** with about half: the difference is -0.6 (p = 0.53), so the data cannot tell the two
apart and the point estimate goes the wrong way. The interval of the difference is roughly +-1.8, so an effect of 1 or less is not excluded.
By crash type (totals-based SEs, Holm over 5 comparisons, all adjusted p = 1.0): pedestrian 7.2 (SE 1.1) against 8.1 (SE 1.3); rear-end 3.9 against 1.9 (the one hint of an AV effect: p = 0.26 unadjusted); left-turn and merge are too sparse.
Pedestrian crashes at x1.3 are 38 against 41: the AVs do not remove the crashes that carry the speed effect. At the standard limit the AVs have fewer crashes (14 to 11), which is within the noise of yesterday's AV-share sweep. `results/speedlimit/speedshare.json`, `results/speedlimit/speedlimit_av50.json`.

![pedestrian crash at x1.3](img/speedshare.gif)

The GIF is one pedestrian crash with every limit x1.3 (102 s in; a car at 57 km/h three seconds before, 37 km/h at impact after braking at -9 m/s^2, hitting a pedestrian who started crossing without WALK). One example, not a sample.

**Tests**: `tests/test_daily_1105.py` (Holm, the elasticity fit recovers a known power, the comparison detects a real difference and not an absent one). Health check at the start: `tests/test_ideas.py tests/test_easy.py tests/test_examples.py` 27 passed, 1 skipped.

*Ported on 2026-11-15 from branch `claude/exciting-bohr-eetr4g`, which was never merged into `main`; its files are now on `main` unchanged.*

---

## 2026-11-04 - A power law for speed limits, and anatomy of a diverging twin

**Ideas kept** (from 14 candidates; [search](../results/daily/2026-11-04/search.json)): (1) scale every speed limit of Oakland and fit the crash
rate's power of the limit (next step 5 of yesterday); (2) trace the one twin that diverged after a 3 m/s kick, to find how the
disturbance spreads (next step 3). Prior art: Nilsson's power model puts the exponent at 2 for injury crashes, 3 for serious
and 4 for fatal ones, and later work (Elvik 2009, 2013) finds lower, speed-dependent exponents
([Elvik, TOI](https://toi.brage.unit.no/toi-xmlui/bitstream/11250/2602719/2/Elvik_10.1016_j.aap.2012.07.012.pdf),
[ITF](https://www.itf-oecd.org/sites/default/files/docs/speed-changes-crash-risk.pdf); I did not retrieve the exact 2009 values).
Perturbation growth in car-following models is classic traffic physics (e.g. [chaos in traffic flow models](https://arxiv.org/pdf/chao-dyn/9812006)).

### Pseudocode (what the code does)

```
1. avlab/speedlimit.py   for scale in 0.7 0.85 1.0 1.15 1.3:
                           net["link_v"] *= scale                 # a copy of the net dict; xnet/ is untouched
                           32 copies of Oakland, calibrated humans, warm 120 s, count 600 s -> crashes, vehicle-hours, vehicle-km
                         quasi-Poisson regression (offset log vehicle-hours) of crashes on log(scale), per copy
2. avlab/twintrace.py    copy 9 of the 16-copy twin experiment; warm 120 s; kick the fastest car of the twin by +3 m/s
                         run both for 600 s in 1 s steps, recording alive / track / arc position / speed per slot
                         displaced = alive in both and (|ds| > 1 m or another track); first[v] = first second displaced
                         parent(v) = nearest already-displaced vehicle on v's track within 30 m, else none
                         doubling time = 1 / slope of log2(#displaced) over the stretch where it goes from 4 to half its maximum
```

### Predictions, written before the full runs

* P1 (speed limits): the crash rate rises with the limit with elasticity b >= 2 (lower 95 % bound above 0), although mean speed rises less than the limit because the city is congested. (Quick probe: mean speed 18.6 -> 22.8 km/h for x0.7 -> x1.3.)
* P2 (twin): the kick spreads first through car following: the first other vehicle displaced is on the kicked car's track. (The doubling time came from the first full run, so it is not a prediction.)

### Results

| limit | crashes | vehicle-h | crashes per 1000 vehicle-h | mean speed (km/h) | trips finished |
|---|---|---|---|---|---|
| x0.70 | 4 | 2646 | 1.5 | 14.1 | 13,124 |
| x0.85 | 10 | 2545 | 3.9 | 15.1 | 14,143 |
| x1.00 | 14 | 2489 | 5.6 | 15.7 | 14,626 |
| x1.15 | 31 | 2452 | 12.6 | 16.0 | 14,931 |
| x1.30 | 57 | 2425 | 23.5 | 16.3 | 15,226 |

![speed limits](img/speedlimit.png)

**P1 held.** Crash rate against the limit: elasticity **b = 4.5** (SE 0.6; 95 % interval 3.4 to 5.7, dispersion 1.0), well above 2
and consistent with 4. A 30 % higher limit raises mean speed by 4 % (15.7 to 16.3 km/h) and finished trips by 4 %, but crashes per
vehicle-hour by 4.2x. Pedestrian crashes carry most of it: 5 at x1.0 and 38 at x1.3 (of 14 and 57 crashes in total). Caveats:
the counts are small (116 crashes in all), one network (Oakland), crashes are all severities (Nilsson's 2 to 4 are for injury classes),
and the fit against measured mean speed (b = 10.3, SE 1.9) is not comparable because mean speed barely moves in a congested city.
`results/speedlimit/speedlimit.json`.

![twin trace](img/twintrace.png)

![twin trace GIF](img/twintrace.gif)

**P2 failed.** After the kick the first other vehicle is displaced at 32 s, *not* on the kicked car's track: the kicked car was in a
junction box, and the displaced car was on another track (1.6 m and 1.7 m/s off; the code does not say which rule fired, so "a conflict or gap-acceptance effect" is a reading, not a measurement). The second, at 51 s, is
off by 140 m, which is a different decision (a turn or a gap), not a slow drift; 3 cars are displaced at 60 s, 59 at 300 s, 514 of 656
at 600 s, a doubling time of **54 s**. Of 571 displaced vehicles, 126 had a displaced vehicle within 30 m on their own track, 445 did not:
the spread is mostly through junctions and discrete decisions, not through queues. One twin, one kick: this explains one divergence,
not all. `results/twintrace/trace.json`.

**Tests**: `tests/test_daily_1104.py` (Poisson fit recovers a known elasticity, displacement and parent logic on toy data).

---

## 2026-11-03 - Twin cities: is the simulator chaotic, and what moved the leaderboard?

**Ideas kept** (from 16 candidates; [search](../results/daily/2026-11-03/search.json)): (1) twin-run test of sensitive dependence on initial
conditions; (2) its child: AVBench scores of the rule-based AV under the same nudges. Both test one explanation from
[FIXES.md](FIXES.md#14-the-leaderboard-does-not-reproduce-across-hardware): "floating-point differences flip rare events".
Prior art: sensitive dependence is the definition of chaos (Lorenz 1963); traffic models with car following are known to be
stable or unstable depending on parameters (string stability of IDM, e.g. Treiber and Kesting, *Traffic Flow Dynamics*, 2013); the
non-determinism of GPU numerics is documented for deep learning (e.g. Nagarajan et al., *Deterministic implementations for reproducibility in deep reinforcement learning*, 2018). (No web search was run today: the search tools were not used; these are cited from memory and should be checked before quoting.)

### Pseudocode (what `avlab/twins.py` does)

```
A. for each of 16 seeds: warm Oakland (calibrated humans) 120 s; twin = a copy of the state
   nudge the twin: one car +1 mm/s | one car +3 m/s (the fastest car) | every car +1 mm/s | the simulator's random key re-keyed (fold_in)
   run both 600 s in 20 s steps (same code, same everything else)
   displaced(t) = share of vehicles alive in both whose arc position differs by > 1 m (or on another track)
   at the end: same crash count? same trips finished?
B. rule-based AV on AVBench scenarios nominal, rush hour, red runners, wet road (8 copies, 300 s warm, 180 s scored), from the
   leaderboard's warm state, under: as published | every car +1 mm/s | every car +1 m/s | the state's random key re-keyed
   (avrl.bench.runner got `kick`, `restream`, `seed`, `key_seed`; defaults reproduce the leaderboard run exactly)
```

### Predictions, written before the full runs (after a 4-copy probe, so P1 was already half-known)

* P1: nudges of 1 mm/s (one car or every car) displace < 1 % of vehicles at 10 min, and >= 90 % of twins keep the same crash count and trips; the same nudges change no AVBench score by more than 1 point.
* P2: a new random stream decorrelates the city (> 50 % displaced within 1 min, the same crash count in < 60 % of twins) and moves AVBench scores by >= 10 points on average.

### Result

| nudge | displaced at 1 / 5 / 10 min | twins with any displacement | same crash count | same trips |
|---|---|---|---|---|
| one car + 1 mm/s | 0 / 0 / 0 % | 0 of 16 | 16 / 16 | 16 / 16 |
| every car + 1 mm/s | 0.02 / 0 / 0 % | 0 of 16 | 16 / 16 | 16 / 16 |
| one car + 3 m/s | 0.1 / 0.7 / 4.9 % | **1 of 16** (79 % of its vehicles) | 16 / 16 | 15 / 16 |
| new random stream | **71 / 99 / 99.9 %** | 16 of 16 | 7 / 16 | 0 / 16 |

![twins](img/twins.png)

AVBench, rule-based AV, one run each from the leaderboard's warm state (`results/twins/bench.json`):

| scenario | as published | every car +1 mm/s | every car +1 m/s | new random stream |
|---|---|---|---|---|
| nominal | 72.5 | 72.5 | 60.1 | 90.3 |
| rush hour | 92.0 | 92.0 | 91.9 | 78.8 |
| red runners | 91.0 | 91.0 | 90.4 | 61.2 |
| wet road | 26.2 | 26.2 | 26.1 | 26.5 |
| mean absolute change | | 0.01 | 3.3 | **15.3** |

![bench](img/twins_bench.png)

![twin cities GIF](img/twins.gif)

(The GIF shows seed 0, where the +3 m/s twin stays in step: the 1-in-16 divergence is not that one.)

**Both predictions held.** The simulator is **not chaotic at rounding scale**: a nudge of a thousandth of a metre per second to
every car leaves no vehicle displaced by a metre in ten minutes and no AVBench score changed (0 of 16 twins diverged: 95 % upper
bound 21 %). A large kick to one car does cascade sometimes (1 of 16, 95 % interval 1-28 %), so sensitive dependence exists, but
rarely. A different random stream changes everything, and moves a rule-based AV's scenario score by 15 points on average
(+17.9, −13.2, −29.7, +0.3), the same size as the CPU-versus-GPU drift in FIXES.md #14 (core means moved 8; single scenarios up to 75).
A 1 m/s kick to every car, far above rounding, moved one scenario (nominal) by 12 points and the others by under 1.

**What it means.** Per-scenario scores are draws from a wide distribution, not constants, and a hardware change matters through
whatever re-rolls the random stream, not through rounding. That is consistent with the drift but does not prove its cause: the
GPU run's generator was not recorded (next step 1). The practical rule is the one already in the README: read means over scenarios
and rankings, and put an interval on any single score.

**What failed.** The first version of the "new random stream" condition changed `key_seed`, which only reaches a *learned* policy;
the rule-based AV and the humans draw from the simulator state's own key, so the four scores came back identical and the condition
did nothing. It was caught by the null result, fixed with `restream` (re-keying the state), and rerun; only the fixed numbers are
reported above. Limits: 16 twin pairs and one AVBench run per cell (a single scenario score is itself a draw), one city, one nudge
location rule (the fastest car), and "displaced" uses a 1 m threshold, so sub-metre differences are not counted.

Commands: `python -m avlab.twins` (~3 min), `python -m avlab.twins --bench` (~10 min), `python -m avlab.twins --plot`; test: `tests/test_twins.py`.

## 2026-11-02: the butterfly effect, and how long you must watch a car

Health check at the start: `tests/test_ideas.py`, `test_easy.py`, `test_examples.py` passed (27 passed, 1 skipped).

### 1. How big a nudge changes the day? (`python -m avlab.butterfly`, ~6 min)

Why: [FIXES.md #14](FIXES.md#14-the-leaderboard-does-not-reproduce-across-hardware) found that AVBench scores re-roll on other hardware. If the simulator
were chaotic, a floating-point difference would be enough.

```
for 10 worlds (own key each): warm up 90 s
    make twins of the state: one car moved by eps, or every live car moved by eps * N(0,1) metres; eps in {0 (control), 1 mm ... 1 m}
run all twins 8 min with the same random numbers (same key)
every 2 s: diverged = share of slots, alive in either run, whose alive flag / track / position (> 1 m) differ;  spread = mean |ds|
end: |speed(twin) - speed(original)| / |speed(world a) - speed(world b)|  ("memory ratio": 0 = same day, 1 = unrelated day)
```

Prediction 1 (the simulator is chaotic: a 1 mm nudge to one car reaches >10 % divergence in 5 min) was **falsified** by the quick run:
the nudge never grew. Prediction 2 was written after that, before the full run (see `prediction_butterfly.md`): there is a threshold,
at or below 1 cm nothing happens (memory ratio < 0.05), at ~1 m the day changes (ratio > 0.5, crash count changed in at least half the worlds).

| nudge (8 min, 10 worlds) | mean distance at the end | worlds with 10 % of vehicles diverged | memory ratio [95 %] | crash count changed |
|---|---|---|---|---|
| 1 car, 1 mm | 0 | 0 / 10 | 0.000 | 0 / 10 |
| every car, 1 mm | 1.7e-9 m | 0 / 10 | 0.000 | 0 / 10 |
| every car, 1 cm | 0.12 m | 1 / 10 | 0.003 [0.00, 0.01] | 0 / 10 |
| every car, 10 cm | 8.5 m | 9 / 10 (median 157 s) | 0.15 [0.06, 0.33] | 3 / 10 |
| every car, 1 m | 25 m | 10 / 10 (median 2 s) | 0.74 [0.47, 1.40] | 5 / 10 |

Prediction 2 holds (0.003 < 0.05; 0.74 > 0.5; 5 of 10 is "at least half"). The result in two sentences: **the simulator damps
nudges of a millimetre (they vanish, to float precision) and is sensitive from about 10 cm, so the 1e-5 relative differences between a CPU and a GPU
would not by themselves change a day; the drift of FIXES #14 must come from somewhere else** (different random streams between library
versions, or rare discrete events decided by a threshold), which this test cannot tell apart. Limits: 10 worlds, mean 0.5 crashes per
world in 8 minutes, so the crash column has little power; one network (Oakland); only positions were nudged.

![butterfly](img/butterfly.png) ![butterfly gif](img/butterfly.gif)

Prior art: the literature on car-following stability finds that small perturbations dissipate in stable regimes (e.g. [arXiv 2106.15863](https://arxiv.org/pdf/2106.15863));
I found no paper measuring sensitivity to initial conditions in a full-city microsimulator.

### 2. How long must you watch a car to know it is an AV? (`python -m avlab.watchtime`, ~15 min)

```
record 4 copies x 8 min of the city (30 % AVs); keep car trips >= 60 s  (~2,800 trips per driver)
for window w in {3, 5, 10, 20, 40, 60} s: cut every trip into non-overlapping windows; 8 kinematic features per window (as avlab.turing)
logistic regression, 4-fold cross-validation by copy -> AUC; 95 % interval by resampling whole trips
```

Prediction (`prediction_watchtime.md`): PPO < 0.70 at 3 s and > 0.85 at 60 s, rising at every step; rule-based AV < 0.65 everywhere;
IDM above PPO at 3 s. **Three of four held; the 60 s value did not** (0.80, not 0.85; the whole-trip AUC of 0.88 uses longer trips).

| window | rule-based AV | bundled PPO | IDM (T = 1.5 s) |
|---|---|---|---|
| 3 s | 0.522 [0.514, 0.530] | 0.632 [0.628, 0.636] | 0.640 [0.633, 0.647] |
| 10 s | 0.527 [0.518, 0.536] | 0.648 [0.642, 0.653] | 0.675 [0.668, 0.683] |
| 60 s | 0.563 [0.549, 0.578] | 0.796 [0.786, 0.807] | 0.756 [0.741, 0.769] |

Result in two sentences: a few seconds of driving already give a weak signal for PPO and IDM (AUC 0.63-0.64), and recognisability keeps rising up to a
minute; the rule-based AV is never better than 0.56, so it is practically invisible by these eight features. The intervals resample trips but
the windows of a trip share a world, so they are somewhat too narrow.

![watchtime](img/watchtime.png)

Prior art: Maresca et al., [Are you a robot? Detecting autonomous vehicles from behavior analysis (ICRA 2024)](https://arxiv.org/abs/2403.09571), report that
performance depends on history length, with real driving data.

### 3. Added on request: exposure bias in a world model (`python -m wmplan.exposure`, ~12 min after `python -m wmplan.data`)

Inspired by the Waymo "World Modeling, Simulation" role (autoregressive exposure-bias mitigation such as Self-Forcing, stable long-horizon,
action-conditioned rollouts). The smallest honest version in this repo: a one-AV scene model on the 28-feature observation and the 2-d action
from `wmplan/data.py` (320 k training windows, 42 k windows from a held-out city copy), compared on open-loop 15-step (3 s) rollouts.

```
model (same in all variants): x_{t+1} = x_t + g(x_t, u_t), g a 2-hidden-layer MLP (192), standardised features
TF        loss on one step from the true x_t at each of the 15 steps
TF+noise  the same with N(0, 0.15^2) noise added to the input x_t
SF-stop   unroll 15 steps on the model's own output, loss at every step, gradient stopped between steps
SF        the same unroll, gradient through all 15 steps (backprop through time)
1000 Adam steps (batch 512) x 3 seeds per variant; evaluate open-loop from the true x_0 with the logged actions, RMSE per step
```

Prediction (`results/daily/2026-11-02/prediction_exposure.md`, written after a 300-step quick run): TF has the lowest one-step error; SF's
step-15 error is at least 10 % lower than TF's with non-overlapping seed ranges; TF+noise does not close the gap; SF-stop lands between or equal. **All held.**

| variant | step 1 (0.2 s) | step 5 (1 s) | step 15 (3 s), mean [min, max over 3 seeds] |
|---|---|---|---|
| hold the scene (no model) | 0.327 | | 0.867 |
| TF | **0.212** | 0.465 | 0.824 [0.784, 0.868] |
| TF+noise | 0.231 | 0.471 | 0.792 [0.787, 0.798] |
| SF-stop | 0.239 | 0.436 | 0.638 [0.632, 0.642] |
| SF | 0.247 | **0.429** | **0.626** [0.624, 0.627] |

Result in two sentences: the teacher-forced model wins one step (0.212 vs 0.247) but barely beats holding the scene after 3 s (0.824 vs 0.867), while
training on its own rollouts cuts the 3 s error by 24 % (0.626 vs 0.824) at a 17 % cost in one-step error; the gradient through time adds only a
little over stopping it (0.626 vs 0.638, ranges do not overlap). Limits: a feed-forward model on 28 hand-made features, three seeds, one held-out city copy, standardised RMSE
rather than a task metric (planning or crash prediction was not re-tested), and the TF seed spread is wide at step 15 (0.78 to 0.87).

![exposure](img/exposure.png)

#### Ablation: how long must the self-rollout be? (`python -m wmplan.exposure --ablate`, ~4 min)

Same data, 1000 steps, 3 seeds, same held-out evaluation; self-forcing trained on the first K steps of each window (K = 1 is teacher forcing, K = 15 is the full SF above).
Prediction (`prediction_ablation.md`, before running): the 3 s error falls monotonically with K, at least 70 % of the TF-to-SF gain is reached at K = 5, and one-step error rises with K.
**Two of the three parts failed.**

| K (trained unroll) | step 1 (0.2 s) | step 5 (1 s) | step 15 (3 s), mean [min, max] |
|---|---|---|---|
| 1 (teacher forcing) | **0.212** | 0.465 | 0.824 [0.784, 0.868] |
| 3 | 0.227 | 0.419 | **2.585** [1.097, 4.170] |
| 5 | 0.230 | **0.395** | 0.756 [0.752, 0.761] |
| 8 | 0.235 | 0.401 | 0.684 [0.678, 0.690] |
| 15 | 0.247 | 0.429 | **0.626** [0.624, 0.627] |

One-step error does rise with K (held). The 3 s error is not monotone: K = 3 is the best or near-best model out to the length it trained on, then **diverges** (2.6, 3x worse than teacher forcing, and
the seeds disagree by a factor of 4), so a self-rollout shorter than the deployment horizon can be worse than none. And K = 5 gets only 34 % of the gain (0.068 of 0.198), not 70 %: the gain keeps growing up
to the full horizon. Limits: 3 seeds, one K per value, no K above the 15-step window, and K = 3's seeds are too few to say how often it diverges.

![ablation](img/exposure_ablation.png)

Prior art: Self-Forcing for autoregressive video diffusion trains on the model's own rollouts (Huang et al. 2025, [arXiv 2506.08009](https://arxiv.org/abs/2506.08009)); input-noise augmentation and scheduled sampling are the older fixes.
Files: `wmplan/exposure.py`, a test in `tests/test_daily.py`, `results/wmplan/exposure.json`.

### What changed in the repo
`avlab/butterfly.py`, `avlab/watchtime.py`, `wmplan/exposure.py`, `tests/test_daily.py` (4 tests); `results/butterfly/`, `results/watchtime/`, `results/daily/2026-11-02/`;
`docs/img/butterfly.{png,gif}`, `docs/img/watchtime.png`. Nothing in `xnet/` changed.

### What to try next (running list)
1. Find what does re-roll a score across platforms: run the butterfly twins with the *speed* and the gap-acceptance random draws nudged, and with a
   different JAX version's random stream; the nudge test says positions alone are not it.
2. Butterfly with more worlds (50+) on a crash-dense scenario, so the crash column has power; locate the 1 cm - 10 cm threshold precisely.
3. Watch time with richer features (stop-and-go counts, headway to the leader) and a sequence model; does the rule-based AV stay invisible?
4. Trip-level discriminator for the human-like reward ([FIXES.md #9](FIXES.md#9-driving-like-people-the-av-turing-test-attempted-twice)).
5. Seeds per AVBench scenario with intervals (a GPU job).
6. Make the short-unroll divergence (K = 3) a test: 10+ seeds, and does a curriculum on K (3 -> 15) or a stability penalty fix it?
7. Does the self-forced scene model plan better? Swap it into the v2 planner and re-run the crash-aversion test; try a sequence model and a longer horizon, where the TF model should fall behind "hold the scene".

---

## Before 2026-11-02: three days that never reached the repository

The pushes of these days were refused (403), so their code and result files are not here and the numbers cannot be reproduced from this
repository. They were copied on 2026-12-24 from the "av_world daily" page. Later entries redo most of the friction work.

### 2026-11-01 - Friction dose-response, humans only and half AVs
Oakland, 8 friction levels, 24 copies x 10 min each. A hinge fits better than a line: knee at 0.65 (humans only) and 0.60 (half AVs), likelihood-ratio
44.7 and 52.3, p < 1e-10. Crash rate at friction 0.3 against dry: 18.7x (11.4 to 30.7). The prediction that the AV advantage shrinks on slick
roads was not supported (trend +0.29 +- 0.33 per unit of friction lost, p 0.38). Also a black-box replay of a pedestrian crash on ice.

### 2026-10-31 - Which knobs move crashes, and when do AVs halve them?
A Sobol design of 512 points over 14 knobs (191 crashes in 15,228 vehicle-hours, quasi-Poisson regression, Holm over 14). Rate ratio over the knob's
range: pedestrian violations 3.00 (1.84 to 4.89), pedestrian volume 2.15 (1.32 to 3.51), friction 0.33 (0.19 to 0.56, from 0.5 to 1.0). The other 11
could not be told from no effect. Crashes halve at 78 % AVs in an exponential fit, with an interval from 51 % to never.

### 2026-10-30 - Friction for humans and an all-AV city, and a cheaper AVBench
7 friction levels, 40 copies x 5 min. Friction 1.0 to 0.3 raised crashes 43x for humans and 41x for AVs; at 0.3 AVs had 0.66x (0.54 to 0.80) the
human rate, so the prediction that AVs climb more steeply failed. Three AVBench scenarios picked on 14 drivers predicted the fifteenth no better than
random ones (rho 0.87 against 0.91).
