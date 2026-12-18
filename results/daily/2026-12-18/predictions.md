# 2026-12-18 predictions (written before the main run)

Capability: `avlab.crashlog` rows now carry the other party of each rear-end crash (the leader the striker ran into: slot,
AV flag, kind, speed). Tool: `avlab.whohit`.

Setting: Oakland, calibrated drivers, `p_av` = 0.5 (rule-based AVs, the simulator's default AV), human sight 25 m
(`Behaviour.sight`, humans only; the AVs see as usual), 96 copies, seed 18, 120 s warm-up, 600 s measured, one compiled
program. Sight 25 m because a dry clear city gives about one rear-end per 8 copies x 300 s (probe), too few to test.
Sizing probe: 8 copies, 300 s, seed 99, sight 25 m: 6 rear-end rows (pair split not looked at before writing this).

Let n[a,b] be rear-end crashes with striker type a and struck type b (H = every non-AV vehicle, A = AV).

H1 (primary): s = n[H,A] / (n[H,A] + n[A,H]) > 1/2. Exact two-sided binomial test against 1/2, bar p < 0.05.
Expected s about 0.8. Expected about 0.75 rear-end rows per copy -> ~70 rear-ends, ~35 mixed pairs; with n = 35 and
s = 0.75 the power of the two-sided binomial test at 0.05 is about 0.9.

Secondary (Holm over 2):
- S1: rear-ended rate of AVs per AV-hour / rear-ended rate of humans per human-hour > 1 (expected ~1.5). Exact conditional Poisson test.
- S2: striker rate of AVs per AV-hour / striker rate of humans per human-hour < 1 (expected ~0.2).

Falsified if: s <= 0.5 or p >= 0.05 for H1.
