# 2026-12-12 predictions (written before the full runs; only the --quick run, 4 copies per arm at seed 5, was seen)

Tool: `avlab.linkmask.set_limit(net, mask, kmh)` changes the speed limit on chosen links; `avlab.fogbank.run(limits=...)`
applies it to both arms. Experiment: `avlab.speedcause`, same masks, seed and setup as 2026-12-11 (`avlab.fogspeed`,
96 copies per arm, 120 s warm-up + 600 s, sight 40 m). Fs = 158 links at 40 km/h (18425 m), Ff = 16 links at 56-64 km/h.

- Run "raise": the limit on Fs is 56 km/h in both arms. Run "lower": the limit on Ff is 40 km/h in both arms.
- Base: the 2026-12-11 counts in results/fogspeed/fogspeed.json (RR(Fs) 1.27, RR(Ff) 7.58).

**H1.** On the raised links, fog raises the crash rate: RR_raise(Fs) = lambda_bank / lambda_clear > 1.
Exact conditional Poisson test, two-sided p < 0.05. Expected RR about 4, with about 15-25 clear crashes on Fs; for r = 2.5
the needed k is 2 (2.8)^2 / (ln 2.5)^2 = 19 per arm, and the bank arm will have more, so power is at least 0.8 for r >= 2.5.

**Secondary (Holm over 2, alpha 0.05).**
- S1: RR_raise(Fs) / RR_base(Fs) > 1 (raising the limit creates a fog excess where there was none). Expected about 3, power about 0.65.
- S2: RR_lower(Ff) / RR_base(Ff) < 1 (lowering the limit on fast links removes most of their fog excess). Expected about 0.2, power about 0.9.
Test for both: Fisher's noncentral hypergeometric at the exposure odds ratio (`avlab.fogspeed.interaction_test`), two-sided.

Success = H1 meets its bar. If H1 holds and S2 rejects, speed (not the corridor) is the cause in this simulator.
