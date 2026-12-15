# 2026-12-15 predictions (written before the full run of `python -m avlab.vslwho`)

Capability: `Behaviour.vsl_comply_fast` (default 0 = off). With it on, the human drivers who ignore the variable limit are the
fastest ones: a driver ignores when the quantile of its desired-speed factor, $u = (v_{0f} - 0.9)/0.3$ with
$v_{0f} \sim U(0.9, 1.2)$, is at least the compliance $c$. The share who ignore is still $1 - c$.

Setup: Oakland, masks of 2026-12-11 (Ff = 16 links at 56-64 km/h, Fs = 158 matched 40 km/h links), fog bank (sight 40 m) on
Ff | Fs, VSL mask = Ff, vsl = 40 km/h, $c = 0.75$. Two arms in one compiled program, 112 copies each, seed 15, 120 s warm-up
+ 600 s: rand (random 25 % ignore, the 2026-12-14 model) and fast (fastest 25 % ignore).
$\lambda_a(R) = k_a(R)/t_a(R)$, crash events per vehicle-hour on region R.

**H1.** $\mathrm{RR} = \lambda_\text{fast}(F_f)/\lambda_\text{rand}(F_f) > 1$, exact conditional Poisson test, two-sided $p < 0.05$.

Expected effect. If a driver's fog crash rate scales as $v_{0f}^b$, then
$\mathrm{RR} = E[v^b \mid v \text{ in top } 25\,\%]/E[v^b]$ = 1.45 at $b = 4$ and 2.12 at $b = 10$ (`avlab.vslwho.expected_rr`).
$b \approx 10$ is what 2026-12-13 implies (61 vs 1 crashes between about 60 and 40 km/h: $\ln 61/\ln 1.5 \approx 10$).
Prediction: RR about 2. Expected counts: rand about $13 \cdot 112/48 \approx 30$ events (c75 on 2026-12-14), fast about 60.
Power: SE of $\log \mathrm{RR} \approx \sqrt{1/30 + 1/60} = 0.22$, so power about 0.9 at RR 2.1 and about 0.35 at RR 1.45.
The test is powered for the steep-dose prediction only; a null result would say the dose is shallow ($b \lesssim 4$).

**Secondary, Holm over 2** (not counted for success): S1 the same ratio on the whole city; S2 on Fs (expected about 1, since
the limit there is 40 km/h for everyone and $v_{0f}$ applies to both arms alike).

Success = H1 meets its bar, the default-off regression and the speed check pass.
