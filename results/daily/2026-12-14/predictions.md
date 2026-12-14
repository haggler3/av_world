# 2026-12-14 predictions (written before the full run of `python -m avlab.vslcomply`)

Capability: `Behaviour.vsl_comply`, the share $c$ of human drivers who obey the variable limit of `Behaviour.vsl`
(drawn once per trip; non-compliers keep the normal limit; AVs always obey). Default 1 = every driver obeys.
Setup: Oakland, masks of 2026-12-11 (Ff = 16 links at 56-64 km/h, Fs = 158 matched 40 km/h links), fog bank (sight 40 m)
on Ff | Fs, VSL mask = Ff, vsl = 40 km/h. Four arms in one compiled program, 48 copies each, seed 14, 120 s warm-up + 600 s:
bank (no limit), c100, c75, c50. $\lambda_a(R) = k_a(R)/t_a(R)$, crash events per vehicle-hour on region R in arm a.

**H1.** $\mathrm{RR} = \lambda_{c50}(F_f)/\lambda_{c100}(F_f) > 1$, exact conditional Poisson test, two-sided $p < 0.05$.
Expected: about 46 bank events on Ff at 48 copies (61 at 64 on 2026-12-13) and about 1 at c100. If the crash rate mixes
linearly in $c$, c50 has about 23 events, RR about 20. RR = 3 needs about 13 events per arm; power above 0.95.

**Secondary, Holm over 2.**
- S1: $\lambda_{c75}(F_f)/\lambda_{c100}(F_f) > 1$. Expected about 12 vs 1 events; power about 0.9.
- S2: $\lambda_{c50}(F_f)/\lambda_\text{bank}(F_f) > 0.5$, the test of RR = 0.5 (exposure of c50 scaled by 0.5). Prediction:
  above 0.5, because fast non-compliers now meet slow compliers in fog (more closing speed). Expected 0.6; power about 0.2.
  Underpowered; reported, not counted as success.

Success = H1 meets its bar, the default-off regression and the speed check pass.
Default-off checks done before the run: per-copy counters of `avlab.speedcheck` (16 copies, 200 steps, seed 0) identical
before and after; speed median 1.813 s before, 1.730 s after (ratio 0.95, bar 1.05).
