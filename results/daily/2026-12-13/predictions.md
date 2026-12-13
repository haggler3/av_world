# 2026-12-13 predictions (written before the full run of `python -m avlab.vsl`)

Capability: `Behaviour.vsl` with the mask `J["link_vsl"]`, a speed limit that applies to some copies only.
Setup: Oakland, masks of 2026-12-11 (Ff = 16 links at 56-64 km/h, Fs = 158 matched 40 km/h links), fog bank (sight 40 m)
on Ff | Fs, VSL mask = Ff, vsl = 40 km/h. Three arms in one compiled program, 64 copies each, seed 12, 120 s warm-up + 600 s.
$\lambda_a(R) = k_a(R)/t_a(R)$, crash events per vehicle-hour on region R in arm a.

**H1.** $\mathrm{RR} = \lambda_\text{vsl}(F_f)/\lambda_\text{bank}(F_f) < 1$, exact conditional Poisson test, two-sided $p < 0.05$.
Expected RR about 0.05 (2026-12-12: a 40 km/h limit in both arms cut fog-bank crashes on Ff to 0.028x). At 64 copies the
bank arm should have about 70 events on Ff (106 at 96 copies on 2026-12-11), so even RR = 0.5 has power above 0.95.

**Secondary, Holm over 2.**
- S1: $\lambda_\text{vsl}(F_f)/\lambda_\text{clear}(F_f) < 1$ (fog plus the limit is safer than a clear day at the normal limit).
  Expected 0.2 (2026-12-12: 3/651 lowered bank vs 13/596 clear). About 9 clear events and 2 VSL events: power about 0.35.
  Underpowered; reported, not counted as success.
- S2: city-wide $\lambda_\text{vsl}/\lambda_\text{bank} < 1$. Expected about 0.5 (Ff carries most of the fog excess); power above 0.9.

Success = H1 meets its bar, the default-off regression and the speed check pass.
