# 2026-12-10 predictions (written before the full run)

Capability: fog banks. `J["link_fog"]` (a mask from `xnet.sim.patch_links`) limits `Behaviour.sight` to drivers on the
masked links. Seen before writing this: one 4-copy-per-arm probe (seed 5, 300 s: clear 0 + 0, bank 1 + 1 crashes, which says nothing).

Setup: Oakland, calibrated all-human drivers, a fog bank covering 50 % of link length (mask seed 0), sight 40 m inside it,
no speed adaptation. Two arms in one compiled program: clear (sight 0) and bank (sight 40 m), 96 copies each, seed 10,
120 s warm-up, 600 s measured. Crash events from `avlab.crashlog` (vehicles in the same copy and step within a 25 m chain);
exposure in vehicle-hours on each link. F = fogged links, C = the other links.

**H1.** On fogged links the crash rate ratio RR(F) = lambda_bank(F) / lambda_clear(F) is above 1, two-sided exact conditional
Poisson p < 0.05. Expected RR about 2.5 (uniform 40 m fog gave 2.9 on two seeds).
Power: the clear arm had about 21 crashes per 48 copies over the whole city; F carries about half of the exposure, so about
22 clear crashes on F with 96 copies. At RR 2.5, SE(log RR) ~ sqrt(1/22 + 1/55) = 0.25, z ~ 3.6, power above 0.9.
(k >= 2 (1.96 + 0.84)^2 / (log 2.5)^2 = 18.7 per arm.)

**Secondary** (Holm over 2):
- S1: spill-over onto clear streets, RR(C): predicted not significant, point estimate between 0.7 and 1.5.
- S2: whole city RR(bank vs clear): predicted above 1 and significant.

**Descriptive:** pedestrian strikes are more than half of the extra crashes on F (as in uniform fog); mean speed falls by
less than 3 %.

**Success** = H1 meets its bar, the default-off regression test passes, and the speed check gives t1/t0 <= 1.05.
