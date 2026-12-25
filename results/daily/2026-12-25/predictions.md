# Predictions, 2026-12-25 (written before the run)

Change under test: `Behaviour.p_aeb`, automatic emergency braking in human-driven cars, and `Behaviour.aeb_ped`, how far it sees
pedestrians.

Contrast: Oakland at night (`sight_ped` 30 m, human drivers only), three arms in one compiled program. none: no AEB. blind: half
the cars and vans have AEB that sees vehicles only. seeing: the same share, and it sees pedestrians up to 40 m.
Seed 51, 48 copies per arm, 120 s warm-up, 600 s measured. A quick run on seed 50 (8 copies, 120 s) was used to size this and is
not part of the result: 10, 13 and 5 strikes.

**H1 (primary).** Pedestrian strikes per vehicle-km, RR = seeing / blind < 1. Exact conditional Poisson test, bar: RR < 1 and
two-sided p < 0.05. Expected RR about 0.55: half the cars stop striking and the other half do not change.
Expected strikes in blind: about 300 (10 per 1000 km, 31 000 km). For RR 0.55 a power of 0.8 needs about
2 (1.96 + 0.84)^2 / (log 0.55)^2 = 44 per arm. At RR 0.8 it still needs only 315, so the power is above 0.75 there.

**S1.** blind / none for strikes. Prediction: no difference, the 95 % interval contains 1.
**S2.** Inside the seeing arm, strikes per km of cars with AEB / cars without < 1. The hash that gives a car AEB does not look at
the driver, so this is a randomised comparison on the same streets. The same split in the arm without AEB is the placebo.
Holm over S1 and S2.

Descriptive, no claim: rear-end crashes (the quick run had none, so a test would be underpowered), all crashes, mean speed,
strikes by unequipped cars, activations per 1000 km.

What would count against H1's reading: strikes per copy with variance / mean well above 1, or a placebo split far from 1.
