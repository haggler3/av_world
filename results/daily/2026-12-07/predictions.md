# Pre-registered predictions, 2026-12-07 (written before the full run)

Seen before writing: a quick probe (N = 8192, delays 1, 2, 3 s, reflex 0 and 10 m) gave 0 shielded failures in every cell
against 9 to 2087 unshielded. The full run uses N = 131,072 shared scenarios and a different key.

Change: `avlab.falsify.simulate(..., shield="cbf")`, default None (identical results; regression test on fixed counts).
The shield caps the AV acceleration with `xnet.sim.cbf_bound` read on the TRUE gap and leader speed.

H1 (primary): at delay 2.0 s, reflex 0 m, the shielded failure rate is below 0.1 % (exact 95 % upper limit; with 0 events
in 131,072 it is 2.3e-5) and the unshielded rate is higher with McNemar exact p < 0.05. Unshielded rate expected ~11 % (latbudget).
H2: the shield creates no new failures: shielded failures that are not unshielded failures = 0 in all 6 cells (delay 1, 2, 3 s x reflex 0, 10 m).
H3 (speed cost, Holm over the 6 cells, bar: mean distance ratio shielded/unshielded among scenarios where the unshielded AV
does not fail has 95 % interval inside 0.95-1.00; one-sided: the ratio is below 1 with the interval upper limit < 1).
Power: with ~14,000 unshielded failures expected at N = 131,072 the McNemar test has power ~1 for any effect above 5 %.
