"""Latency budget at a finer control step, and the reflex-range dose curve (read-only over `avlab.falsify` / `avlab.reflex`).

The lane falsifier steps at DT = 0.2 s, so a perception delay is rounded to whole 0.2 s steps (see `avlab.latbudget`).
Here the step is changed by patching the DT constants of `avlab.falsify`, `avlab.latency` and `avlab.tracker` for the
duration of a `with step(dt):` block (the jitted function is built inside the block, never taken from the cache of
`avlab.falsify._sim`). The IDM policy is evaluated at every step, so a smaller step is also a faster decision rate.
`xnet/` is untouched and the default 0.2 s results are not changed.

    step(dt)                          context manager: DT constants set to dt
    grid(dt, delays, ranges, N, key)  bool [len(ranges), len(delays), N], True where the AV hits an avoidable hazard
    nested(fail_a, fail_b)            (#fail in both, #fail in a only, #fail in b only)

    python -m avlab.latfine --quick
    python -m avlab.latfine            # -> results/latfine/latfine.json
"""
import argparse
import contextlib
import json
import os
import time

from avlab import falsify as F  # sets the PRNG implementation before jax is imported elsewhere

import jax  # noqa: E402
import numpy as np  # noqa: E402

OUT = "results/latfine"
LEVEL = 1e-3


@contextlib.contextmanager
def step(dt):
    from avlab import latency as LT
    from avlab import tracker as TR
    old = (F.DT, LT.DT, TR.DT)
    F.DT = LT.DT = TR.DT = float(dt)
    try:
        yield
    finally:
        F.DT, LT.DT, TR.DT = old


def grid(dt, delays, ranges, N, key, chunk=8192):
    from avlab import reflex as RF
    chunk = min(chunk, N)
    ths = [np.asarray(jax.random.uniform(k, (chunk, 7))) for k in jax.random.split(key, N // chunk)]
    out = np.zeros((len(ranges), len(delays), len(ths) * chunk), bool)
    with step(dt):
        for i, r in enumerate(ranges):
            for j, d in enumerate(delays):
                m = RF.Reflex(delay_s=float(d), range_m=float(r))
                sim = jax.jit(lambda th, m=m: F.simulate(th, m))
                out[i, j] = np.concatenate([np.asarray(sim(t)["fail"]) for t in ths])
    return out


def nested(a, b):
    return int((a & b).sum()), int((a & ~b).sum()), int((~a & b).sum())


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return float(c - h), float(c + h)


def onset(rates, delays, level=LEVEL):
    from avlab.latbudget import onset as o
    return o(rates, delays, level)


def boot_onset(fail_row, delays, B=400, seed=0):
    from avlab.latbudget import boot_onset as b
    return b(fail_row, delays, B=B, seed=seed)


def dose(N, key, quick=False, delay=1.5):
    """Failure rate vs reflex range at one delay, at steps 0.2 and 0.05, and nested-ness of consecutive ranges (step 0.2)."""
    ranges = (0.0, 4.0, 8.0) if quick else tuple(float(r) for r in range(0, 18, 2))
    out = {"ranges": ranges, "delay": delay, "rate": {}, "ci": {}, "below": {}}
    for dt in (0.2, 0.05):
        f = grid(dt, (delay,), ranges, N, key)[:, 0]
        out["rate"][str(dt)] = f.mean(1).tolist()
        out["ci"][str(dt)] = [wilson(int(r.sum()), N) for r in f]
        ok = [r for r, m in zip(ranges, f.mean(1)) if m < LEVEL]
        out["below"][str(dt)] = ok[0] if ok else None
        print(f"dose dt {dt}: rate {np.round(f.mean(1) * 100, 3).tolist()} %, first range under 0.1 %: {out['below'][str(dt)]}", flush=True)
        if dt == 0.2:
            pairs = []
            for i in range(len(ranges) - 1):
                both, only_a, only_b = nested(f[i], f[i + 1])     # a: smaller range, b: larger range
                pairs.append(dict(r_small=ranges[i], r_large=ranges[i + 1], n_small=int(f[i].sum()), n_large=int(f[i + 1].sum()),
                                  both=both, large_only=only_b, large_only_share=only_b / max(int(f[i + 1].sum()), 1)))
            out["pairs"] = pairs
    return out


def nest_tests(pairs, share=0.10):
    """One-sided exact binomial test per consecutive range pair (H0: share of larger-range failures that are new >= `share`),
    Holm-corrected at 0.05 over all pairs. A pair with no larger-range failures cannot be tested (p = 1)."""
    from scipy.stats import binomtest
    from avlab.latbudget import holm
    ps = [binomtest(p["large_only"], p["n_large"], share, alternative="less").pvalue if p["n_large"] else 1.0 for p in pairs]
    return ps, holm(ps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--n", type=int, default=65536)
    a = ap.parse_args()
    N = 8192 if a.quick else a.n
    delays = (0.5, 0.6, 0.75, 1.0) if a.quick else (0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.9, 1.0, 1.5)
    dts = (0.2, 0.05) if a.quick else (0.2, 0.1, 0.05)
    key = jax.random.PRNGKey(2026)
    res = {"N": N, "delays": delays, "dts": dts, "rate": {}, "onset": {}}
    fails = {}
    for dt in dts:
        t0 = time.time()
        f = grid(dt, delays, (0.0,), N, key)[0]
        fails[dt] = f
        res["rate"][str(dt)] = f.mean(1).tolist()
        res["onset"][str(dt)] = list(boot_onset(f, delays))
        print(f"dt {dt}: onset {res['onset'][str(dt)]} ({time.time() - t0:.0f}s)", flush=True)
    res["dose"] = dose(N, key, quick=a.quick)
    ps, rej = nest_tests(res["dose"]["pairs"])
    for p, pv, r in zip(res["dose"]["pairs"], ps, rej):
        p["p"], p["holm_reject"] = float(pv), bool(r)
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(os.path.join(OUT, "latfine_quick.json" if a.quick else "latfine.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
