"""Latency budget of the lane falsifier: failure rate over perception delay x reflex range on one shared set of scenarios.

Read-only over `avlab.falsify` and `avlab.reflex`; `xnet/` is untouched.

    grid(delays, ranges, N, key)  -> bool array [len(ranges), len(delays), N], True where the AV hits an *avoidable* hazard
                                     (the same N unit-cube scenarios in every cell, so cells are paired)
    onset(rates, delays, level)   -> delay at which the rate first crosses `level`, linear in delay between grid points
                                     (nan if the rate never reaches it, the first delay if it starts above)
    boot_onset(fail_row, delays)  -> 95 % interval of the onset by resampling scenarios

    python -m avlab.latbudget --quick   # 16k scenarios, small grid
    python -m avlab.latbudget           # pre-registered run -> results/latbudget/latbudget.json
"""
import argparse
import json
import os
import time

from avlab import falsify as F  # sets the PRNG implementation before jax is imported elsewhere

import jax  # noqa: E402
import numpy as np  # noqa: E402

OUT = "results/latbudget"
LEVEL = 1e-3
DELAYS = (0.5, 0.6, 0.7, 0.75, 0.8, 0.9, 1.0, 1.25, 1.5, 2.0)
RANGES = (0.0, 5.0, 10.0)


def grid(delays, ranges, N, key, chunk=32768):
    from avlab import reflex as RF
    chunk = min(chunk, N)
    ths = [np.asarray(jax.random.uniform(k, (chunk, 7))) for k in jax.random.split(key, N // chunk)]
    out = np.zeros((len(ranges), len(delays), len(ths) * chunk), bool)
    for i, r in enumerate(ranges):
        for j, d in enumerate(delays):
            sim = F._sim(RF.Reflex(delay_s=float(d), range_m=float(r)))
            out[i, j] = np.concatenate([np.asarray(sim(t)["fail"]) for t in ths])
    return out


def onset(rates, delays, level=LEVEL):
    rates, delays = np.asarray(rates, float), np.asarray(delays, float)
    if rates[0] >= level:
        return float(delays[0])
    for j in range(1, len(rates)):
        if rates[j] >= level:
            f = (level - rates[j - 1]) / (rates[j] - rates[j - 1])
            return float(delays[j - 1] + f * (delays[j] - delays[j - 1]))
    return float("nan")


def boot_onset(fail_row, delays, B=400, seed=0, level=LEVEL):
    """fail_row [len(delays), N] bool. Returns (point, lo, hi, n_nan) from resampling scenarios."""
    rng = np.random.default_rng(seed)
    n = fail_row.shape[1]
    pt = onset(fail_row.mean(1), delays, level)
    xs = []
    for _ in range(B):
        idx = rng.integers(0, n, n)
        xs.append(onset(fail_row[:, idx].mean(1), delays, level))
    xs = np.array(xs)
    ok = xs[~np.isnan(xs)]
    lo, hi = (np.percentile(ok, [2.5, 97.5]) if len(ok) else (float("nan"),) * 2)
    return pt, float(lo), float(hi), int(np.isnan(xs).sum())


def binom_p(k, n, p0, alt):
    from scipy.stats import binomtest
    return float(binomtest(int(k), int(n), p0, alternative=alt).pvalue)


def holm(ps, alpha=0.05):
    order = np.argsort(ps)
    rej = [False] * len(ps)
    for rank, i in enumerate(order):
        if ps[i] <= alpha / (len(ps) - rank):
            rej[i] = True
        else:
            break
    return rej


def analyse(fail, delays, ranges):
    N = fail.shape[-1]
    res = dict(N=int(N), delays=list(delays), ranges=list(ranges), rate=fail.mean(-1).tolist(),
               count=fail.sum(-1).tolist(), onset={})
    for i, r in enumerate(ranges):
        pt, lo, hi, nn = boot_onset(fail[i], delays)
        res["onset"][str(r)] = dict(point=pt, lo=lo, hi=hi, boot_nan=nn)
    h = res["onset"][str(ranges[0])]
    res["H1"] = dict(range=ranges[0], bar=[0.60, 0.90], met=bool(np.isfinite(h["lo"]) and h["lo"] >= 0.60 and h["hi"] <= 0.90))
    if 0.0 in ranges and 10.0 in ranges and 5.0 in ranges and delays[-1] == 2.0:
        a, b, c = (fail[ranges.index(r), -1] for r in (0.0, 5.0, 10.0))
        both = int((c & a).sum()); nc = int(c.sum())
        s1 = binom_p(both, nc, 0.9, "greater")
        x, y = int((b & ~c).sum()), int((~b & c).sum())
        s2 = binom_p(x, x + y, 0.5, "two-sided") if x + y else 1.0
        rej = holm([s1, s2])
        res["secondary"] = dict(S1=dict(share=both / max(nc, 1), k=both, n=nc, p=s1, holm_reject=rej[0]),
                                S2=dict(range5_only=x, range10_only=y, p=s2, holm_reject=rej[1]))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    delays, ranges, N = ((0.5, 0.75, 1.0, 2.0), (0.0, 10.0), 16384) if a.quick else (DELAYS, RANGES, 131072)
    fail = grid(delays, ranges, N, jax.random.PRNGKey(11))
    res = analyse(fail, delays, ranges)
    res["seconds"] = round(time.time() - t0, 1)
    print(json.dumps(res, indent=1))
    if not a.quick:
        os.makedirs(OUT, exist_ok=True)
        json.dump(res, open(f"{OUT}/latbudget.json", "w"), indent=1)


if __name__ == "__main__":
    main()
