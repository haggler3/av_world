"""The safety envelope as a layer in the lane falsifier: paired failure counts with and without a control barrier shield.

Read-only over `avlab.falsify` (its opt-in `shield="cbf"` argument, off by default) and `avlab.reflex`; `xnet/` is untouched.

    grid(delays, ranges, shields, N, key) -> dict with fail [S, R, D, N] bool, dist [S, R, D, N] m (distance in 12 s)
    mcnemar(fail_a, fail_b)               -> (only_a, only_b, exact two-sided p)   paired on the same scenarios
    upper_zero(n, conf)                   -> one-sided upper bound on a rate after 0 events in n trials (rule of three, exact)

    python -m avlab.shieldstack --quick    # 8192 scenarios
    python -m avlab.shieldstack            # pre-registered run -> results/shieldstack/shieldstack.json
"""
import argparse
import json
import os
import time

from avlab import falsify as F  # sets the PRNG implementation before jax is imported elsewhere

import jax  # noqa: E402
import numpy as np  # noqa: E402

OUT = "results/shieldstack"
DELAYS = (1.0, 2.0, 3.0)
RANGES = (0.0, 10.0)
SHIELDS = (None, "cbf")


def grid(delays, ranges, shields, N, key, chunk=32768):
    from avlab import reflex as RF
    chunk = min(chunk, N)
    ths = [jax.random.uniform(k, (chunk, 7)) for k in jax.random.split(key, N // chunk)]
    fail = np.zeros((len(shields), len(ranges), len(delays), len(ths) * chunk), bool)
    dist = np.zeros(fail.shape, np.float32)
    for si, sh in enumerate(shields):
        for ri, r in enumerate(ranges):
            for di, d in enumerate(delays):
                sim = F._sim(RF.Reflex(delay_s=float(d), range_m=float(r)), shield=sh)
                outs = [sim(t) for t in ths]
                fail[si, ri, di] = np.concatenate([np.asarray(o["fail"]) for o in outs])
                dist[si, ri, di] = np.concatenate([np.asarray(o["dist"]) for o in outs])
    return dict(fail=fail, dist=dist)


def mcnemar(a, b):
    """Paired exact test on bool arrays. Returns (only_a, only_b, two-sided p under 'either is equally likely')."""
    from scipy.stats import binomtest
    x, y = int((a & ~b).sum()), int((~a & b).sum())
    return x, y, (float(binomtest(x, x + y, 0.5).pvalue) if x + y else 1.0)


def upper_zero(n, conf=0.95):
    """Exact one-sided upper limit on a rate when 0 events were seen in n trials: 1 - (1 - conf)^(1/n)."""
    return float(1.0 - (1.0 - conf) ** (1.0 / n))


def clopper(k, n, conf=0.95):
    from scipy.stats import beta
    a = (1 - conf) / 2
    lo = 0.0 if k == 0 else float(beta.ppf(a, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - a, k + 1, n - k))
    return lo, hi


def boot_ratio(d1, d0, B=1000, seed=0):
    """Mean of d1 / mean of d0 with a 95 % interval, resampling scenarios (paired)."""
    rng = np.random.default_rng(seed)
    n = len(d0)
    q = []
    for _ in range(B):
        i = rng.integers(0, n, n)
        q.append(d1[i].mean() / d0[i].mean())
    return float(d1.mean() / d0.mean()), float(np.percentile(q, 2.5)), float(np.percentile(q, 97.5))


def analyse(res, delays, ranges, shields):
    fail, dist = res["fail"], res["dist"]
    N = fail.shape[-1]
    out = dict(N=int(N), delays=list(delays), ranges=list(ranges), shields=[str(s) for s in shields], cells={})
    for ri, r in enumerate(ranges):
        for di, d in enumerate(delays):
            f0, f1 = fail[0, ri, di], fail[1, ri, di]
            k0, k1 = int(f0.sum()), int(f1.sum())
            only0, only1, p = mcnemar(f0, f1)
            keep = ~f0  # scenarios where the unshielded AV does not fail, so the speed cost is not hidden by crash stops
            pt, lo, hi = boot_ratio(dist[1, ri, di][keep], dist[0, ri, di][keep])
            out["cells"][f"d{d}_r{r}"] = dict(
                fail_off=k0, fail_off_ci=clopper(k0, N), fail_on=k1, fail_on_ci=clopper(k1, N),
                upper_on=upper_zero(N) if k1 == 0 else None,
                only_off=only0, only_on=only1, mcnemar_p=p,
                dist_off=float(dist[0, ri, di].mean()), dist_on=float(dist[1, ri, di].mean()),
                dist_ratio=pt, dist_ratio_ci=[lo, hi])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    N = 8192 if a.quick else 131072
    res = grid(DELAYS, RANGES, SHIELDS, N, jax.random.PRNGKey(7))
    out = analyse(res, DELAYS, RANGES, SHIELDS)
    out["seconds"] = round(time.time() - t0, 1)
    print(json.dumps(out, indent=1))
    if not a.quick:
        os.makedirs(OUT, exist_ok=True)
        json.dump(out, open(f"{OUT}/shieldstack.json", "w"), indent=1)


if __name__ == "__main__":
    main()
