"""Stop a simulation as soon as the crash counts have decided: a sequential test of two crash rates.

Looking at a p-value after every minute and stopping at the first p < 0.05 gives far more than 5 % false alarms. This test may be
looked at as often as you like. Between two looks arm A has da crashes in ta vehicle-km, arm B has db in tb. If the crashes
are Poisson with rate ratio r = rate_A / rate_B, then given n = da + db

    da ~ Binomial(n, p(r)),   p(r) = r ta / (r ta + tb)
    L(r) = product over looks of p(r)^da (1 - p(r))^db                       (likelihood of r so far)
    e(r0) = sum_j w_j L(r_j) / L(r0),   log r_j ~ N(0, TAU^2) on a grid      (the e-value against r0)

If the true ratio is r0, e(r0) is a non-negative martingale that starts at 1, so it ever reaches 1 / alpha with probability at
most alpha (Ville's inequality). Reject "no difference" when e(1) >= 20. The ratios not yet rejected, {r0 : e(r0) < 20}, form a
95 % interval that holds at every look at once. The first verdict counts: the 5 % covers stopping there. If you go on anyway,
e may drop below 20 again, and that does not take the verdict back. Prior art: Lindon and Malek, NeurIPS 2022 (arXiv:2011.03567); Lindon and Kallus,
AISTATS 2025; Turner, Ly and Grunwald, arXiv:2106.02693. The Poisson assumption matters: `dispersion` checks it on the copies.

    from avlab import seqtest
    t = seqtest.RateTest()                         # any two counts, no simulator needed
    t.update(da=3, ta=900.0, db=9, tb=880.0)       # after each look; t.e, t.interval(), t.verdict()

    # two versions of a city, run until the answer is clear (at most 10 simulated minutes); any Behaviour knob works
    r = seqtest.compare({"sight_ped": 30, "vsl": 11.1}, {"sight_ped": 30}, outcome="pedestrian", copies=16)

    python -m avlab.seqtest --quick        # 8 copies per arm, prints each look
    python -m avlab.seqtest                # the 2026-12-24 experiment -> results/seqtest/seqtest.json
    python -m avlab.seqtest --analyse      # the tests again from the saved counts, no simulation
"""
import argparse
import json
import os

import numpy as np

TAU = 0.5  # spread of log r under the alternative: ratios between about 0.4 and 2.7
ALPHA = 0.05
OUT = "results/seqtest/seqtest.json"
_G = np.linspace(-4, 4, 161)
GRID, W = TAU * _G, np.exp(-0.5 * _G ** 2) / np.exp(-0.5 * _G ** 2).sum()
FINE = np.linspace(-7, 7, 5601)  # log ratios scanned for the interval


def _loglik(logr, da, ta, db, tb):
    """Log-likelihood of each log ratio [G], summed over looks (da, ta, db, tb: [looks] or broadcastable [..., looks])."""
    z = np.asarray(logr, float)[:, None] + np.log(np.asarray(ta, float) / np.asarray(tb, float))[None]
    return -(np.asarray(da)[None] * np.logaddexp(0, -z) + np.asarray(db)[None] * np.logaddexp(0, z)).sum(-1)


def _logsum(x, axis=0):
    m = x.max(axis, keepdims=True)
    return (m + np.log(np.exp(x - m).sum(axis, keepdims=True))).squeeze(axis)


class RateTest:
    """Rate of arm A over rate of arm B, tested after every update. target: the effect you planned for, e.g. 0.7; the
    test then also stops when the interval rules that effect out."""

    def __init__(self, alpha=ALPHA, target=None):
        self.alpha, self.target, self.looks = alpha, target, []

    def update(self, da, ta, db, tb):
        if min(da, db) < 0 or min(ta, tb) <= 0:
            raise ValueError("counts must be >= 0 and exposures > 0; pass the new counts since the last update, not the totals")
        self.looks.append((da, ta, db, tb))
        return self

    def _log_mix(self):
        return _logsum(np.log(W) + _loglik(GRID, *np.array(self.looks, float).T))

    @property
    def e(self):
        """e-value against "no difference" (1 = no evidence; 20 = reject at 5 %)."""
        return float(np.exp(self._log_mix() - _loglik([0.0], *np.array(self.looks, float).T)[0])) if self.looks else 1.0

    def interval(self):
        """Interval for the rate ratio that is valid at every look at once (0 or inf: no bound yet)."""
        if not self.looks:
            return 0.0, float("inf")
        ok = FINE[self._log_mix() - _loglik(FINE, *np.array(self.looks, float).T) < np.log(1 / self.alpha)]
        return (0.0 if ok[0] == FINE[0] else float(np.exp(ok[0]))), (float("inf") if ok[-1] == FINE[-1] else float(np.exp(ok[-1])))

    @property
    def ratio(self):
        a, ta, b, tb = np.array(self.looks, float).sum(0)
        return float((a / ta) / (b / tb)) if b else float("inf")

    def verdict(self):
        """"lower" or "higher" (A against B), "weaker than planned" (target ruled out), or "undecided"."""
        lo, hi = self.interval()
        if self.e >= 1 / self.alpha:
            return "lower" if self.ratio < 1 else "higher"
        if self.target is not None and not lo <= self.target <= hi:
            return "weaker than planned"
        return "undecided"


def replay(looks, alpha=ALPHA, target=None):
    """All looks [n, 4] (da, ta, db, tb) one after another: a list of dicts with e, ratio, interval, verdict, the p-value of the
    exact fixed-sample test at that look, and the exposure so far."""
    from avlab.fog import poisson_test
    t, out = RateTest(alpha, target), []
    for look in looks:
        t.update(*look)
        a, ta, b, tb = np.array(t.looks, float).sum(0)
        lo, hi = t.interval()
        out.append({"k": [int(a), int(b)], "exposure": float(ta + tb), "ratio": t.ratio, "lo": lo, "hi": hi, "e": t.e,
                    "p_fixed": poisson_test(a, ta, b, tb)[3], "verdict": t.verdict()})
    return out


def e_paths(a, b, share=0.5):
    """e-value against "no difference" after each look, vectorised: a, b new counts [..., looks], share = ta / (ta + tb)
    (one number, or [..., looks])."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    z0 = np.broadcast_to(np.log(share) - np.log1p(-np.asarray(share, float)), a.shape)

    def ll(g):
        return np.cumsum(-(a * np.logaddexp(0, -(g + z0)) + b * np.logaddexp(0, g + z0)), -1)
    base, best = ll(0.0), None
    for g, w in zip(GRID, W):
        x = np.log(w) + ll(g) - base
        best = x if best is None else np.logaddexp(best, x)
    return np.exp(best)


def p_paths(a, b, share=0.5):
    """Two-sided exact p after each look: twice the smaller binomial tail (fast; close to, not equal to, avlab.fog.poisson_test)."""
    from scipy import stats
    a, b = np.cumsum(a, -1), np.cumsum(b, -1)
    n = a + b
    return np.minimum(1.0, 2 * np.minimum(stats.binom.cdf(a, n, share), stats.binom.sf(a - 1, n, share)))


def operating(ratio, k_b, looks, reps=4000, seed=0, alpha=ALPHA):
    """Pure Poisson simulation of a design with equal exposure in both arms: k_b crashes expected in arm B at the end,
    checked at `looks` equal steps. Share of runs that reject for (sequential, one test at the end, peeking at p at every look), and
    the mean share of the exposure the sequential test uses."""
    rng = np.random.default_rng(seed)
    a, b = rng.poisson(ratio * k_b / looks, (reps, looks)), rng.poisson(k_b / looks, (reps, looks))
    hit, p = e_paths(a, b) >= 1 / alpha, p_paths(a, b) < alpha
    stop = np.where(hit.any(1), hit.argmax(1) + 1, looks)
    return {"ratio": ratio, "k_b": k_b, "looks": looks, "reps": reps, "sequential": float(hit.any(1).mean()),
            "fixed": float(p[:, -1].mean()), "peeking": float(p.any(1).mean()), "exposure_used": float(stop.mean() / looks)}


def dispersion(k):
    """Variance / mean of the counts over copies: 1 for Poisson. Well above 1, crashes come in clusters and the test's 5 % does not hold."""
    k = np.asarray(k, float)
    return float(k.var(ddof=1) / k.mean()) if k.sum() else float("nan")


def compare(a, b, outcome="pedestrian", copies=16, seconds=600.0, look_s=60.0, warm_s=120.0, seed=0, area="oakland", target=None,
            stop=True, verbose=True):
    """Two versions of a city side by side in one compiled program, tested every look_s simulated seconds, stopped at the
    first verdict (stop=False: record it and go on to `seconds`). a, b: dicts of Behaviour knobs; a "vsl" applies to every
    link. outcome: a crash type of xnet.sim.CRASH_NAMES, a tuple of them, or "all". Exposure: vehicle-km.
    Returns {"looks": replay(...), "stopped_at": look index or None, "k": counts, "km": exposure, both [2, copies, looks]}."""
    import jax
    import jax.numpy as jnp
    from av_world import easy
    from avlab import crashlog as CL
    from examples import _common as C
    from xnet import sim as X
    names = X.CRASH_NAMES if outcome == "all" else (outcome,) if isinstance(outcome, str) else tuple(outcome)
    if set(names) - set(X.CRASH_NAMES):
        raise ValueError(f"unknown outcome {sorted(set(names) - set(X.CRASH_NAMES))}; choose from {X.CRASH_NAMES} or 'all'")
    net = easy._build(area)[0]
    J, nh = X.to_jnp(net), jnp.asarray(net["nh"])
    if "vsl" in a or "vsl" in b:
        J["link_vsl"] = jnp.ones(len(net["link_len"]), bool)
    B = jax.tree.map(lambda *x: jnp.asarray(x, jnp.float32), *([C.calibrated(**a)] * copies + [C.calibrated(**b)] * copies))
    st = jax.vmap(X.reset, in_axes=(0, None, None))(jax.random.split(jax.random.PRNGKey(seed), 2 * copies), J, 1024)
    lg = CL.Logger(J, nh, B, cap=256, chunk_s=look_s)
    st, _ = lg.run(st, warm_s)
    ix, km_ix = [X.METRICS.index(n) for n in names], X.METRICS.index("veh_m")
    prev, buf, ks, kms, looks, res, at = np.asarray(st.m, float), None, [], [], [], [], None
    for i in range(int(round(seconds / look_s))):
        st, buf = lg.run(st, look_s, buf)
        m = np.asarray(st.m, float)
        d, prev = m - prev, m
        k, km = d[:, ix].sum(1).reshape(2, copies), d[:, km_ix].reshape(2, copies) / 1000
        ks.append(k)
        kms.append(km)
        looks.append((k[0].sum(), km[0].sum(), k[1].sum(), km[1].sum()))
        res = replay(looks, target=target)
        r = res[-1]
        if verbose:
            print(f"  {look_s * (i + 1):5.0f} s  crashes {r['k'][0]} : {r['k'][1]}  ratio {r['ratio']:.2f} ({r['lo']:.2f} to {r['hi']:.2f})"
                  f"  e {r['e']:.3g}  {r['verdict']}", flush=True)
        if r["verdict"] != "undecided" and at is None:
            at = i
            if stop:
                break
    return {"looks": res, "stopped_at": at, "k": np.stack(ks, -1), "km": np.stack(kms, -1), "rows": CL.table(buf)}


ARM_A, ARM_B = {"sight_ped": 30.0, "vsl": 40 / 3.6, "vsl_comply": 0.5}, {"sight_ped": 30.0, "vsl": 0.0}


def analyse(k, km, reps=2000, seed=0):
    """Tests of the saved experiment; k, km [2, copies, looks].
    H1: the exact fixed-sample test at the full horizon. S1: the sequential verdict and when it came.
    Resampled: `reps` draws of whole copies with replacement within each arm (the same contrast again).
    Same city: arm B split at random into two halves, `reps` times (no difference, so every rejection is a false alarm)."""
    from avlab.fog import poisson_test
    k, km = np.asarray(k, float), np.asarray(km, float)
    n, L = k.shape[1:]
    rr, lo, hi, p = poisson_test(k[0].sum(), km[0].sum(), k[1].sum(), km[1].sum())
    path = replay(np.stack([k[0].sum(0), km[0].sum(0), k[1].sum(0), km[1].sum(0)], 1))
    at = next((i for i, r in enumerate(path) if r["verdict"] != "undecided"), None)
    total = path[-1]["exposure"]
    out = {"H1": {"RR": rr, "lo": lo, "hi": hi, "p": p, "k": k.sum((1, 2)).tolist(), "km": km.sum((1, 2)).tolist(), "met": bool(rr < 1 and p < 0.05)},
           "S1": {"stopped_at_look": None if at is None else at + 1, "looks": L, "verdict": path[at if at is not None else -1]["verdict"],
                  "exposure_used": None if at is None else path[at]["exposure"] / total, "at_stop": path[at if at is not None else -1]},
           "dispersion": [dispersion(k[0].sum(1)), dispersion(k[1].sum(1))], "path": path}
    rng = np.random.default_rng(seed)

    def many(ia, ib, src):
        (x, ex), (y, ey) = src
        a, ta, b, tb = x[ia].sum(1), ex[ia].sum(1), y[ib].sum(1), ey[ib].sum(1)
        e, share = e_paths(a, b, ta / (ta + tb)), np.cumsum(ta, 1) / np.cumsum(ta + tb, 1)
        hit, pv = e >= 1 / ALPHA, p_paths(a, b, share) < ALPHA
        stop = np.where(hit.any(1), hit.argmax(1) + 1, L)
        return {"reps": len(ia), "sequential": float(hit.any(1).mean()), "fixed": float(pv[:, -1].mean()), "peeking": float(pv.any(1).mean()),
                "median_stop_share": float(np.median(stop) / L), "mean_stop_share": float(stop.mean() / L)}
    out["resampled"] = many(rng.integers(0, n, (reps, n)), rng.integers(0, n, (reps, n)), ((k[0], km[0]), (k[1], km[1])))
    o = np.argsort(rng.random((reps, n)), 1)
    out["same_city"] = many(o[:, :n // 2], o[:, n // 2:], ((k[1], km[1]), (k[1], km[1])))
    return out


def by_speed(d):
    """Post hoc: strikes on links above 45 km/h and on the rest, arm A against arm B, per vehicle-km in the whole city."""
    from av_world import easy
    from avlab.fog import poisson_test
    fast = np.asarray(easy._build(d["area"])[0]["link_v"])[np.asarray(d["strikes"]["link"], int)] * 3.6 > 45
    b, km = np.asarray(d["strikes"]["copy"]) >= d["copies"], np.asarray(d["km"]).sum((1, 2))
    out = {}
    for name, m in (("fast", fast), ("rest", ~fast)):
        k = [int((m & ~b).sum()), int((m & b).sum())]
        rr, lo, hi, p = poisson_test(k[0], km[0], k[1], km[1])
        out[name] = {"k": k, "RR": float(rr), "lo": lo, "hi": hi, "p": p}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--analyse", action="store_true")
    ap.add_argument("--copies", type=int, default=64)
    ap.add_argument("--seed", type=int, default=41)
    a = ap.parse_args()
    if a.quick:
        compare(ARM_A, ARM_B, copies=8, seconds=180.0, warm_s=60.0, seed=1)
        return
    if a.analyse:
        d = json.load(open(OUT))
    else:
        r = compare(ARM_A, ARM_B, copies=a.copies, seed=a.seed, stop=False)
        s = r["rows"]["role"] == 4
        d = {"area": "oakland", "seed": a.seed, "copies": a.copies, "warm_s": 120.0, "look_s": 60.0, "arm_a": ARM_A, "arm_b": ARM_B,
             "k": r["k"].astype(int).tolist(), "km": np.round(r["km"], 4).tolist(),
             "strikes": {c: np.round(r["rows"][c][s], 2).tolist() for c in ("t", "copy", "trk", "s", "v", "link")}}
    d["tests"], d["post_hoc_by_speed"] = analyse(d["k"], d["km"]), by_speed(d)
    d["poisson"] = [operating(x, 100, 10) for x in (1.0, 0.8, 0.7, 0.6, 0.5)] + [operating(1.0, 1000, n) for n in (1, 2, 5, 10, 20, 50, 100)]
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(d, open(OUT, "w"))
    print(json.dumps({q: v for q, v in d["tests"].items() if q != "path"}, indent=1))
    for r in d["poisson"]:
        print(r)


if __name__ == "__main__":
    main()
