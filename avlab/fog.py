"""Fog for human drivers: a sight-distance dose curve over `xnet.sim.Behaviour.sight`.

`Behaviour.sight` (metres, 0 = off) hides from every human driver whatever lies farther ahead than `sight`: the leader,
a stop line or red signal, a crosswalk in use, a double-parked van. The driver then follows the IDM free-road law, at an
unchanged desired speed. AVs are unaffected (they see through fog, as a radar would).

    lambda(s) = k(s) / t(s)                     crashes per vehicle-hour at sight s
    RR(s)     = lambda(s) / lambda(clear)
    test      : k(s) ~ Binomial(k(s) + k(clear), t(s) / (t(s) + t(clear))) under RR = 1   (exact conditional Poisson)

    python -m avlab.fog --quick      # 4 copies per level, 300 s
    python -m avlab.fog              # the 2026-12-08 run -> results/fog/fog.json
"""
import argparse
import json
import os

import numpy as np
from scipy import stats

LEVELS = (0.0, 120.0, 80.0, 60.0, 40.0, 30.0, 25.0, 20.0)


def poisson_test(k1, t1, k2, t2):
    """Exact conditional test of RR = (k1/t1) / (k2/t2) = 1. Returns (RR, lo, hi, two-sided p); the interval is the exact
    (Clopper-Pearson) interval of the binomial share, mapped to a rate ratio."""
    n, q = k1 + k2, t1 / (t1 + t2)
    p = float(stats.binomtest(int(k1), int(n), q).pvalue) if n > 0 else 1.0
    rr = (k1 / t1) / (k2 / t2) if k2 > 0 else float("inf")
    if n == 0:
        return rr, 0.0, float("inf"), p
    lo_p = stats.beta.ppf(0.025, k1, n - k1 + 1) if k1 > 0 else 0.0
    hi_p = stats.beta.ppf(0.975, k1 + 1, n - k1) if k1 < n else 1.0
    odds = (1 - q) / q
    lo = lo_p / (1 - lo_p) * odds
    hi = hi_p / (1 - hi_p) * odds if hi_p < 1 else float("inf")
    return rr, float(lo), float(hi), p


def holm(ps, alpha=0.05):
    """Holm step-down: list of booleans (reject) in the input order."""
    order = np.argsort(ps)
    m, rej, ok = len(ps), [False] * len(ps), True
    for i, j in enumerate(order):
        ok = ok and ps[j] <= alpha / (m - i)
        rej[j] = ok
    return rej


def run(levels=LEVELS, copies=None, seconds=600.0, warm_s=120.0, seed=8):
    """Crash counts, exposure and speeds per sight level; copies[i] copies at levels[i]."""
    from examples import _common as C
    from xnet import sim as X
    copies = copies or [48 if s in (0.0, 40.0) else 16 for s in levels]
    behs, lab = [], []
    for s, c in zip(levels, copies):
        behs += [C.calibrated(sight=float(s))] * c
        lab += [s] * c
    m = C.run_copies("oakland", behs, warm_s=warm_s, seconds=seconds, seed=seed)
    lab = np.asarray(lab)
    rows = {}
    for s in levels:
        mm = m[lab == s].sum(0)
        d = dict(zip(X.METRICS, mm.tolist()))
        rows[str(s)] = {"sight_m": s, "copies": int((lab == s).sum()), "crashes": int(sum(d[c] for c in X.CRASH_NAMES)),
                        "by_type": {c: int(d[c]) for c in X.CRASH_NAMES}, "veh_h": d["veh_s"] / 3600,
                        "speed_kmh": 3.6 * d["veh_m"] / max(d["veh_s"], 1e-9), "finished": int(d["finished"])}
    return rows


def analyse(rows):
    c = rows["0.0"]
    out = {}
    for k, r in rows.items():
        if k == "0.0":
            continue
        rr, lo, hi, p = poisson_test(r["crashes"], r["veh_h"], c["crashes"], c["veh_h"])
        out[k] = {"RR": rr, "lo": lo, "hi": hi, "p": p}
    sec = [k for k in out if k != "40.0"]
    for k, rj in zip(sec, holm([out[k]["p"] for k in sec])):
        out[k]["holm_reject"] = bool(rj)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    if a.quick:
        rows = run(copies=[4] * len(LEVELS), seconds=300.0, warm_s=60.0)
    else:
        rows = run()
    tests = analyse(rows)
    for k, r in rows.items():
        t = tests.get(k, {})
        print(f"sight {r['sight_m']:5.0f} m  copies {r['copies']:2d}  crashes {r['crashes']:5d}  veh-h {r['veh_h']:7.1f}  "
              f"rate/1000h {1000 * r['crashes'] / r['veh_h']:8.1f}  speed {r['speed_kmh']:.1f} km/h  "
              + (f"RR {t['RR']:.2f} ({t['lo']:.2f}-{t['hi']:.2f}) p {t['p']:.2g}" if t else ""))
    if not a.quick:
        os.makedirs("results/fog", exist_ok=True)
        json.dump({"rows": rows, "tests": tests}, open("results/fog/fog.json", "w"), indent=1)


if __name__ == "__main__":
    main()
