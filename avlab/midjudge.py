"""Pedestrians who judge a gap by distance instead of time (`Behaviour.mid_judge`, default 0 = by time): does a 30 km/h limit protect
them more?

A pedestrian who crosses between the junctions needs a gap of g seconds. One who judges time waits until every car is farther than v g.
One who judges distance waits until every car is farther than mid_vref g, whatever its speed v. A car faster than mid_vref then arrives
sooner than they think, and a slower one later.

Arms, one compiled program, copies split evenly:

    time_posted  time_30    judge time;     posted limits, 30 km/h on every street
    dist_posted  dist_30    judge distance; posted limits, 30 km/h on every street

H1 is the interaction: RR_dist / RR_time < 1, where RR = strikes per crossing at 30 km/h over posted limits.

    python -m avlab.midjudge --quick        # small, prints only
    python -m avlab.midjudge                # the registered run -> results/midjudge/midjudge.json
"""
import argparse
import json
import os

import numpy as np

from avlab.aeb import rate_ratio
from avlab.midblock import LIMIT, RATE, simulate

ARMS = {"time_posted": {}, "time_30": dict(vsl=LIMIT), "dist_posted": dict(mid_judge=1.0), "dist_30": dict(mid_judge=1.0, vsl=LIMIT)}


def ratio_of_ratios(k, n):
    """Interaction of a 2 x 2 table of rates. k, n: strikes and crossings of (time_posted, time_30, dist_posted, dist_30).
    Returns RRR = (k3/n3)/(k2/n2) / ((k1/n1)/(k0/n0)) with a 95 % Wald interval on its log and a two-sided p (normal, Poisson counts:
    var log RRR = sum 1 / k). 0.5 is added to every count when one is 0."""
    from scipy.stats import norm
    k, n = np.asarray(k, float), np.asarray(n, float)
    if (k == 0).any():
        k = k + 0.5
    lr = np.log(k / n)
    est, se = (lr[3] - lr[2]) - (lr[1] - lr[0]), float(np.sqrt((1.0 / k).sum()))
    return {"RRR": float(np.exp(est)), "lo": float(np.exp(est - 1.96 * se)), "hi": float(np.exp(est + 1.96 * se)),
            "p": float(2 * norm.sf(abs(est) / se)), "se_log": se}


def run(copies=20, seconds=480.0, seed=73, warm_s=120.0, area="oakland", rate=RATE):
    """One batch: per arm, one row per copy of (strikes, summed strike speed [m/s], crossings, vehicle-metres, vehicle-seconds)."""
    from examples import _common as C
    from xnet import sim as X
    arm = np.repeat(list(ARMS), copies)
    m, sp = simulate([C.calibrated(mid_rate=rate, **ARMS[a]) for a in arm], seed, seconds, warm_s, area)
    x = np.concatenate([sp.sum(1)[:, :3], m[:, [X.METRICS.index("veh_m"), X.METRICS.index("veh_s")]]], 1)
    return {a: x[arm == a] for a in ARMS}


def run_seeds(seeds, **kw):
    """One process per seed at the same time (2 on 4 cores), then the copies of all seeds together."""
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    if len(seeds) == 1:
        return summary([run(seed=seeds[0], **kw)])
    with ProcessPoolExecutor(2, mp_context=get_context("spawn")) as ex:
        return summary([f.result() for f in [ex.submit(run, seed=s, **kw) for s in seeds]])


def summary(parts):
    rows = {}
    for a in ARMS:
        x = np.concatenate([p[a] for p in parts])
        k, t = x[:, 0], x.sum(0)
        rows[a] = {"copies": len(x), "strikes": int(t[0]), "crossings": int(t[2]), "strike_kmh": float(3.6 * t[1] / max(t[0], 1)),
                   "speed_kmh": float(3.6 * t[3] / max(t[4], 1e-9)), "var_over_mean": float(k.var(ddof=1) / max(k.mean(), 1e-9)),
                   "strikes_by_batch": [int(p[a][:, 0].sum()) for p in parts]}
    return rows


def analyse(rows):
    """H1: RR_dist / RR_time < 1 at two-sided p < 0.05. S1: dist_30 / dist_posted < 1. S2: dist_posted / time_posted > 1. S1 and S2 are
    Holm-corrected as a pair. The rest is descriptive."""
    def rr(a, b):
        return rate_ratio(rows[a]["strikes"], rows[a]["crossings"], rows[b]["strikes"], rows[b]["crossings"])
    out = {"H1_interaction": ratio_of_ratios([rows[a]["strikes"] for a in ARMS], [rows[a]["crossings"] for a in ARMS]),
           "S1_limit_dist": rr("dist_30", "dist_posted"), "S2_dist_vs_time_posted": rr("dist_posted", "time_posted"),
           "limit_time": rr("time_30", "time_posted"), "dist_vs_time_30": rr("dist_30", "time_30")}
    h, s1, s2 = out["H1_interaction"], out["S1_limit_dist"], out["S2_dist_vs_time_posted"]
    out["H1_met"] = bool(h["RRR"] < 1 and h["p"] < 0.05)
    first = min(s1["p"], s2["p"]) <= 0.025
    ok = {n: bool(first and (s["p"] <= 0.025 or (s["p"] <= 0.05 and s["p"] == max(s1["p"], s2["p"])))) for n, s in (("S1", s1), ("S2", s2))}
    out["S1_met"], out["S2_met"] = ok["S1"] and s1["RR"] < 1, ok["S2"] and s2["RR"] > 1
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--seeds", type=int, nargs="+", default=[73, 74])
    a = ap.parse_args()
    rows = run_seeds([71], copies=8, seconds=180.0, warm_s=60.0) if a.quick else run_seeds(a.seeds)
    tests = analyse(rows)
    for n, r in (rows | tests).items():
        print(n, json.dumps(r))
    if not a.quick:
        from xnet import sim as X
        os.makedirs("results/midjudge", exist_ok=True)
        json.dump({"rows": rows, "tests": tests, "seeds": a.seeds, "seconds": 480.0, "warm_s": 120.0, "mid_rate": RATE,
                   "mid_vref": X.Behaviour().mid_vref}, open("results/midjudge/midjudge.json", "w"), indent=1)


if __name__ == "__main__":
    main()
