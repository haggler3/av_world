"""Speed adaptation in fog: does slowing to the sight-stopping speed remove the fog crash excess?

`Behaviour.fog_adapt` (default 0 = off) lowers a human driver's desired speed in fog (`Behaviour.sight` > 0):

    v_sd = b (sqrt(1 + 2 s / b) - 1)            speed that stops within sight s after a 1 s reaction at braking b
    v0'  = v0 - c * max(v0 - v_sd, 0)           c = fog_adapt, the share of the way down to v_sd

Arms (Oakland, all-human calibrated drivers, one compiled run): clear; 40 m sight with c = 0, 0.5, 1.

    lambda = k / t   crashes per vehicle-hour;  RR = lambda_a / lambda_b
    test:  k_a ~ Binomial(k_a + k_b, t_a / (t_a + t_b)) under RR = 1   (exact conditional Poisson, avlab.fog.poisson_test)

    python -m avlab.fogadapt --quick     # 4 copies per arm, 300 s, seed 5
    python -m avlab.fogadapt             # the 2026-12-09 run -> results/fogadapt/fogadapt.json
"""
import argparse
import json
import os

import numpy as np

from avlab.fog import holm, poisson_test

# (name, sight [m], fog_adapt)
ARMS = (("clear", 0.0, 0.0), ("fog", 40.0, 0.0), ("half", 40.0, 0.5), ("full", 40.0, 1.0))


def v_sd(sight, b):
    """Speed [m/s] that stops within `sight` metres after a 1 s reaction at constant braking `b` [m/s^2]."""
    return b * (np.sqrt(1.0 + 2.0 * sight / b) - 1.0)


def run(arms=ARMS, copies=48, seconds=600.0, warm_s=120.0, seed=9):
    from examples import _common as C
    from xnet import sim as X
    behs, lab = [], []
    for name, s, c in arms:
        behs += [C.calibrated(sight=s, fog_adapt=c)] * copies
        lab += [name] * copies
    m = C.run_copies("oakland", behs, warm_s=warm_s, seconds=seconds, seed=seed)
    lab = np.asarray(lab)
    rows = {}
    for name, s, c in arms:
        d = dict(zip(X.METRICS, m[lab == name].sum(0).tolist()))
        rows[name] = {"sight_m": s, "fog_adapt": c, "copies": int((lab == name).sum()),
                      "crashes": int(sum(d[k] for k in X.CRASH_NAMES)), "by_type": {k: int(d[k]) for k in X.CRASH_NAMES},
                      "veh_h": d["veh_s"] / 3600, "veh_km": d["veh_m"] / 1000,
                      "speed_kmh": 3.6 * d["veh_m"] / max(d["veh_s"], 1e-9), "finished": int(d["finished"])}
    return rows


def compare(a, b, exposure="veh_h"):
    rr, lo, hi, p = poisson_test(a["crashes"], a[exposure], b["crashes"], b[exposure])
    return {"RR": rr, "lo": lo, "hi": hi, "p": p}


def analyse(rows):
    """H1: full vs fog (per vehicle-hour). Secondary (Holm over 3): half vs fog, full vs clear, full vs fog per vehicle-km."""
    out = {"H1_full_vs_fog": compare(rows["full"], rows["fog"])}
    sec = {"half_vs_fog": compare(rows["half"], rows["fog"]), "full_vs_clear": compare(rows["full"], rows["clear"]),
           "full_vs_fog_per_km": compare(rows["full"], rows["fog"], "veh_km")}
    for k, r in zip(sec, holm([v["p"] for v in sec.values()])):
        sec[k]["holm_reject"] = bool(r)
    out["secondary"] = sec
    out["fog_vs_clear"] = compare(rows["fog"], rows["clear"])
    out["speed_cost_full"] = 1 - rows["full"]["speed_kmh"] / rows["fog"]["speed_kmh"]
    out["speed_cost_half"] = 1 - rows["half"]["speed_kmh"] / rows["fog"]["speed_kmh"]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default="results/fogadapt/fogadapt.json")
    a = ap.parse_args()
    kw = dict(copies=4, seconds=300.0, seed=5) if a.quick else {}
    rows = run(**kw)
    res = analyse(rows)
    for name, r in rows.items():
        print(f"{name:6s} copies {r['copies']:3d} crashes {r['crashes']:4d} veh-h {r['veh_h']:7.1f} "
              f"rate/1000h {1000 * r['crashes'] / r['veh_h']:6.1f} speed {r['speed_kmh']:.1f} km/h  types {r['by_type']}")
    print(json.dumps(res, indent=1))
    if not a.quick:
        os.makedirs(os.path.dirname(a.out), exist_ok=True)
        json.dump({"rows": rows, "analysis": res, "setup": {"arms": ARMS, "copies": 48, "seconds": 600, "warm_s": 120,
                                                             "seed": 9, "area": "oakland"}}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
