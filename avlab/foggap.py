"""Fog at junctions: limited sight hides arriving cross traffic from a driver judging a gap (`Behaviour.sight_gap`).

Until 2026-12-16 fog (`Behaviour.sight`) only hid what lay ahead of a driver on its own path: the leader, a stop line,
a crosswalk, a parked van. A driver waiting to turn or cross still judged its gap against every car arriving on a
conflicting approach, however far away and however thick the fog. `Behaviour.sight_gap = 1` (default 0 = off) closes
that gap: a fogged human driver counts a car as arriving only if the car is within `sight` metres of the junction.
Cars already in the box and drivers waiting at the line are still seen.

The road-design rule this mirrors is the intersection sight triangle (AASHTO Green Book, ch. 9): a driver on the minor
road needs a clear view of d_ISD = v_major * t_g of the major road, with a critical gap t_g of about 7.5 s for a left
turn from a stop by a passenger car. With sight s < d_ISD the driver cannot see whether the gap is safe.

    junction crashes  k = angle + left-turn crashes (conflicts at a crossing point inside a box)
    lambda           = k / t                       per 1000 vehicle-hours t
    RR               = lambda(sight_gap on) / lambda(sight_gap off), both arms at the same sight s
    test             : k_on ~ Binomial(k_on + k_off, t_on / (t_on + t_off)) under RR = 1   (exact conditional Poisson)

    python -m avlab.foggap --quick     # 4 copies per arm, 300 s
    python -m avlab.foggap             # the 2026-12-16 run -> results/foggap/foggap.json
"""
import argparse
import json
import os

import numpy as np

from avlab.fog import holm, poisson_test

JUNCTION = ("angle", "left-turn")
# arm name -> (sight [m], sight_gap)
ARMS = {"clear": (0.0, 0.0), "fog": (30.0, 0.0), "fog+gap": (30.0, 1.0)}


def isd(v_kmh, t_gap=7.5):
    """Intersection sight distance [m] along the major road: the distance a major-road car covers in the critical gap."""
    return v_kmh / 3.6 * t_gap


def hidden_share(sight, v_kmh, t_crit):
    """Share of the critical gap a driver cannot check: 1 - sight / (v t_crit), clipped to [0, 1]."""
    return float(np.clip(1.0 - sight / max(v_kmh / 3.6 * t_crit, 1e-9), 0.0, 1.0))


def run(arms=ARMS, copies=48, seconds=600.0, warm_s=120.0, seed=16):
    """Crash counts and exposure per arm, all arms in one compiled program (copies per arm)."""
    from examples import _common as C
    from xnet import sim as X
    behs, lab = [], []
    for name, (s, g) in arms.items():
        behs += [C.calibrated(sight=float(s), sight_gap=float(g))] * copies
        lab += [name] * copies
    m = C.run_copies("oakland", behs, warm_s=warm_s, seconds=seconds, seed=seed)
    lab = np.asarray(lab)
    rows = {}
    for name in arms:
        d = dict(zip(X.METRICS, m[lab == name].sum(0).tolist()))
        rows[name] = {"sight_m": arms[name][0], "sight_gap": arms[name][1], "copies": int((lab == name).sum()),
                      "junction": int(sum(d[c] for c in JUNCTION)), "crashes": int(sum(d[c] for c in X.CRASH_NAMES)),
                      "by_type": {c: int(d[c]) for c in X.CRASH_NAMES}, "veh_h": d["veh_s"] / 3600,
                      "speed_kmh": 3.6 * d["veh_m"] / max(d["veh_s"], 1e-9), "finished": int(d["finished"])}
    return rows


def analyse(rows):
    """H1: junction crashes, fog+gap vs fog. Secondaries (Holm over 2): all crashes fog+gap vs fog; junction fog vs clear."""
    def test(a, b, key):
        rr, lo, hi, p = poisson_test(rows[a][key], rows[a]["veh_h"], rows[b][key], rows[b]["veh_h"])
        return {"RR": rr, "lo": lo, "hi": hi, "p": p, "k": [rows[a][key], rows[b][key]]}
    out = {"H1_junction_gap_vs_fog": test("fog+gap", "fog", "junction"),
           "S1_all_gap_vs_fog": test("fog+gap", "fog", "crashes"),
           "S2_junction_fog_vs_clear": test("fog", "clear", "junction")}
    sec = ["S1_all_gap_vs_fog", "S2_junction_fog_vs_clear"]
    for k, r in zip(sec, holm([out[k]["p"] for k in sec])):
        out[k]["holm_reject"] = bool(r)
    out["H1_met"] = bool(out["H1_junction_gap_vs_fog"]["RR"] > 1 and out["H1_junction_gap_vs_fog"]["p"] < 0.05)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--copies", type=int, default=48)
    ap.add_argument("--seconds", type=float, default=600.0)
    a = ap.parse_args()
    rows = run(copies=4, seconds=300.0, warm_s=60.0) if a.quick else run(copies=a.copies, seconds=a.seconds)
    tests = analyse(rows)
    for k, r in rows.items():
        print(f"{k:8s} copies {r['copies']:3d}  junction {r['junction']:4d}  all {r['crashes']:4d}  veh-h {r['veh_h']:7.1f}  "
              f"junction/1000h {1000 * r['junction'] / r['veh_h']:6.2f}  speed {r['speed_kmh']:.1f} km/h  {r['by_type']}")
    for k, t in tests.items():
        print(k, t)
    if not a.quick:
        os.makedirs("results/foggap", exist_ok=True)
        json.dump({"rows": rows, "tests": tests, "copies": a.copies, "seconds": a.seconds}, open("results/foggap/foggap.json", "w"), indent=1)


if __name__ == "__main__":
    main()
