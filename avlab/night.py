"""Night: drivers see cars by their lights but see pedestrians late (`Behaviour.sight_ped`, default 0 = off).

A human driver sees a pedestrian on a crosswalk only within `sight_ped` metres; a busy crosswalk farther away neither stops
nor holds the driver back. Cars, signals and stop lines stay visible. AVs (lidar) are unaffected. The question: does a
half-AV city also protect pedestrians from its *human* drivers at night? An AV that stops for a pedestrian it sees stops
the human behind it, who sees the AV's lights.

    k_H = pedestrian strikes by human-driven vehicles,  x_H = human vehicle-km
    RR  = (k_H / x_H)[night mixed] / (k_H / x_H)[night human]      H1: RR < 1
    test: k_1 ~ Binomial(k_1 + k_2, x_1 / (x_1 + x_2)) under RR = 1   (exact conditional Poisson)

    python -m avlab.night --quick      # 8 copies per arm, 300 s
    python -m avlab.night              # the 2026-12-21 run -> results/night/night.json
"""
import argparse
import json
import os

import numpy as np

from avlab.fog import holm, poisson_test

# arm name -> (p_av, sight_ped [m])
ARMS = {"day mixed": (0.5, 0.0), "night human": (0.0, 30.0), "night mixed": (0.5, 30.0)}


def split(d):
    """Counters of one arm (dict over xnet.sim.METRICS) -> human / AV pedestrian strikes and km."""
    return {"ped_h": int(d["pedestrian"] - d["av_pedestrian"]), "ped_av": int(d["av_pedestrian"]),
            "km_h": (d["veh_m"] - d["av_veh_m"]) / 1000, "km_av": d["av_veh_m"] / 1000}


def run(arms=ARMS, copies=48, seconds=600.0, warm_s=120.0, seed=21):
    """Counts and exposure per arm, all arms in one compiled program."""
    from examples import _common as C
    from xnet import sim as X
    behs, lab = [], []
    for name, (p, s) in arms.items():
        behs += [C.calibrated(p_av=float(p), sight_ped=float(s))] * copies
        lab += [name] * copies
    m = C.run_copies("oakland", behs, warm_s=warm_s, seconds=seconds, seed=seed)
    lab = np.asarray(lab)
    rows = {}
    for name in arms:
        d = dict(zip(X.METRICS, m[lab == name].sum(0).tolist()))
        rows[name] = {"p_av": arms[name][0], "sight_ped_m": arms[name][1], "copies": int((lab == name).sum()),
                      **split(d), "crashes": int(sum(d[c] for c in X.CRASH_NAMES)),
                      "by_type": {c: int(d[c]) for c in X.CRASH_NAMES}, "peds": int(d["peds"]),
                      "veh_km": d["veh_m"] / 1000, "speed_kmh": 3.6 * d["veh_m"] / max(d["veh_s"], 1e-9),
                      "imp_ped_kmh": 3.6 * d["imp_ped_speed"] / max(d["imp_ped_n"], 1)}
    return rows


def analyse(rows):
    """H1 spillover (night mixed vs night human, human strikes per human km); S1 night vs day (mixed, human strikes);
    S2 AV vs human at night (mixed). Holm over S1, S2."""
    def t(k1, x1, k2, x2):
        rr, lo, hi, p = poisson_test(k1, x1, k2, x2)
        return {"RR": rr, "lo": lo, "hi": hi, "p": p, "k": [k1, k2], "km": [x1, x2]}
    nm, nh, dm = rows["night mixed"], rows["night human"], rows["day mixed"]
    out = {"H1_spillover": t(nm["ped_h"], nm["km_h"], nh["ped_h"], nh["km_h"]),
           "S1_night_vs_day_human": t(nm["ped_h"], nm["km_h"], dm["ped_h"], dm["km_h"]),
           "S2_av_vs_human_night": t(nm["ped_av"], nm["km_av"], nm["ped_h"], nm["km_h"])}
    sec = ["S1_night_vs_day_human", "S2_av_vs_human_night"]
    for k, r in zip(sec, holm([out[k]["p"] for k in sec])):
        out[k]["holm_reject"] = bool(r)
    h1 = out["H1_spillover"]
    out["H1_met"] = bool(h1["RR"] < 1 and h1["p"] < 0.05)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--copies", type=int, default=48)
    ap.add_argument("--seconds", type=float, default=600.0)
    a = ap.parse_args()
    rows = run(copies=8, seconds=300.0, warm_s=60.0) if a.quick else run(copies=a.copies, seconds=a.seconds)
    tests = analyse(rows)
    for k, r in rows.items():
        print(k, {x: (round(v, 2) if isinstance(v, float) else v) for x, v in r.items()})
    for k, v in tests.items():
        print(k, v)
    if not a.quick:
        os.makedirs("results/night", exist_ok=True)
        json.dump({"rows": rows, "tests": tests, "copies": a.copies, "seconds": a.seconds, "seed": 21},
                  open("results/night/night.json", "w"), indent=1)


if __name__ == "__main__":
    main()
