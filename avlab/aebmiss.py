"""Missed pedestrians in emergency braking: does it matter how long a miss lasts, at the same share of missed frames?
(`Behaviour.aeb_miss`, `Behaviour.aeb_miss_s`, `Behaviour.aeb_hold_s`; default 0 = no misses, no memory.)

`avlab.aeb` gave cars an AEB whose sensor never fails. Here it fails to detect a pedestrian with probability `aeb_miss`, drawn once
per (car, crosswalk, spell of `aeb_miss_s` seconds). Every arm with misses misses the same share of frames, so a per-frame recall
score cannot tell them apart. What differs is the length of a spell:

    none        no car has AEB
    perfect     every human-driven car and van has AEB that sees pedestrians up to 40 m
    flicker     the same, and half of the 0.2 s frames are misses, independently
    second      the same share of misses in spells of 1 s
    persistent  the same share, one draw for the whole encounter: half of the pedestrians are never seen
    flicker_mem, second_mem   flicker and second with a memory: a pedestrian seen within the last second still counts as seen

Without memory the system lets go of the brake in a missed frame. A memory cannot change `persistent` (one draw for good). All cities are at night (drivers see pedestrians within 30 m).

    python -m avlab.aebmiss --quick     # small, prints only
    python -m avlab.aebmiss             # the registered run -> results/aebmiss/aebmiss.json
"""
import argparse
import json
import multiprocessing
import os

import numpy as np

from avlab.aeb import COLS, RANGE, SIGHT, rate_ratio, simulate
from avlab.fog import holm

MISS = 0.5
# arm: (share of cars with AEB, aeb_miss, aeb_miss_s, aeb_hold_s)
ARMS = {"none": (0.0, 0.0, 0.0, 0.0), "perfect": (1.0, 0.0, 0.0, 0.0), "persistent": (1.0, MISS, 0.0, 0.0), "second": (1.0, MISS, 1.0, 0.0),
        "flicker": (1.0, MISS, 0.2, 0.0), "second_mem": (1.0, MISS, 1.0, 1.0), "flicker_mem": (1.0, MISS, 0.2, 1.0)}


def run(copies=24, seconds=600.0, seeds=(81,), warm_s=120.0, area="oakland"):
    """{arm: totals over all copies and seeds}. veh_km, strikes and activations are those of cars and vans (the vehicles AEB fits)."""
    from examples import _common as C
    from xnet import sim as X
    arm = np.repeat(list(ARMS), copies)
    behs = [C.calibrated(sight_ped=SIGHT, p_aeb=p, aeb_ped=RANGE, aeb_miss=q, aeb_miss_s=s, aeb_hold_s=h) for p, q, s, h in (ARMS[a] for a in arm)]
    jobs = [(behs, s, seconds, warm_s, area, 1024, 1.0) for s in seeds]
    if len(jobs) == 1:
        parts = [simulate(*jobs[0])]
    else:  # one process per seed, two at a time
        with multiprocessing.get_context("spawn").Pool(2) as pool:
            parts = pool.starmap(simulate, jobs, chunksize=1)
    ms, sps = zip(*parts)
    out = {}
    for a in ARMS:
        m = np.concatenate([x[arm == a] for x in ms])
        d = dict(zip(X.METRICS, m.sum(0).tolist()))
        car = np.concatenate([x[arm == a][:, 1] for x in sps])           # [copies, len(COLS)], group 1 = cars and vans
        c = dict(zip(COLS, car.sum(0).tolist()))
        k = car[:, COLS.index("strikes")]
        out[a] = {"copies": len(m), "strikes": round(c["strikes"]), "veh_km": c["veh_m"] / 1000, "activations": round(c["activations"]),
                  "strike_kmh": 3.6 * c["strike_speed"] / max(c["strikes"], 1), "speed_kmh": 3.6 * d["veh_m"] / max(d["veh_s"], 1e-9),
                  "all_strikes": int(d["pedestrian"]), "rear": int(d["imp_rear_n"]), "crashes": int(sum(d[n] for n in X.CRASH_NAMES)),
                  "strikes_var_over_mean": float(k.var(ddof=1) / max(k.mean(), 1e-9))}
    return out


def analyse(rows):
    """H1: strikes per car-km, flicker_mem / flicker < 1. Secondary (Holm): S1 persistent / flicker, S2 second_mem / second."""
    def rr(a, b, key="strikes"):
        return rate_ratio(rows[a][key], rows[a]["veh_km"], rows[b][key], rows[b]["veh_km"])
    out = {"H1_flicker_mem_vs_flicker": rr("flicker_mem", "flicker"), "S1_persistent_vs_flicker": rr("persistent", "flicker"),
           "S2_second_mem_vs_second": rr("second_mem", "second"), "flicker_mem_vs_perfect": rr("flicker_mem", "perfect")}
    out.update({f"{a}_vs_none": rr(a, "none") for a in ARMS if a != "none"})
    sec = ["S1_persistent_vs_flicker", "S2_second_mem_vs_second"]
    for n, r in zip(sec, holm([out[n]["p"] for n in sec])):
        out[n]["holm_reject"] = bool(r)
    h = out["H1_flicker_mem_vs_flicker"]
    out["H1_met"] = bool(h["RR"] < 1 and h["p"] < 0.05)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--analyse", action="store_true", help="only redo the tests from the saved counts")
    ap.add_argument("--copies", type=int, default=24)
    ap.add_argument("--seeds", type=int, nargs="+", default=[81, 82])
    a = ap.parse_args()
    path = "results/aebmiss/aebmiss.json"
    if a.analyse:
        d = json.load(open(path))
        d["tests"] = analyse(d["rows"])
        json.dump(d, open(path, "w"), indent=1)
        for n, r in d["tests"].items():
            print(n, json.dumps(r))
        return
    kw = dict(copies=4, seconds=180.0, warm_s=60.0, seeds=(80,)) if a.quick else dict(copies=a.copies, seeds=a.seeds)
    rows = run(**kw)
    tests = analyse(rows)
    for n, r in {**rows, **tests}.items():
        print(n, json.dumps(r))
    if not a.quick:
        os.makedirs("results/aebmiss", exist_ok=True)
        json.dump({"rows": rows, "tests": tests, "seeds": a.seeds, "seconds": 600.0, "miss": MISS, "aeb_ped": RANGE, "sight_ped": SIGHT,
                   "arms": ARMS}, open(path, "w"), indent=1)


if __name__ == "__main__":
    main()
