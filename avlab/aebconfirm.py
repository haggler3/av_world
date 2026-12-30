"""Emergency braking that waits for a second detection: can one rule fix both missed pedestrians and false alarms?
(`Behaviour.aeb_confirm` of the last `Behaviour.aeb_window` steps, default off; `Behaviour.aeb_false_s`, how long a false detection lasts.)

`avlab.aebmiss` and `avlab.aebfalse` left a dilemma. Without a memory the system lets go of the brake in every missed frame and strikes
pedestrians. With a 1 s memory it holds on to false detections and is struck from behind. A tracker asks for m detections in n frames
before it believes an object, and only then remembers it. Oakland at night, half of the human-driven cars and vans carry AEB that misses
half of its 0.2 s frames, with RATE false detections per hour of driving; followers need 0.7 to 1.5 s to notice hard braking:

    raw            acts on every detection, no memory
    mem            acts on every detection, 1 s memory
    conf_mem       acts after 2 detections in 3 steps, then a 1 s memory
    mem_long       as mem, but a false detection lasts 1 s instead of one step
    conf_mem_long  as conf_mem, with those long false detections

In every arm a detection counts only from the step in which the pedestrian stepped out and was in range, so waiting has its true cost.
The outcome adds two kinds of crash of cars with AEB: pedestrian strikes, and being struck from behind.

    python -m avlab.aebconfirm --quick     # small, prints only
    python -m avlab.aebconfirm             # the registered run -> results/aebconfirm/aebconfirm.json
"""
import argparse
import json
import multiprocessing
import os

import numpy as np

from avlab.aeb import COLS, RANGE, SHARE, SIGHT, rate_ratio, simulate
from avlab.fog import holm

MISS, HOLD, RATE = 0.5, 1.0, 180.0
# (aeb_confirm, aeb_window, aeb_hold_s, aeb_false_s)
ARMS = {"raw": (1.0, 1.0, 0.0, 0.0), "mem": (1.0, 1.0, HOLD, 0.0), "conf_mem": (2.0, 3.0, HOLD, 0.0),
        "mem_long": (1.0, 1.0, HOLD, 1.0), "conf_mem_long": (2.0, 3.0, HOLD, 1.0)}


def overrides(arm):
    m, n, hold, last = ARMS[arm]
    return dict(sight_ped=SIGHT, p_aeb=SHARE, aeb_ped=RANGE, aeb_miss=MISS, aeb_miss_s=0.2, aeb_false=RATE, react_lead=1.0,
                aeb_confirm=m, aeb_window=n, aeb_hold_s=hold, aeb_false_s=last)


def run(copies=16, seconds=600.0, seeds=(101,), warm_s=120.0, area="oakland"):
    """{arm: totals over all copies and seeds}. `with` / `without`: cars and vans with and without AEB."""
    from examples import _common as C
    from xnet import sim as X
    arm = np.repeat(list(ARMS), copies)
    behs = [C.calibrated(**overrides(a)) for a in arm]
    jobs = [(behs, s, seconds, warm_s, area) for s in seeds]
    if len(jobs) == 1:
        parts = [simulate(*jobs[0])]
    else:  # one process per seed, two at a time
        with multiprocessing.get_context("spawn").Pool(2) as pool:
            parts = pool.starmap(simulate, jobs, chunksize=1)
    ms, sps = zip(*parts)
    out = {}
    for a in ARMS:
        m = np.concatenate([x[arm == a] for x in ms])
        sp = np.concatenate([x[arm == a] for x in sps])                 # [copies, 3 groups, len(COLS)]
        d = dict(zip(X.METRICS, m.sum(0).tolist()))
        k = sp[:, 1, COLS.index("rear_struck")] + sp[:, 1, COLS.index("strikes")]
        out[a] = {"copies": len(m), **{g: dict(zip(COLS, sp.sum(0)[i].tolist())) for i, g in enumerate(("without", "with"))},
                  "crashes": int(sum(d[n] for n in X.CRASH_NAMES)), "speed_kmh": 3.6 * d["veh_m"] / max(d["veh_s"], 1e-9),
                  "both_var_over_mean": float(k.var(ddof=1) / max(k.mean(), 1e-9))}
    return out


def analyse(rows):
    """Per km of cars with AEB. H1: strikes + struck from behind, conf_mem / raw < 1. Secondary (Holm): S1 struck, conf_mem / mem;
    S2 struck, conf_mem_long / conf_mem. The rest is descriptive."""
    def rr(a, b, *keys):
        x, y = rows[a]["with"], rows[b]["with"]
        return rate_ratio(round(sum(x[k] for k in keys)), x["veh_m"] / 1000, round(sum(y[k] for k in keys)), y["veh_m"] / 1000)
    both = ("strikes", "rear_struck")
    out = {"H1_both_conf_mem_vs_raw": rr("conf_mem", "raw", *both), "S1_struck_conf_mem_vs_mem": rr("conf_mem", "mem", "rear_struck"),
           "S2_struck_conf_mem_long_vs_conf_mem": rr("conf_mem_long", "conf_mem", "rear_struck"),
           "both_conf_mem_vs_mem": rr("conf_mem", "mem", *both), "strikes_conf_mem_vs_mem": rr("conf_mem", "mem", "strikes"),
           "both_conf_mem_long_vs_mem_long": rr("conf_mem_long", "mem_long", *both)}
    sec = ["S1_struck_conf_mem_vs_mem", "S2_struck_conf_mem_long_vs_conf_mem"]
    for n, r in zip(sec, holm([out[n]["p"] for n in sec])):
        out[n]["holm_reject"] = bool(r)
    h = out["H1_both_conf_mem_vs_raw"]
    out["H1_met"] = bool(h["RR"] < 1 and h["p"] < 0.05)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--analyse", action="store_true", help="only redo the tests from the saved counts")
    ap.add_argument("--copies", type=int, default=16)
    ap.add_argument("--seeds", type=int, nargs="+", default=[101, 102])
    a = ap.parse_args()
    path = "results/aebconfirm/aebconfirm.json"
    if a.analyse:
        d = json.load(open(path))
        d["tests"] = analyse(d["rows"])
        json.dump(d, open(path, "w"), indent=1)
        for n, r in d["tests"].items():
            print(n, json.dumps(r))
        return
    kw = dict(copies=4, seconds=180.0, warm_s=60.0, seeds=(100,)) if a.quick else dict(copies=a.copies, seeds=a.seeds)
    rows = run(**kw)
    tests = analyse(rows)
    for n, r in {**rows, **tests}.items():
        print(n, json.dumps(r))
    if not a.quick:
        os.makedirs("results/aebconfirm", exist_ok=True)
        json.dump({"rows": rows, "tests": tests, "seeds": a.seeds, "seconds": 600.0, "miss": MISS, "share": SHARE, "rate_per_hour": RATE,
                   "aeb_ped": RANGE, "sight_ped": SIGHT, "arms": ARMS}, open(path, "w"), indent=1)


if __name__ == "__main__":
    main()
