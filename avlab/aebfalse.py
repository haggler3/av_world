"""False alarms in emergency braking, with followers who need time to react: what does the memory that repairs missed pedestrians cost?
(`Behaviour.aeb_false`, false alarms per hour of driving, and `Behaviour.react_lead`, a reaction time to a braking leader; both default 0.)

`avlab.aebmiss` showed that a 1 s memory repairs single-frame misses. The same memory also keeps a false detection alive. A false alarm
is one 0.2 s step of the hardest braking the road allows; with a memory of 1 s it lasts 1.2 s. The driver behind notices hard braking only
after their own reaction time (0.7 to 1.5 s). Oakland at night, half of the human-driven cars and vans carry AEB that misses half of its
frames, one at a time (drivers see pedestrians within 30 m):

    raw_false           no memory, RATE false alarms per hour of driving
    mem_false           1 s memory, the same rate of false alarms
    mem_false_instant   as mem_false, but followers see the leader's speed at once (the simulator's default)

The outcomes are rear-end crashes in which a car with AEB is struck from behind, and pedestrian strikes by cars with AEB, per km those cars
drive. `break_even` turns the two into the false-alarm rate at which the memory causes as many extra rear-end crashes as it prevents strikes.

    python -m avlab.aebfalse --quick     # small, prints only
    python -m avlab.aebfalse             # the registered run -> results/aebfalse/aebfalse.json
"""
import argparse
import json
import multiprocessing
import os

import numpy as np

from avlab.aeb import COLS, RANGE, SHARE, SIGHT, rate_ratio, simulate
from avlab.fog import holm

MISS, HOLD, RATE = 0.5, 1.0, 180.0
# (aeb_hold_s, aeb_false, react_lead)
ARMS = {"raw_false": (0.0, RATE, 1.0), "mem_false": (HOLD, RATE, 1.0),
        "mem_false_instant": (HOLD, RATE, 0.0)}


def overrides(arm):
    hold, rate, react = ARMS[arm]
    return dict(sight_ped=SIGHT, p_aeb=SHARE, aeb_ped=RANGE, aeb_miss=MISS, aeb_miss_s=0.2, aeb_hold_s=hold, aeb_false=rate, react_lead=react)


def run(copies=32, seconds=600.0, seeds=(91,), warm_s=120.0, area="oakland"):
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
        k = sp[:, 1, COLS.index("rear_struck")]
        out[a] = {"copies": len(m), **{g: dict(zip(COLS, sp.sum(0)[i].tolist())) for i, g in enumerate(("without", "with"))},
                  "rear": int(d["imp_rear_n"]), "rear_closing_kmh": 3.6 * d["imp_rear_closing"] / max(d["imp_rear_n"], 1),
                  "strikes": int(d["pedestrian"]), "crashes": int(sum(d[n] for n in X.CRASH_NAMES)),
                  "speed_kmh": 3.6 * d["veh_m"] / max(d["veh_s"], 1e-9), "struck_var_over_mean": float(k.var(ddof=1) / max(k.mean(), 1e-9))}
    return out


def break_even(rows, n=20000, seed=0):
    """False alarms per 1000 km at which the memory adds as many rear-end crashes as it prevents strikes, assuming the extra crashes grow
    in proportion to the alarms and the prevented strikes do not depend on them: x = (strikes prevented per km) / (extra rear-end
    crashes per alarm), both from mem_false against raw_false. Interval: every count k redrawn from
    Gamma(k + 1/2), Jeffreys; a draw in which the memory adds no rear-end crash gives infinity."""
    rng = np.random.default_rng(seed)
    def draw(a, key):  # noqa: E306
        w = rows[a]["with"]
        return np.concatenate([[w[key]], rng.gamma(w[key] + 0.5, size=n)])
    km = {a: rows[a]["with"]["veh_m"] / 1000 for a in rows}
    saved = draw("raw_false", "strikes") / km["raw_false"] - draw("mem_false", "strikes") / km["mem_false"]
    cost = draw("mem_false", "rear_struck") / rows["mem_false"]["with"]["alarms"] - draw("raw_false", "rear_struck") / rows["raw_false"]["with"]["alarms"]
    x = 1000 * np.where(cost > 0, np.maximum(saved, 0) / np.where(cost > 0, cost, 1.0), np.inf)
    lo, hi = np.quantile(x[1:], [0.025, 0.975], method="nearest")
    return {"alarms_per_1000km": float(x[0]), "lo": float(lo), "hi": float(hi), "extra_rear_per_1000_alarms": float(1000 * cost[0]),
            "strikes_prevented_per_1000km": float(1000 * saved[0])}


def analyse(rows):
    """H1: with false alarms, rear-end crashes in which a car with AEB is struck, per km, mem_false / raw_false > 1.
    Secondary (Holm): S1 the same outcome, mem_false / mem_false_instant (does the reaction time matter?), S2 strikes by cars with AEB,
    mem_false / raw_false."""
    def rr(a, b, key):
        x, y = rows[a]["with"], rows[b]["with"]
        return rate_ratio(round(x[key]), x["veh_m"] / 1000, round(y[key]), y["veh_m"] / 1000)
    out = {"H1_struck_mem_false_vs_raw_false": rr("mem_false", "raw_false", "rear_struck"),
           "S1_struck_mem_false_vs_instant": rr("mem_false", "mem_false_instant", "rear_struck"),
           "S2_strikes_mem_false_vs_raw_false": rr("mem_false", "raw_false", "strikes"),
           "break_even": break_even(rows)}
    sec = ["S1_struck_mem_false_vs_instant", "S2_strikes_mem_false_vs_raw_false"]
    for n, r in zip(sec, holm([out[n]["p"] for n in sec])):
        out[n]["holm_reject"] = bool(r)
    h = out["H1_struck_mem_false_vs_raw_false"]
    out["H1_met"] = bool(h["RR"] > 1 and h["p"] < 0.05)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--analyse", action="store_true", help="only redo the tests from the saved counts")
    ap.add_argument("--copies", type=int, default=32)
    ap.add_argument("--seeds", type=int, nargs="+", default=[91, 92])
    a = ap.parse_args()
    path = "results/aebfalse/aebfalse.json"
    if a.analyse:
        d = json.load(open(path))
        d["tests"] = analyse(d["rows"])
        json.dump(d, open(path, "w"), indent=1)
        for n, r in d["tests"].items():
            print(n, json.dumps(r))
        return
    kw = dict(copies=6, seconds=180.0, warm_s=60.0, seeds=(90,)) if a.quick else dict(copies=a.copies, seeds=a.seeds)
    rows = run(**kw)
    tests = analyse(rows)
    for n, r in {**rows, **tests}.items():
        print(n, json.dumps(r))
    if not a.quick:
        os.makedirs("results/aebfalse", exist_ok=True)
        json.dump({"rows": rows, "tests": tests, "seeds": a.seeds, "seconds": 600.0, "miss": MISS, "share": SHARE, "rate_per_hour": RATE,
                   "aeb_ped": RANGE, "sight_ped": SIGHT, "arms": ARMS}, open(path, "w"), indent=1)


if __name__ == "__main__":
    main()
