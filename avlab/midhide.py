"""Parked cars that hide pedestrians who cross between the junctions (`Behaviour.mid_hide`, default 0 = an open kerb): how much kerb has to
be kept clear, and does emergency braking make up for it?

A pedestrian between parked cars sees an approaching car only within D metres. One that is farther away is not waited for. Its driver sees
the pedestrian when they step out, and brakes one reaction time later. D follows from the clear kerb c (`sight_line`).

Arms, one compiled program, copies split evenly:

    open                      nothing is hidden
    d10 d15 d20 d30 d45       parked cars, D = 10 to 45 m
    open_aeb  d15_aeb         every car and van brakes by itself for a pedestrian within 40 m

    python -m avlab.midhide --quick        # small, prints only
    python -m avlab.midhide                # the registered run -> results/midhide/midhide.json
"""
import argparse
import json
import os

import numpy as np

from avlab.aeb import rate_ratio
from avlab.fog import holm
from avlab.midblock import RATE, simulate
from avlab.midjudge import ratio_of_ratios

AEB = dict(p_aeb=1.0, aeb_ped=40.0)
DOSE = (10.0, 15.0, 20.0, 30.0, 45.0)
ARMS = {"open": {}, **{f"d{d:.0f}": dict(mid_hide=d) for d in DOSE}, "open_aeb": AEB, "d15_aeb": dict(mid_hide=15.0, **AEB)}


def sight_line(clear, eye=0.5, offset=1.8):
    """How far away [m] a pedestrian sees an approaching driver, when `clear` metres of kerb towards that driver hold no parked car. The
    pedestrian's eyes are `eye` metres behind the outer edge of the parked cars, the driver's `offset` metres outside it. The line between
    them passes the corner of the first parked car: D = clear (1 + offset / eye)."""
    return clear * (1.0 + offset / eye)


def clear_kerb(sight, eye=0.5, offset=1.8):
    """The kerb [m] that has to be kept clear to see `sight` metres (the inverse of sight_line)."""
    return sight / (1.0 + offset / eye)


def run(copies=8, seconds=480.0, seed=111, warm_s=120.0, area="oakland", rate=RATE):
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
    """Strikes per crossing. H1: d15_aeb / open < 1. Secondary (Holm): S1 d20 / open > 1, S2 d30 / d20 < 1. The rest is descriptive."""
    def rr(a, b):
        return rate_ratio(rows[a]["strikes"], rows[a]["crossings"], rows[b]["strikes"], rows[b]["crossings"])
    out = {"H1_d15_aeb_vs_open": rr("d15_aeb", "open"), "S1_d20_vs_open": rr("d20", "open"), "S2_d30_vs_d20": rr("d30", "d20")}
    for n, r in zip(("S1_d20_vs_open", "S2_d30_vs_d20"), holm([out["S1_d20_vs_open"]["p"], out["S2_d30_vs_d20"]["p"]])):
        out[n]["holm_reject"] = bool(r)
    for a in ("d10", "d15", "d30", "d45", "open_aeb"):
        out[f"{a}_vs_open"] = rr(a, "open")
    out["d15_aeb_vs_d15"], out["d15_aeb_vs_open_aeb"] = rr("d15_aeb", "d15"), rr("d15_aeb", "open_aeb")
    four = ("open", "open_aeb", "d15", "d15_aeb")
    out["interaction_aeb_x_hidden"] = ratio_of_ratios([rows[a]["strikes"] for a in four], [rows[a]["crossings"] for a in four])
    h, s1, s2 = out["H1_d15_aeb_vs_open"], out["S1_d20_vs_open"], out["S2_d30_vs_d20"]
    out["H1_met"] = bool(h["RR"] < 1 and h["p"] < 0.05)
    out["S1_met"], out["S2_met"] = s1["holm_reject"] and s1["RR"] > 1, s2["holm_reject"] and s2["RR"] < 1
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--seeds", type=int, nargs="+", default=[111, 112])
    a = ap.parse_args()
    rows = run_seeds([110], copies=3, seconds=180.0, warm_s=60.0) if a.quick else run_seeds(a.seeds)
    tests = analyse(rows)
    for n, r in (rows | tests).items():
        print(n, json.dumps(r))
    if not a.quick:
        os.makedirs("results/midhide", exist_ok=True)
        json.dump({"rows": rows, "tests": tests, "seeds": a.seeds, "seconds": 480.0, "warm_s": 120.0, "mid_rate": RATE, "arms": ARMS,
                   "clear_kerb_m": {f"d{d:.0f}": round(clear_kerb(d), 2) for d in DOSE}}, open("results/midhide/midhide.json", "w"), indent=1)


if __name__ == "__main__":
    main()
