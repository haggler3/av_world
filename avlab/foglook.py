"""Look twice in fog: a fogged driver who must yield stands at the line before it accepts a gap (`Behaviour.gap_wait`).

With `Behaviour.sight_gap` (2026-12-16) a fogged human driver judges a gap only against cross traffic within `sight`
metres of the junction, and junction crashes rose tenfold. `Behaviour.gap_wait = W` (default 0 = off) adds the advice
drivers get for blind junctions: stop, wait, look again. A fogged yielder (stop sign, left turn, right on red) accepts a
gap only after it has stood at the line for W seconds; any car that comes into sight during the wait blocks the gap.

Why it might not help: at the moment of acceptance the hidden stretch [sight, v t_crit] is as long as it was before the
wait, so a car just beyond sight still arrives in sight / v seconds. Waiting helps only through what changes while the
driver stands: it enters from rest instead of rolling, and the drivers behind it bunch up.

    junction crashes  k = angle + left-turn
    lambda           = k / x                       per 1000 vehicle-km x (the wait slows the city, so per km, not per hour)
    RR               = lambda(look W) / lambda(no look), both at sight 30 m with sight_gap on
    test             : k_W ~ Binomial(k_W + k_0, t_W / (t_W + t_0)) under RR = 1   (exact conditional Poisson)

    python -m avlab.foglook --quick     # 8 copies per arm, 300 s
    python -m avlab.foglook             # the 2026-12-17 run -> results/foglook/foglook.json
"""
import argparse
import json
import os

import numpy as np

from avlab.fog import holm, poisson_test

JUNCTION = ("angle", "left-turn")
# arm name -> (sight [m], sight_gap, gap_wait [s])
ARMS = {"fog+gap": (30.0, 1.0, 0.0), "look 3 s": (30.0, 1.0, 3.0), "look 6 s": (30.0, 1.0, 6.0)}


def hidden_arrival(sight, v_kmh):
    """Seconds until a car just beyond sight reaches the junction at speed v: the same before and after any wait."""
    return sight / max(v_kmh / 3.6, 1e-9)


def run(arms=ARMS, copies=48, seconds=600.0, warm_s=120.0, seed=17):
    """Crash counts, exposure, speed and finished trips per arm, all arms in one compiled program."""
    from examples import _common as C
    from xnet import sim as X
    behs, lab = [], []
    for name, (s, g, w) in arms.items():
        behs += [C.calibrated(sight=float(s), sight_gap=float(g), gap_wait=float(w))] * copies
        lab += [name] * copies
    m = C.run_copies("oakland", behs, warm_s=warm_s, seconds=seconds, seed=seed)
    lab = np.asarray(lab)
    rows = {}
    for name in arms:
        d = dict(zip(X.METRICS, m[lab == name].sum(0).tolist()))
        rows[name] = {"sight_m": arms[name][0], "sight_gap": arms[name][1], "gap_wait_s": arms[name][2],
                      "copies": int((lab == name).sum()),
                      "junction": int(sum(d[c] for c in JUNCTION)), "crashes": int(sum(d[c] for c in X.CRASH_NAMES)),
                      "by_type": {c: int(d[c]) for c in X.CRASH_NAMES}, "veh_h": d["veh_s"] / 3600, "veh_km": d["veh_m"] / 1000,
                      "speed_kmh": 3.6 * d["veh_m"] / max(d["veh_s"], 1e-9), "finished": int(d["finished"])}
    return rows


def analyse(rows, base="fog+gap", main="look 3 s", dose="look 6 s"):
    """Rates per vehicle-km (the wait slows the city, and a slower city has fewer crashes per hour). H1: junction crashes,
    look 3 s vs no look (RR < 1). Secondaries (Holm over 2): all crashes look 3 s vs no look; junction crashes look 6 s vs
    look 3 s. The per-vehicle-hour ratio is reported, not tested."""
    def test(a, b, key, expo="veh_km"):
        rr, lo, hi, p = poisson_test(rows[a][key], rows[a][expo], rows[b][key], rows[b][expo])
        return {"RR": rr, "lo": lo, "hi": hi, "p": p, "k": [rows[a][key], rows[b][key]], "exposure": expo}
    out = {"H1_junction_look_vs_none": test(main, base, "junction"),
           "junction_per_veh_h_look_vs_none": test(main, base, "junction", "veh_h"),
           "S1_all_look_vs_none": test(main, base, "crashes"),
           "S2_junction_6s_vs_3s": test(dose, main, "junction")}
    sec = ["S1_all_look_vs_none", "S2_junction_6s_vs_3s"]
    for k, r in zip(sec, holm([out[k]["p"] for k in sec])):
        out[k]["holm_reject"] = bool(r)
    h1 = out["H1_junction_look_vs_none"]
    out["H1_met"] = bool(h1["RR"] < 1 and h1["p"] < 0.05)
    out["speed_cost_pct"] = {k: 100 * (1 - rows[k]["speed_kmh"] / rows[base]["speed_kmh"]) for k in rows}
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
        print(f"{k:9s} copies {r['copies']:3d}  junction {r['junction']:4d}  all {r['crashes']:4d}  veh-h {r['veh_h']:7.1f}  "
              f"junction/1000h {1000 * r['junction'] / r['veh_h']:6.2f}  speed {r['speed_kmh']:.2f} km/h  "
              f"finished {r['finished']}  {r['by_type']}")
    for k, t in tests.items():
        print(k, t)
    if not a.quick:
        os.makedirs("results/foglook", exist_ok=True)
        json.dump({"rows": rows, "tests": tests, "copies": a.copies, "seconds": a.seconds, "seed": 17},
                  open("results/foglook/foglook.json", "w"), indent=1)


if __name__ == "__main__":
    main()
