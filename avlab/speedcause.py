"""Is speed the cause of the fog crash excess on fast streets? Change the speed limit on chosen streets and fog them again.

On 2026-12-11 fog at 40 m sight raised crashes 7.58x on Oakland's 16 links at 56-64 km/h and 1.27x on a length-matched set of
40 km/h links (avlab.fogspeed, seed 11). Fast links are few and lie on a few corridors, so "fast" and "these corridors" were
not separated. Here the same masks and seed are used, and only the limit changes (avlab.linkmask.set_limit):

    Ff = links > 45 km/h (16), Fs = 40 km/h links with 11x Ff's length (seed 1); fog bank on Ff | Fs, sight 40 m
    run "raise": limit on Fs set to 56 km/h       (both arms)
    run "lower": limit on Ff set to 40 km/h       (both arms, a fixed fog speed limit)
    RR_run(R) = lambda_bank(R) / lambda_clear(R)  exact conditional Poisson test
    H1 : RR_raise(Fs) > 1
    S1 : RR_raise(Fs) / RR_base(Fs) > 1           base = results/fogspeed/fogspeed.json (2026-12-11, same seed, limit 40)
    S2 : RR_lower(Ff) / RR_base(Ff) < 1
    interaction tests: avlab.fogspeed.interaction_test (noncentral hypergeometric at the exposure odds ratio); Holm over S1, S2

    python -m avlab.speedcause --quick          # 4 copies per arm, 300 s, both runs
    python -m avlab.speedcause --run raise      # results/speedcause/raise.json
    python -m avlab.speedcause --run lower      # results/speedcause/lower.json
    python -m avlab.speedcause --analyse        # results/speedcause/speedcause.json
"""
import argparse
import json
import os

import numpy as np

from avlab import fogspeed as FS
from avlab.fog import holm, poisson_test

SETUP = dict(FS.SETUP) | dict(raise_kmh=56.0, lower_kmh=40.0)
KEYS = ("rr", "lo", "hi", "p")


def limits_for(run, fast, slow, raise_kmh=56.0, lower_kmh=40.0):
    return {"raise": ((slow, raise_kmh),), "lower": ((fast, lower_kmh),), "base": ()}[run]


def counts_of(res, fast, slow):
    regions = {"fast": fast, "slow": slow, "rest": ~(fast | slow)}
    return FS.region_counts(res, regions)


def rr(c):
    return dict(zip(KEYS, poisson_test(c["bank"][0], c["bank"][1], c["clear"][0], c["clear"][1])))


def ratio(c1, c2):
    """(RR in c1) / (RR in c2), each c = {"bank": (k, t), "clear": (k, t)}; independent runs or regions."""
    out = FS.interaction_test(c1["bank"][0], c1["bank"][1], c1["clear"][0], c1["clear"][1],
                              c2["bank"][0], c2["bank"][1], c2["clear"][0], c2["clear"][1])
    return dict(zip(KEYS, out))


def analyse(raise_c, lower_c, base_c):
    h1 = rr(raise_c["slow"])
    s1 = ratio(raise_c["slow"], base_c["slow"])
    s2 = ratio(lower_c["fast"], base_c["fast"])
    rej = holm([s1["p"], s2["p"]])
    return {"H1_raised_slow_links": h1 | {"success": bool(h1["rr"] > 1 and h1["p"] < 0.05)},
            "S1_raised_vs_base_slow": s1 | {"holm_reject": bool(rej[0] and s1["rr"] > 1)},
            "S2_lowered_vs_base_fast": s2 | {"holm_reject": bool(rej[1] and s2["rr"] < 1)},
            "descriptive": {"base_slow": rr(base_c["slow"]), "base_fast": rr(base_c["fast"]),
                            "raise_fast": rr(raise_c["fast"]), "lower_fast": rr(lower_c["fast"]),
                            "lower_slow": rr(lower_c["slow"]), "raise_rest": rr(raise_c["rest"]),
                            "lower_rest": rr(lower_c["rest"])}}


def run_one(run, kw, out=None):
    from avlab import fogbank as FB
    from xnet import network as NW
    net, _, _ = NW.build("oakland")
    fast, slow = FS.masks(net, kw["slow_k"], kw["slow_seed"], kw["cut_kmh"])
    res = FB.run(copies=kw["copies"], sight=kw["sight"], seconds=kw["seconds"], warm_s=kw["warm_s"], seed=kw["seed"],
                 mask=fast | slow, limits=limits_for(run, fast, slow, kw["raise_kmh"], kw["lower_kmh"]))
    res["copies"] = kw["copies"]
    res = res | {"setup": kw | {"run": run}, "region_counts": counts_of(res, fast, slow)}
    print(run, json.dumps(res["region_counts"]), res["speed_kmh"])
    if out:
        os.makedirs(os.path.dirname(out), exist_ok=True)
        json.dump(res, open(out, "w"), indent=1)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--run", choices=["raise", "lower"])
    ap.add_argument("--analyse", action="store_true")
    ap.add_argument("--dir", default="results/speedcause")
    a = ap.parse_args()
    if a.quick:
        kw = SETUP | dict(copies=4, seconds=300.0, seed=5)
        for r in ("raise", "lower"):
            run_one(r, kw)
        return
    if a.run:
        run_one(a.run, SETUP, os.path.join(a.dir, f"{a.run}.json"))
    if a.analyse:
        base = json.load(open("results/fogspeed/fogspeed.json"))
        assert all(base["setup"][k] == SETUP[k] for k in FS.SETUP), "base run used another setup"
        rc = {r: json.load(open(os.path.join(a.dir, f"{r}.json")))["region_counts"] for r in ("raise", "lower")}
        an = analyse(rc["raise"], rc["lower"], base["counts"])
        sp = {r: json.load(open(os.path.join(a.dir, f"{r}.json")))["speed_kmh"] for r in ("raise", "lower")}
        out = {"setup": SETUP, "counts": {"raise": rc["raise"], "lower": rc["lower"], "base": base["counts"]},
               "speed_kmh": sp | {"base": base["speed_kmh"]}, "analysis": an}
        print(json.dumps(out, indent=1))
        json.dump(out, open(os.path.join(a.dir, "speedcause.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
