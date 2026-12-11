"""Is fog worse on fast streets? A pre-registered test of the 2026-12-10 post hoc split, with masks from avlab.linkmask.

One fog bank covers two chosen sets of links: every fast link (limit > 45 km/h, 16 links in Oakland) and a random set of
40 km/h links with 11 times their length (about a quarter of the 40 km/h network). A clear arm and a bank arm (sight 40 m)
run in one compiled program; crashes (avlab.crashlog events) and vehicle-hours are split by region.

    Ff = fast links (all fogged), Fs = fogged 40 km/h links, C = the rest
    RR(R) = lambda_bank(R) / lambda_clear(R)                   exact conditional Poisson test
    RRR   = RR(Ff) / RR(Fs)                                     interaction: exact test on the 2x2 table, conditional on
            the bank share of crashes in each region (a binomial-ratio test via the conditional odds of Fisher's table)

    python -m avlab.fogspeed --quick     # 4 copies per arm, 300 s
    python -m avlab.fogspeed             # results/fogspeed/fogspeed.json
"""
import argparse
import json
import os

import numpy as np
from scipy import stats

from avlab import linkmask as LM
from avlab.fog import holm, poisson_test

SETUP = dict(copies=96, sight=40.0, seconds=600.0, warm_s=120.0, seed=11, slow_k=11.0, slow_seed=1, cut_kmh=45.0)


def masks(net, slow_k=11.0, slow_seed=1, cut_kmh=45.0):
    fast = LM.pool(net, cut_kmh, 1e9)
    slow = LM.matched(net, fast, LM.pool(net, 0.0, cut_kmh), seed=slow_seed, k=slow_k)
    return fast, slow


def region_counts(res, regions):
    """regions: {name: [L] bool}. Returns {name: {arm: (k, veh_h)}} from fogbank.run output."""
    ev = res["events"]
    link, copy = np.asarray(ev["link"], int), np.asarray(ev["copy"], int)
    half = res["copies"]
    out = {}
    for name, m in regions.items():
        out[name] = {}
        for a in ("clear", "bank"):
            in_arm = (copy >= half) == (a == "bank")
            k = int((in_arm & np.asarray(m)[link]).sum()) if len(link) else 0
            out[name][a] = (k, float(np.asarray(res["expo_link_h"][a])[np.asarray(m)].sum()))
    return out


def interaction_test(kb1, tb1, kc1, tc1, kb2, tb2, kc2, tc2):
    """RRR = (kb1/tb1 / (kc1/tc1)) / (kb2/tb2 / (kc2/tc2)). Conditional on each region's total, the bank count is binomial
    with odds (tb/tc) RR. The ratio of those odds is the RRR; Fisher's exact test on [[kb1, kc1], [kb2, kc2]] tests RRR = 1
    after removing the exposure odds, so we test the odds ratio of the table against the exposure odds ratio
    w = (tb1/tc1) / (tb2/tc2), using the noncentral hypergeometric distribution. Returns (rrr, lo, hi, p)."""
    w = (tb1 / tc1) / (tb2 / tc2)
    table = np.array([[kb1, kc1], [kb2, kc2]])
    n1, m1, N = kb1 + kc1, kb1 + kb2, table.sum()
    support = np.arange(max(0, m1 - (N - n1)), min(n1, m1) + 1)

    def pmf(odds):
        return stats.nchypergeom_fisher.pmf(support, N, n1, m1, odds)

    p0 = pmf(w)
    p = float(min(1.0, p0[p0 <= p0[support == kb1][0] * (1 + 1e-7)].sum()))
    orr = (kb1 + 0.5) * (kc2 + 0.5) / ((kc1 + 0.5) * (kb2 + 0.5))  # Haldane point estimate; CI on log scale (Woolf)
    se = np.sqrt(1 / (kb1 + 0.5) + 1 / (kc1 + 0.5) + 1 / (kb2 + 0.5) + 1 / (kc2 + 0.5))
    rrr = orr / w
    return float(rrr), float(rrr * np.exp(-1.96 * se)), float(rrr * np.exp(1.96 * se)), p


def analyse(rc):
    keys = ("rr", "lo", "hi", "p")
    t = {r: poisson_test(rc[r]["bank"][0], rc[r]["bank"][1], rc[r]["clear"][0], rc[r]["clear"][1]) for r in rc}
    ff, fs = rc["fast"], rc["slow"]
    rrr = interaction_test(ff["bank"][0], ff["bank"][1], ff["clear"][0], ff["clear"][1],
                           fs["bank"][0], fs["bank"][1], fs["clear"][0], fs["clear"][1])
    rej = holm([rrr[3], t["new_fast"][3]])
    return {"H1_fast": dict(zip(keys, t["fast"])) | {"success": bool(t["fast"][0] > 1 and t["fast"][3] < 0.05)},
            "S1_interaction_fast_vs_slow": dict(zip(keys, rrr)) | {"holm_reject": rej[0]},
            "S2_new_fast_links": dict(zip(keys, t["new_fast"])) | {"holm_reject": rej[1]},
            "descriptive_slow": dict(zip(keys, t["slow"])), "descriptive_rest": dict(zip(keys, t["rest"]))}


def main():
    from avlab import fogbank as FB
    from xnet import network as NW
    from xnet import sim as X
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default="results/fogspeed/fogspeed.json")
    a = ap.parse_args()
    kw = dict(SETUP) | (dict(copies=4, seconds=300.0, seed=5) if a.quick else {})
    net, _, _ = NW.build("oakland")
    fast, slow = masks(net, kw["slow_k"], kw["slow_seed"], kw["cut_kmh"])
    old = X.patch_links(net, 0.5, seed=0)  # the 2026-12-10 bank
    regions = {"fast": fast, "slow": slow, "rest": ~(fast | slow), "new_fast": fast & ~old}
    res = FB.run(copies=kw["copies"], sight=kw["sight"], seconds=kw["seconds"], warm_s=kw["warm_s"], seed=kw["seed"],
                 mask=fast | slow)
    res["copies"] = kw["copies"]
    rc = region_counts(res, regions)
    an = analyse(rc)
    out = {"setup": kw, "masks": {r: LM.describe(net, m) for r, m in regions.items()}, "counts": rc, "analysis": an,
           "roles": res["roles"], "speed_kmh": res["speed_kmh"], "events": res["events"], "expo_link_h": res["expo_link_h"],
           "regions": {r: np.nonzero(m)[0].tolist() for r, m in regions.items()}}
    print(json.dumps({"masks": out["masks"], "counts": rc, "analysis": an}, indent=1))
    if not a.quick:
        os.makedirs(os.path.dirname(a.out), exist_ok=True)
        json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
