"""How deadly are the pedestrian strikes? Impact speed -> fatality risk on any crash log, and a test of city speed limits.

The crash log (`avlab.crashlog`) stores the speed v of each vehicle just before contact. A strike at 15 km/h and one at 60 km/h
both count as 1 there. This module weights them with a logistic risk curve. The odds of death grow by 1.11 per km/h (meta-analysis
of 20 studies, Hussain et al. 2019, Accid. Anal. Prev. 129). The 50 % point, 57 km/h, is from the preliminary 2018 conference
abstract of the same team; `sensitivity` moves it by 10 km/h either way.

    P(v) = 1 / (1 + exp(-ln(1.11) (v - 57)))          v in km/h
    D    = sum of P(v_i) over strikes i               expected pedestrian deaths
    delta_a = D_a / vehicle-km_a                      of arm a

Test of delta_a / delta_b = 1: permutation of the copies over the two arms. A copy is one independent city, so clusters of
strikes in one copy are handled. Interval: bootstrap over copies.

    python -m avlab.severity --quick      # 6 copies per arm, prints only
    python -m avlab.severity              # Oakland at night: posted limits, 40 and 30 km/h city limits -> results/severity/severity.json
"""
import argparse
import json
import os

import numpy as np

V50, ODDS = 57.0, 1.11  # km/h, odds ratio per km/h
ARMS = {"posted": 0.0, "cap40": 40.0, "cap30": 30.0}  # city-wide limit [km/h], 0 = the posted limits
OUT = "results/severity/severity.json"


def p_fatal(v_kmh):
    """Risk that a pedestrian struck at v_kmh dies."""
    return 1.0 / (1.0 + np.exp(-np.log(ODDS) * (np.asarray(v_kmh, float) - V50)))


def per_copy(rows, copies):
    """Strikes and expected deaths per copy [copies] from a crash-log table (avlab.crashlog.table)."""
    ok = rows["role"] == 4
    c = rows["copy"][ok]
    return np.bincount(c, minlength=copies), np.bincount(c, weights=p_fatal(3.6 * rows["v"][ok]), minlength=copies)


def ratio_test(xa, ta, xb, tb, reps=20000, seed=0):
    """RR = (sum xa / sum ta) / (sum xb / sum tb) for per-copy totals x and exposures t. Two-sided permutation p of the rate
    difference over copies, and a percentile bootstrap interval of RR over copies."""
    xa, ta, xb, tb = (np.asarray(x, float) for x in (xa, ta, xb, tb))
    rng = np.random.default_rng(seed)
    x, t, n, m = np.r_[xa, xb], np.r_[ta, tb], len(xa), len(xa) + len(xb)
    order = np.argsort(rng.random((reps, m)), 1)
    xs, ts = x[order], t[order]
    d = xs[:, :n].sum(1) / ts[:, :n].sum(1) - xs[:, n:].sum(1) / ts[:, n:].sum(1)
    obs = xa.sum() / ta.sum() - xb.sum() / tb.sum()
    p = (1 + (np.abs(d) >= abs(obs) - 1e-12).sum()) / (reps + 1)
    i, j = rng.integers(0, n, (reps, n)), rng.integers(0, m - n, (reps, m - n))
    with np.errstate(divide="ignore", invalid="ignore"):
        b = (xa[i].sum(1) / ta[i].sum(1)) / (xb[j].sum(1) / tb[j].sum(1))
        rr = (xa.sum() / ta.sum()) / (xb.sum() / tb.sum())
    lo, hi = np.nanpercentile(b, [2.5, 97.5])
    return {"RR": float(rr), "lo": float(lo), "hi": float(hi), "p": float(p)}


def ratio_of_ratios(xa, ya, xb, yb, reps=20000, seed=0):
    """(sum xa / sum xb) / (sum ya / sum yb): does arm a cut x (deaths) by more than y (strikes)? Exposure cancels. Bootstrap
    over copies, two-sided p = 2 min(P(R* >= 1), P(R* <= 1))."""
    xa, ya, xb, yb = (np.asarray(x, float) for x in (xa, ya, xb, yb))
    rng = np.random.default_rng(seed)
    i, j = rng.integers(0, len(xa), (reps, len(xa))), rng.integers(0, len(xb), (reps, len(xb)))
    with np.errstate(divide="ignore", invalid="ignore"):
        r = (xa[i].sum(1) / ya[i].sum(1)) / (xb[j].sum(1) / yb[j].sum(1))
    r = r[np.isfinite(r)]  # a resample without strikes has no ratio
    lo, hi = np.percentile(r, [2.5, 97.5])
    p = 2 * min((1 + (r >= 1).sum()) / (len(r) + 1), (1 + (r <= 1).sum()) / (len(r) + 1))
    return {"RR": float((xa.sum() / ya.sum()) / (xb.sum() / yb.sum())), "lo": float(lo), "hi": float(hi), "p": float(min(p, 1.0))}


def run(copies=48, seconds=600.0, seed=33, warm_s=120.0, area="oakland"):
    """The arms in one compiled program. Returns {arm: per-copy strikes, deaths, vehicle-km; pooled speed, impact speeds}."""
    from avlab import lights as LT
    from xnet import sim as X
    arm = np.repeat(list(ARMS), copies)
    vsl = [ARMS[a] / 3.6 for a in arm]
    net, rows, _, m = LT.simulate([0] * len(arm), seed, seconds, warm_s, area=area, vsl=vsl)
    k, d = per_copy(rows, len(arm))
    ix = {n: i for i, n in enumerate(X.METRICS)}
    v0 = np.asarray(net["link_v"]) * 3.6
    out = {}
    for a in ARMS:
        s, q = arm == a, (arm[rows["copy"]] == a) & (rows["role"] == 4)
        out[a] = {"copies": copies, "strikes": k[s].tolist(), "deaths": d[s].tolist(), "veh_km": (m[s, ix["veh_m"]] / 1000).tolist(),
                  "speed_kmh": float(3.6 * m[s, ix["veh_m"]].sum() / m[s, ix["veh_s"]].sum()),
                  "all_crashes": int(sum(m[s, ix[c]].sum() for c in X.CRASH_NAMES)),
                  "impact_kmh": np.round(3.6 * rows["v"][q], 2).tolist(), "posted_kmh": np.round(v0[rows["link"][q]], 1).tolist()}
    return out


def analyse(rows):
    """H2: expected deaths per km, cap40 / posted. S2: strikes per km, same arms. S3: deaths ratio / strikes ratio.
    S4: expected deaths per km, cap30 / cap40. (S1 is in avlab.lightseb; Holm over S1 to S4 is applied there.)"""
    def t(what, a, b):
        return ratio_test(rows[a][what], rows[a]["veh_km"], rows[b][what], rows[b]["veh_km"])
    a, b = rows["cap40"], rows["posted"]
    out = {"H2_deaths_cap40_vs_posted": t("deaths", "cap40", "posted"), "S2_strikes_cap40_vs_posted": t("strikes", "cap40", "posted"),
           "S3_deaths_ratio_over_strikes_ratio": ratio_of_ratios(a["deaths"], a["strikes"], b["deaths"], b["strikes"]),
           "S4_deaths_cap30_vs_cap40": t("deaths", "cap30", "cap40"), "deaths_cap30_vs_posted": t("deaths", "cap30", "posted"),
           "strikes_cap30_vs_posted": t("strikes", "cap30", "posted")}
    h = out["H2_deaths_cap40_vs_posted"]
    out["H2_met"] = bool(h["RR"] < 1 and h["p"] < 0.05)
    return out


def sensitivity(rows, shifts=(-10.0, 0.0, 10.0)):
    """Expected deaths per arm and the cap40 / posted ratio when the 50 % point of the risk curve moves by `shifts` km/h."""
    out = []
    for s in shifts:
        d = {a: float(p_fatal(np.asarray(r["impact_kmh"]) - s).sum()) for a, r in rows.items()}
        km = {a: sum(r["veh_km"]) for a, r in rows.items()}
        out.append({"v50": V50 + s, "deaths": d, "RR_cap40_vs_posted": (d["cap40"] / km["cap40"]) / (d["posted"] / km["posted"])})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    rows = run(copies=6, seconds=120.0, warm_s=60.0, seed=1) if a.quick else run()
    tests = analyse(rows)
    for n, r in rows.items():
        print(n, "strikes", sum(r["strikes"]), "deaths", round(sum(r["deaths"]), 2), "km", round(sum(r["veh_km"])), "km/h", round(r["speed_kmh"], 2))
    for n, r in tests.items():
        print(n, r)
    if not a.quick:
        os.makedirs(os.path.dirname(OUT), exist_ok=True)
        json.dump({"area": "oakland", "seed": 33, "seconds": 600.0, "sight_ped": 30.0, "rows": rows, "tests": tests}, open(OUT, "w"), indent=1)


if __name__ == "__main__":
    main()
