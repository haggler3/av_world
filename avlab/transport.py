"""Do relative effects measured in a riskier world transport to the calibrated one? (pre-registered 2026-12-11)

    world(f)  = calibrated humans with every avlab.paired.STRESS knob moved a fraction f of the way to its STRESS value
    RR(I, f)  = rate(world(f) + I) / rate(world(f)),   I in {fog: sight 40 m, speed: v0_scale 1.25}
    H1/H3     : Cochran's Q on log RR(I, f) over f in {0, 0.1, 0.3, 1};  H2: log RR(fog, 1) < log RR(fog, 0)

    python -m avlab.transport            # ~25 min on 4 CPU cores -> results/transport/transport.json
    python -m avlab.transport --quick    # smoke run
Hypotheses and thresholds: results/transport/predictions.md (written before the run)."""
import argparse
import json
import os

import numpy as np
from scipy import stats

from avlab.fog import holm, poisson_test

OUT = "results/transport"
FRACS = (0.0, 0.1, 0.3, 1.0)
COPIES = {0.0: 96, 0.1: 32, 0.3: 32, 1.0: 16}
ARMS = {"none": {}, "fog": {"sight": 40.0}, "speed": {"v0_scale": 1.25}}


def world(f, **kw):
    from avlab.paired import STRESS
    from examples import _common as C
    base = C.calibrated()
    return base._replace(**{k: getattr(base, k) + f * (v - getattr(base, k)) for k, v in STRESS.items()}, **kw)


def run(fracs=FRACS, copies=None, seconds=600.0, warm_s=120.0, seed=2027):
    from examples import _common as C
    from xnet import sim as X
    copies = copies or COPIES
    rows = {}
    for f in fracs:                 # one compiled batch per world keeps memory flat
        behs, lab = [], []
        for arm, kw in ARMS.items():
            behs += [world(f, **kw)] * copies[f]
            lab += [arm] * copies[f]
        m = C.run_copies("oakland", behs, warm_s=warm_s, seconds=seconds, seed=seed + int(1000 * f))
        lab = np.asarray(lab)
        for arm in ARMS:
            d = dict(zip(X.METRICS, m[lab == arm].sum(0).tolist()))
            rows[f"{f}/{arm}"] = {"f": f, "arm": arm, "copies": int((lab == arm).sum()), "crashes": int(sum(d[c] for c in X.CRASH_NAMES)),
                                  "by_type": {c: int(d[c]) for c in X.CRASH_NAMES}, "veh_h": d["veh_s"] / 3600,
                                  "speed_kmh": 3.6 * d["veh_m"] / max(d["veh_s"], 1e-9)}
            r = rows[f"{f}/{arm}"]
            print(f"f {f:.1f} {arm:5s} crashes {r['crashes']:5d} veh-h {r['veh_h']:7.0f} rate/1000h {1000 * r['crashes'] / r['veh_h']:7.1f}", flush=True)
    return rows


def log_rr(k1, t1, k0, t0):
    k1, k0 = (k1 + 0.5, k0 + 0.5) if min(k1, k0) == 0 else (k1, k0)
    return float(np.log((k1 / t1) / (k0 / t0))), float(1 / k1 + 1 / k0)


def cochran_q(lr):
    y, v = np.array([a for a, _ in lr]), np.array([b for _, b in lr])
    w = 1 / v
    mu = (w * y).sum() / w.sum()
    q = float((w * (y - mu) ** 2).sum())
    return q, float(stats.chi2.sf(q, len(y) - 1)), float(mu)


def analyse(rows, fracs=FRACS):
    out = {"base_rate_per_1000_vh": {}, "effects": {}}
    for f in fracs:
        n = rows[f"{f}/none"]
        out["base_rate_per_1000_vh"][str(f)] = 1000 * n["crashes"] / n["veh_h"]
        for arm in ("fog", "speed"):
            a = rows[f"{f}/{arm}"]
            rr, lo, hi, p = poisson_test(a["crashes"], a["veh_h"], n["crashes"], n["veh_h"])
            lr, var = log_rr(a["crashes"], a["veh_h"], n["crashes"], n["veh_h"])
            out["effects"][f"{f}/{arm}"] = {"RR": rr, "lo": lo, "hi": hi, "p_vs_1": p, "log_rr": lr, "var": var,
                                           "excess_per_1000_vh": 1000 * (a["crashes"] / a["veh_h"] - n["crashes"] / n["veh_h"])}
    E = out["effects"]
    q1, p1, _ = cochran_q([(E[f"{f}/fog"]["log_rr"], E[f"{f}/fog"]["var"]) for f in fracs])
    a, b = E[f"{fracs[-1]}/fog"], E[f"{fracs[0]}/fog"]
    z2 = (a["log_rr"] - b["log_rr"]) / np.sqrt(a["var"] + b["var"])
    p2 = float(stats.norm.cdf(z2))
    q3, p3, _ = cochran_q([(E[f"{f}/speed"]["log_rr"], E[f"{f}/speed"]["var"]) for f in fracs])
    ps = [p1, p2, p3]
    rej = holm(ps)
    adj = [min(1.0, p * (len(ps) - i)) for i, p in enumerate(sorted(ps))]
    order = np.argsort(ps)
    hadj = [0.0] * 3
    run_max = 0.0
    for i, j in enumerate(order):
        run_max = max(run_max, adj[i])
        hadj[j] = run_max
    out["tests"] = {"H1_fog_heterogeneity": {"Q": q1, "p": p1, "p_holm": hadj[0], "supported": bool(rej[0])},
                    "H2_fog_smaller_in_stress": {"ratio_of_RR": float(np.exp(a["log_rr"] - b["log_rr"])), "z": float(z2), "p": p2,
                                                 "p_holm": hadj[1], "supported": bool(rej[1])},
                    "H3_speed_heterogeneity": {"Q": q3, "p": p3, "p_holm": hadj[2], "supported": bool(rej[2])}}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if a.quick:
        rows = run(copies={f: 2 for f in FRACS}, seconds=60.0, warm_s=60.0)
    else:
        rows = run()
    res = {"rows": rows, **analyse(rows)}
    if not a.quick:
        json.dump(res, open(f"{OUT}/transport.json", "w"), indent=1)
    for k, v in res["effects"].items():
        print(f"{k:10s} RR {v['RR']:6.2f} ({v['lo']:.2f}-{v['hi']:.2f})  excess {v['excess_per_1000_vh']:7.1f} /1000 vh")
    print(json.dumps(res["tests"], indent=1))


if __name__ == "__main__":
    main()
