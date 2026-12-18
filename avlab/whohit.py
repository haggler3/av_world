"""Who hits whom: the other party of each rear-end crash in a mixed AV / human city.

`avlab.crashlog` now records, for every rear-end striker, the leader it ran into (slot, AV flag, kind, speed). This module
uses it to split rear-end crashes by pair (striker -> struck) in a city where a share `p_av` of cars are the simulator's
rule-based AVs, and to ask the question the real AV crash reports raise: are AVs mostly the ones being hit from behind?

    pairs     n[a, b] = rear-end crashes with striker type a and struck type b, a, b in {human, AV}
    H1        share s = n[H, A] / (n[H, A] + n[A, H]) > 1/2
              under "type does not change who strikes", the follower of a mixed pair is equally likely to be either type,
              so n[H, A] ~ Binomial(n[H, A] + n[A, H], 1/2); exact two-sided binomial test
    S1        struck rate:  (rear-ended AVs per AV-hour) / (rear-ended humans per human-hour), exact conditional Poisson test
    S2        striker rate: (AV strikers per AV-hour) / (human strikers per human-hour)
              Holm over S1, S2. "human" is every vehicle that is not an AV (cars, buses, vans, bikes).

    python -m avlab.whohit --quick     # 8 copies, 300 s
    python -m avlab.whohit             # the 2026-12-18 run -> results/whohit/whohit.json
"""
import argparse
import json
import os

import numpy as np
from scipy import stats

from avlab.fog import holm, poisson_test

TYPES = ("human", "AV")


def pair_counts(rows, t0=-np.inf):
    """2 x 2 matrix n[striker_av, struck_av] of rear-end rows (role 1 with a known leader) logged at t >= t0."""
    keep = (rows["role"] == 1) & (rows["other"] >= 0) & (rows["t"] >= t0)
    n = np.zeros((2, 2), int)
    np.add.at(n, (rows["av"][keep].astype(int), rows["other_av"][keep].astype(int)), 1)
    return n


def share_test(n_ha, n_ah):
    """H1: share of mixed rear-end pairs in which a human strikes an AV. Returns share, 95 % Clopper-Pearson interval, p."""
    m = n_ha + n_ah
    if m == 0:
        return {"share": float("nan"), "lo": 0.0, "hi": 1.0, "p": 1.0, "n": 0}
    ci = stats.binomtest(int(n_ha), int(m), 0.5).proportion_ci(0.95, method="exact")
    return {"share": n_ha / m, "lo": float(ci.low), "hi": float(ci.high),
            "p": float(stats.binomtest(int(n_ha), int(m), 0.5).pvalue), "n": int(m)}


def run(copies=48, seconds=600.0, warm_s=120.0, seed=18, p_av=0.5, cap=512, **knobs):
    """Rear-end pair counts and AV / human exposure in an Oakland with a share p_av of AVs, one compiled program."""
    import jax
    import jax.numpy as jnp

    from avlab import crashlog as CL
    from examples import _common as C
    from xnet import network as NW
    from xnet import sim as X
    net, geo, _ = NW.build("oakland")
    J, nh = X.to_jnp(net), jnp.asarray(net["nh"])
    B = jax.tree.map(lambda *x: jnp.asarray(x, jnp.float32), *[C.calibrated(p_av=float(p_av), **knobs)] * copies)
    st = jax.vmap(X.reset, in_axes=(0, None, None))(jax.random.split(jax.random.PRNGKey(seed), copies), J, 1024)
    lg = CL.Logger(J, nh, B, cap=cap, chunk_s=60.0)
    st, _ = lg.run(st, warm_s)
    m0 = np.asarray(st.m)
    st, buf = lg.run(st, seconds)
    m = (np.asarray(st.m) - m0).sum(0)
    rows = CL.table(buf)
    d = dict(zip(X.METRICS, m.tolist()))
    n = pair_counts(rows)
    rear = (rows["role"] == 1)
    return {"pairs": n.tolist(), "rear_rows": int(rear.sum()), "rear_no_leader": int((rear & (rows["other"] < 0)).sum()),
            "av_h": d["av_veh_s"] / 3600, "human_h": (d["veh_s"] - d["av_veh_s"]) / 3600,
            "crashes": int(sum(d[c] for c in X.CRASH_NAMES)), "rear_end_counter": int(d["rear-end"]) if "rear-end" in d else None,
            "closing_kmh": {f"{TYPES[a]}->{TYPES[b]}": float(3.6 * np.median((rows["v"] - rows["other_v"])[rear & (rows["other"] >= 0)
                                                                             & (rows["av"] == a) & (rows["other_av"] == b)]))
                            if n[a, b] else None for a in (0, 1) for b in (0, 1)},
            "struck_kind": {f"{TYPES[a]}->{TYPES[b]}": np.bincount(rows["other_kind"][rear & (rows["other"] >= 0) & (rows["av"] == a)
                                                                                    & (rows["other_av"] == b)], minlength=4).tolist()
                            for a in (0, 1) for b in (0, 1)},
            "copies": copies, "seconds": seconds, "warm_s": warm_s, "seed": seed, "p_av": p_av, "knobs": knobs}


def analyse(r):
    n = np.asarray(r["pairs"])
    out = {"H1_share_human_strikes_AV": share_test(n[0, 1], n[1, 0])}
    struck_av, struck_h = n[:, 1].sum(), n[:, 0].sum()
    strike_av, strike_h = n[1, :].sum(), n[0, :].sum()
    for key, (k1, k2) in {"S1_struck_rate_AV_vs_human": (struck_av, struck_h), "S2_striker_rate_AV_vs_human": (strike_av, strike_h)}.items():
        rr, lo, hi, p = poisson_test(int(k1), r["av_h"], int(k2), r["human_h"])
        out[key] = {"RR": rr, "lo": lo, "hi": hi, "p": p, "k": [int(k1), int(k2)]}
    sec = ["S1_struck_rate_AV_vs_human", "S2_striker_rate_AV_vs_human"]
    for k, rej in zip(sec, holm([out[k]["p"] for k in sec])):
        out[k]["holm_reject"] = bool(rej)
    h = out["H1_share_human_strikes_AV"]
    out["H1_met"] = bool(h["share"] > 0.5 and h["p"] < 0.05)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--copies", type=int, default=48)
    ap.add_argument("--seconds", type=float, default=600.0)
    a = ap.parse_args()
    r = run(copies=8, seconds=300.0, warm_s=60.0, sight=25.0) if a.quick else run(copies=a.copies, seconds=a.seconds, sight=25.0)
    t = analyse(r)
    print(json.dumps(r, indent=1))
    print(json.dumps(t, indent=1))
    if not a.quick:
        os.makedirs("results/whohit", exist_ok=True)
        json.dump({"run": r, "tests": t}, open("results/whohit/whohit.json", "w"), indent=1)


if __name__ == "__main__":
    main()
