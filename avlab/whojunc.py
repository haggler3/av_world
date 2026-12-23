"""Who meets whom at junctions: the other party of junction and lane-change crashes in a mixed AV / human city.

`xnet.sim.step(diag=True)` now returns, for a car in a junction conflict, the vehicle on the other side of the conflict
point (`j_other`) and, for a lane changer that crashes, the car it cut into (`lc_other`). `avlab.crashlog` writes them
into each row's `other*` columns. This module turns junction rows into crash pairs and asks whether the simulator's AVs
ever crash into each other at a junction.

    pairs      each junction crash is one unordered pair {i, j} (copy, step, two slots); a pair is HH, HA or AA
    ends       q = (2 n_AA + n_HA) / (2 n): the share of crash ends that are AVs
    mixing     under random mixing of ends (types independent within a pair), E[n_AA] ~ n q^2 (exact conditional mean
               used) and M = n_AA / E[n_AA]; M < 1 means AVs meet each other less often than chance
    H1 test    exact conditional test given n and the AV end count (Levene 1949, the Hardy-Weinberg exact test):
               P(n_HA = h) = n! / (n_HH! h! n_AA!) * 2^h * nA! nH! / (2n)!, two-sided p = sum of P(h') <= P(h_obs)
    S1         lane-change crashes between an AV and a human: share with a human lane changer > 1/2 (exact binomial)
    S2         junction-crash involvement per vehicle-hour, AV / human (exact conditional Poisson test); Holm over S1, S2

    python -m avlab.whojunc --quick              # 8 copies, 300 s
    python -m avlab.whojunc --seed 19 --out a    # one half of the 2026-12-19 run (96 copies, 600 s)
    python -m avlab.whojunc --merge a b          # pool halves -> results/whojunc/whojunc.json
"""
import argparse
import json
import os
from math import lgamma, log

import numpy as np
from scipy import stats

from avlab.fog import holm, poisson_test
from avlab.whohit import share_test

OUT = "results/whojunc"
KNOBS = dict(sight=30.0, sight_gap=1.0)  # fogged humans judge gaps within 30 m (2026-12-16); AVs see as usual


def junction_pairs(rows):
    """Unordered junction-crash pairs from crash-log rows (role 2 with a known other party).
    Returns dict copy, step, a, b (slots, a < b), av_a, av_b; a pair logged from both sides counts once."""
    k = (rows["role"] == 2) & (rows["other"] >= 0)
    seen, out = set(), []
    for c, t, s, o, sa, oa in zip(rows["copy"][k], np.round(rows["t"][k] * 10).astype(int), rows["slot"][k], rows["other"][k],
                                  rows["av"][k], rows["other_av"][k]):
        key = (int(c), int(t), min(int(s), int(o)), max(int(s), int(o)))
        if key in seen:
            continue
        seen.add(key)
        out.append(key + ((int(sa), int(oa)) if s < o else (int(oa), int(sa))))
    a = np.array(out, int).reshape(-1, 6)
    return {"copy": a[:, 0], "step": a[:, 1], "a": a[:, 2], "b": a[:, 3], "av_a": a[:, 4], "av_b": a[:, 5]}


def pair_types(p):
    """(n_HH, n_HA, n_AA) of a pair table."""
    s = p["av_a"] + p["av_b"]
    return int((s == 0).sum()), int((s == 1).sum()), int((s == 2).sum())


def _logp(n, h, nA):
    """log P(n_HA = h | n pairs, nA AV ends) under random mixing (Levene 1949)."""
    nAA, nHH, nH = (nA - h) // 2, n - h - (nA - h) // 2, 2 * n - nA
    return (lgamma(n + 1) - lgamma(nHH + 1) - lgamma(h + 1) - lgamma(nAA + 1) + h * log(2)
            + lgamma(nA + 1) + lgamma(nH + 1) - lgamma(2 * n + 1))


def mixing_test(n_hh, n_ha, n_aa):
    """Random-mixing test of crash pairs. Returns M = n_AA / E[n_AA], E[n_AA], q, the exact two-sided p, and the one-sided
    p for too few AA pairs (P(n_AA <= observed))."""
    n, nA = n_hh + n_ha + n_aa, 2 * n_aa + n_ha
    if n == 0:
        return {"M": float("nan"), "exp_aa": 0.0, "q": float("nan"), "p": 1.0, "p_low": 1.0, "n": 0}
    hs = np.arange(nA % 2, min(nA, 2 * n - nA) + 1, 2)
    lp = np.array([_logp(n, int(h), nA) for h in hs])
    pr = np.exp(lp - lp.max())
    pr /= pr.sum()
    obs = pr[hs == n_ha][0]
    q = nA / (2 * n)
    lo, hi = (stats.chi2.ppf(0.025, 2 * n_aa) / 2 if n_aa else 0.0), stats.chi2.ppf(0.975, 2 * n_aa + 2) / 2
    exp_aa = float((pr * (nA - hs) / 2).sum())  # exact conditional mean of n_AA (n q^2 is its large-n limit)
    # M_lo, M_hi: approximate 95 % interval, exact Poisson limits of n_AA divided by E[n_AA] (ignores the noise in E)
    return {"M": n_aa / exp_aa if exp_aa > 0 else float("nan"), "M_lo": lo / exp_aa if exp_aa > 0 else float("nan"),
            "M_hi": hi / exp_aa if exp_aa > 0 else float("nan"), "exp_aa": exp_aa, "exp_aa_nq2": n * q * q, "q": q,
            "p": float(min(1.0, pr[pr <= obs * (1 + 1e-9)].sum())), "p_low": float(pr[hs >= n_ha].sum()), "n": int(n),
            "counts": [n_hh, n_ha, n_aa]}


def run(copies=96, seconds=600.0, warm_s=120.0, seed=19, p_av=0.5, cap=512, **knobs):
    """Junction and lane-change pairs plus AV / human exposure in an Oakland with a share p_av of AVs."""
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
    d = dict(zip(X.METRICS, ((np.asarray(st.m) - m0).sum(0)).tolist()))
    rows = CL.table(buf)
    p = junction_pairs(rows)
    j = rows["role"] == 2
    lc = (rows["role"] == 3) & (rows["other"] >= 0)
    lc_n = np.zeros((2, 2), int)
    np.add.at(lc_n, (rows["av"][lc], rows["other_av"][lc]), 1)
    return {"junction_types": list(pair_types(p)), "junction_rows": int(j.sum()), "junction_rows_av": int((j & (rows["av"] == 1)).sum()),
            "junction_no_other": int((j & (rows["other"] < 0)).sum()),
            "lc_pairs": lc_n.tolist(), "lc_rows": int((rows["role"] == 3).sum()),
            "av_h": d["av_veh_s"] / 3600, "human_h": (d["veh_s"] - d["av_veh_s"]) / 3600,
            "crashes": int(sum(d[c] for c in X.CRASH_NAMES)),
            "box_counter": int(d["angle"] + d["left-turn"]), "copies": copies, "seconds": seconds, "warm_s": warm_s, "seed": seed,
            "p_av": p_av, "knobs": knobs,
            "pairs": {k: v.tolist() for k, v in p.items()}}


def merge(rs):
    """Pool several run() results (different seeds)."""
    out = {"seeds": [r["seed"] for r in rs], "copies": sum(r["copies"] for r in rs)}
    for k in ("junction_rows", "junction_rows_av", "junction_no_other", "lc_rows", "av_h", "human_h", "crashes", "box_counter"):
        out[k] = sum(r[k] for r in rs)
    out["junction_types"] = np.sum([r["junction_types"] for r in rs], 0).tolist()
    out["lc_pairs"] = np.sum([r["lc_pairs"] for r in rs], 0).tolist()
    return out


def analyse(r):
    hh, ha, aa = r["junction_types"]
    out = {"H1_mixing": mixing_test(hh, ha, aa)}
    lc = np.asarray(r["lc_pairs"])
    out["S1_lc_share_human_changer"] = share_test(int(lc[0, 1]), int(lc[1, 0]))
    k_av, k_h = 2 * aa + ha, 2 * hh + ha  # vehicles involved in junction crashes, by type
    rr, lo, hi, p = poisson_test(int(k_av), r["av_h"], int(k_h), r["human_h"])
    out["S2_junction_involvement_AV_vs_human"] = {"RR": rr, "lo": lo, "hi": hi, "p": p, "k": [int(k_av), int(k_h)]}
    sec = ["S1_lc_share_human_changer", "S2_junction_involvement_AV_vs_human"]
    for k, rej in zip(sec, holm([out[k]["p"] for k in sec])):
        out[k]["holm_reject"] = bool(rej)
    h = out["H1_mixing"]
    out["H1_met"] = bool(h["M"] < 1 and h["p"] < 0.05)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--copies", type=int, default=96)
    ap.add_argument("--seconds", type=float, default=600.0)
    ap.add_argument("--seed", type=int, default=19)
    ap.add_argument("--p_av", type=float, default=0.5)
    ap.add_argument("--out", default=None, help="write this half to results/whojunc/<out>.json")
    ap.add_argument("--merge", nargs="+", default=None, help="pool halves written with --out")
    a = ap.parse_args()
    if a.merge:
        rs = [json.load(open(f"{OUT}/{m}.json")) for m in a.merge]
        r = merge(rs)
        t = analyse(r)
        print(json.dumps(r, indent=1)); print(json.dumps(t, indent=1))
        json.dump({"run": r, "tests": t}, open(f"{OUT}/whojunc.json", "w"), indent=1)
        return
    r = run(copies=8, seconds=300.0, warm_s=60.0, seed=a.seed, p_av=a.p_av, **KNOBS) if a.quick else \
        run(copies=a.copies, seconds=a.seconds, seed=a.seed, p_av=a.p_av, **KNOBS)
    print(json.dumps({k: v for k, v in r.items() if k != "pairs"}, indent=1))
    print(json.dumps(analyse(r), indent=1))
    if a.out and not a.quick:
        os.makedirs(OUT, exist_ok=True)
        json.dump(r, open(f"{OUT}/{a.out}.json", "w"))


if __name__ == "__main__":
    main()
