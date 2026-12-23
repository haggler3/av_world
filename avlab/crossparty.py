"""Who crashes into whom at junctions: the other party of junction and lane-change crashes (2026-12-20).

`xnet.sim.step(diag=True)` now returns `in_other`, a car on the other side of the junction conflict point that was hit,
and `ss_other`, the car a lane changer cut into (the plain step is unchanged). `avlab.crashlog` stores them in the
`other*` columns of junction (role 2) and lane-change (role 3) rows. Both parties of these crashes are wrecks, so each
crash has two rows that point at each other; pairs are deduplicated by keeping the row with the lower slot.

    pairs   n[a, b]  junction pairs by type, a, b in {human, AV}, symmetric: n_HA = mixed pairs
    H1      RR = (n_HA / x_A) / (2 n_HH / x_H) < 1          (humans' partners: AV per AV-hour vs human per human-hour)
            exact conditional Poisson test; copy-level bootstrap interval as a check (rows of a human pair are dependent)
    S1      involvement per vehicle-hour, AV / human        S2  n_AA ~ Binomial(m, a^2), a = AV share of involvements
            Holm over S1, S2.

    python -m avlab.crossparty --quick     # 8 copies, 300 s
    python -m avlab.crossparty             # the 2026-12-20 run -> results/crossparty/crossparty.json
"""
import argparse
import json
import os

import numpy as np
from scipy import stats

from avlab.fog import holm, poisson_test


def pairs(rows, role=2):
    """Deduplicated pairs of `role` rows: arrays (copy, step, slot_a, slot_b, av_a, av_b) with slot_a < slot_b."""
    k = (rows["role"] == role) & (rows["other"] >= 0)
    keep = k & (rows["slot"] < rows["other"])
    step = np.round(rows["t"] * 10).astype(int)
    return {"copy": rows["copy"][keep], "step": step[keep], "a": rows["slot"][keep], "b": rows["other"][keep],
            "av_a": rows["av"][keep].astype(int), "av_b": rows["other_av"][keep].astype(int)}


def type_counts(p):
    """[n_HH, n_HA, n_AA] from deduplicated pairs."""
    s = p["av_a"] + p["av_b"]
    return np.bincount(s, minlength=3)[:3]


def h1(n, x_a, x_h):
    """H1 rate ratio from type counts n = [n_HH, n_HA, n_AA] and exposures. Returns RR, lo, hi, p."""
    return poisson_test(int(n[1]), x_a, int(2 * n[0]), x_h)


def s2_test(n):
    """AV-AV pairs vs random pairing of the involvements: returns expected, observed, two-sided p."""
    m = int(n.sum())
    if m == 0:
        return {"expected": 0.0, "observed": 0, "p": 1.0, "a": float("nan")}
    a = (n[1] + 2 * n[2]) / (2 * m)
    return {"expected": float(m * a * a), "observed": int(n[2]), "p": float(stats.binomtest(int(n[2]), m, a * a).pvalue), "a": float(a)}


def bootstrap(per_copy, xa, xh, reps=2000, seed=0):
    """Copy-level bootstrap 95 % interval of log RR (H1). per_copy: [E, 3] type counts; xa, xh: [E] exposures."""
    rng = np.random.default_rng(seed)
    E = len(xa)
    out = []
    for _ in range(reps):
        i = rng.integers(0, E, E)
        n = per_copy[i].sum(0)
        if n[1] > 0 and n[0] > 0:
            out.append(np.log((n[1] / xa[i].sum()) / (2 * n[0] / xh[i].sum())))
    lo, hi = np.percentile(out, [2.5, 97.5])
    return float(np.exp(lo)), float(np.exp(hi))


def run(copies=96, seconds=600.0, warm_s=120.0, seed=20, p_av=0.5, sight=20.0, cap=512):
    import jax
    import jax.numpy as jnp

    from avlab import crashlog as CL
    from examples import _common as C
    from xnet import network as NW
    from xnet import sim as X
    net, geo, _ = NW.build("oakland")
    J, nh = X.to_jnp(net), jnp.asarray(net["nh"])
    B = jax.tree.map(lambda *x: jnp.asarray(x, jnp.float32), *[C.calibrated(p_av=float(p_av), sight=sight, sight_gap=1.0)] * copies)
    st = jax.vmap(X.reset, in_axes=(0, None, None))(jax.random.split(jax.random.PRNGKey(seed), copies), J, 1024)
    lg = CL.Logger(J, nh, B, cap=cap, chunk_s=60.0)
    st, _ = lg.run(st, warm_s)
    m0 = np.asarray(st.m)
    st, buf = lg.run(st, seconds)
    m = np.asarray(st.m) - m0
    iv, ia = X.METRICS.index("veh_s"), X.METRICS.index("av_veh_s")
    xa, xh = m[:, ia] / 3600, (m[:, iv] - m[:, ia]) / 3600
    rows = CL.table(buf)
    pj, pl = pairs(rows, 2), pairs(rows, 3)
    per_copy = np.zeros((copies, 3), int)
    np.add.at(per_copy, (pj["copy"], pj["av_a"] + pj["av_b"]), 1)
    jn = rows["role"] == 2
    d = dict(zip(X.METRICS, m.sum(0).tolist()))
    return {"junction_pairs": type_counts(pj).tolist(), "lane_change_pairs": type_counts(pl).tolist(),
            "junction_rows": int(jn.sum()), "junction_rows_no_party": int((jn & (rows["other"] < 0)).sum()),
            "junction_rows_not_reciprocal": int(jn.sum() - 2 * len(pj["a"])) if jn.sum() else 0,
            "lane_change_rows": int((rows["role"] == 3).sum()),
            "involve": [int((jn & (rows["av"] == 0)).sum()), int((jn & (rows["av"] == 1)).sum())],
            "per_copy": per_copy.tolist(), "xa": xa.tolist(), "xh": xh.tolist(), "av_h": float(xa.sum()), "human_h": float(xh.sum()),
            "junction_counter": int(d["angle"] + d["left-turn"]), "crashes": {c: int(d[c]) for c in X.CRASH_NAMES},
            "copies": copies, "seconds": seconds, "warm_s": warm_s, "seed": seed, "p_av": p_av, "sight": sight}


def analyse(r):
    n = np.asarray(r["junction_pairs"])
    rr, lo, hi, p = h1(n, r["av_h"], r["human_h"])
    blo, bhi = bootstrap(np.asarray(r["per_copy"]), np.asarray(r["xa"]), np.asarray(r["xh"]))
    out = {"H1_partner_rate_AV_vs_human": {"RR": rr, "lo": lo, "hi": hi, "p": p, "k": [int(n[1]), int(2 * n[0])],
                                            "boot_lo": blo, "boot_hi": bhi}}
    rr1, lo1, hi1, p1 = poisson_test(r["involve"][1], r["av_h"], r["involve"][0], r["human_h"])
    out["S1_involvement_AV_vs_human"] = {"RR": rr1, "lo": lo1, "hi": hi1, "p": p1, "k": r["involve"][::-1]}
    out["S2_AV_AV_pairs_vs_random"] = s2_test(n)
    for k, rej in zip(["S1_involvement_AV_vs_human", "S2_AV_AV_pairs_vs_random"],
                      holm([out["S1_involvement_AV_vs_human"]["p"], out["S2_AV_AV_pairs_vs_random"]["p"]])):
        out[k]["holm_reject"] = bool(rej)
    h = out["H1_partner_rate_AV_vs_human"]
    out["H1_met"] = bool(h["RR"] < 1 and h["p"] < 0.05 and h["boot_hi"] < 1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--copies", type=int, default=96)
    a = ap.parse_args()
    r = run(copies=8, seconds=300.0, warm_s=60.0) if a.quick else run(copies=a.copies)
    t = analyse(r)
    print(json.dumps({k: v for k, v in r.items() if k not in ("per_copy", "xa", "xh")}, indent=1))
    print(json.dumps(t, indent=1))
    if not a.quick:
        os.makedirs("results/crossparty", exist_ok=True)
        json.dump({"run": r, "tests": t}, open("results/crossparty/crossparty.json", "w"), indent=1)


if __name__ == "__main__":
    main()
