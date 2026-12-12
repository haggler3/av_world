"""Fog banks: fog on some streets only, with crashes and exposure counted inside and outside the bank.

`Behaviour.sight` limits what human drivers see (2026-12-08). With a link mask `J["link_fog"]` (from `xnet.sim.patch_links`)
the limit applies only to drivers on the masked links; a car in a junction box reads its approach link. Without the key
nothing changes. This module runs a clear arm and a fog-bank arm in one compiled program over the same network and mask,
logs every crash with `avlab.crashlog`, and splits crashes and vehicle-hours by whether the link lies in the bank.

    F = fogged links, C = the other links; a = arm (clear or bank)
    lambda_a(F) = k_a(F) / t_a(F)          crashes per vehicle-hour on fogged links
    RR(F) = lambda_bank(F) / lambda_clear(F)          (H1: > 1)
    RR(C) = lambda_bank(C) / lambda_clear(C)          (spill-over onto clear streets)
    test : k_bank ~ Binomial(k_bank + k_clear, t_bank / (t_bank + t_clear)) under RR = 1   (exact conditional Poisson)

    python -m avlab.fogbank --quick     # 4 copies per arm, 300 s
    python -m avlab.fogbank             # the 2026-12-10 run -> results/fogbank/fogbank.json
"""
import argparse
import json
import os

import numpy as np

from avlab.crashlog import ROLES
from avlab.fog import holm, poisson_test

SETUP = dict(copies=96, share=0.5, sight=40.0, seconds=600.0, warm_s=120.0, seed=10, mask_seed=0)


def split_counts(ev_link, ev_copy, expo, mask, arm_of_copy):
    """Crash events and vehicle-hours per arm and region. ev_link, ev_copy: per event; expo: [E, L] vehicle-seconds;
    mask: [L] bool (fogged links); arm_of_copy: [E] arm label. Returns {arm: {"F": (k, veh_h), "C": (k, veh_h)}}."""
    ev_link, ev_copy = np.asarray(ev_link, int), np.asarray(ev_copy, int)
    expo, mask, arm_of_copy = np.asarray(expo, float), np.asarray(mask, bool), np.asarray(arm_of_copy)
    out = {}
    for a in dict.fromkeys(arm_of_copy.tolist()):
        cs = arm_of_copy == a
        in_arm = cs[ev_copy] if len(ev_copy) else np.zeros(0, bool)
        fog_ev = mask[ev_link] if len(ev_link) else np.zeros(0, bool)
        e = expo[cs].sum(0) / 3600.0
        out[a] = {"F": (int((in_arm & fog_ev).sum()), float(e[mask].sum())),
                  "C": (int((in_arm & ~fog_ev).sum()), float(e[~mask].sum()))}
    return out


def run(copies=96, share=0.5, sight=40.0, seconds=600.0, warm_s=120.0, seed=10, mask_seed=0, mask=None, limits=()):
    """Clear arm and bank arm. mask: optional [L] bool fog mask (e.g. from avlab.linkmask); default patch_links(share, mask_seed).
    limits: ((mask, kmh), ...) speed limit changes applied to both arms with avlab.linkmask.set_limit (default none)."""
    import jax
    import jax.numpy as jnp
    from avlab import crashlog as CL
    from examples import _common as C
    from xnet import network as NW
    from xnet import sim as X
    net, geo, _ = NW.build("oakland")
    mask = X.patch_links(net, share, seed=mask_seed) if mask is None else np.asarray(mask, bool)
    J, nh = X.to_jnp(net), jnp.asarray(net["nh"])
    J["link_fog"] = jnp.asarray(mask)
    if limits:
        from avlab import linkmask as LM
        for lm, kmh in limits:
            J = LM.set_limit(J, lm, kmh)
    arms = ["clear"] * copies + ["bank"] * copies
    behs = [C.calibrated() for _ in range(copies)] + [C.calibrated(sight=sight) for _ in range(copies)]
    B = jax.tree.map(lambda *x: jnp.asarray(x, jnp.float32), *behs)
    E = len(behs)
    st = jax.vmap(X.reset, in_axes=(0, None, None))(jax.random.split(jax.random.PRNGKey(seed), E), J, 1024)
    lg = CL.Logger(J, nh, B, cap=512, chunk_s=60.0)
    st, _ = lg.run(st, warm_s)
    st, buf = lg.run(st, seconds)
    rows = CL.table(buf)
    ev = CL.events(rows, CL.positions(net, geo, rows))
    counts = split_counts(ev["link"], ev["copy"], np.asarray(buf.expo), mask, np.array(arms))
    roles = {}
    for a in ("clear", "bank"):
        sel = np.array([arms[c] == a for c in ev["copy"].astype(int)], bool) if len(ev["copy"]) else np.zeros(0, bool)
        fog_ev = mask[ev["link"].astype(int)] if len(ev["link"]) else np.zeros(0, bool)
        roles[a] = {reg: {ROLES[r]: int(((ev["role"] == r) & sel & (fog_ev if reg == "F" else ~fog_ev)).sum()) for r in range(len(ROLES))}
                    for reg in ("F", "C")}
    m = np.asarray(st.m)
    iv_s, iv_m = X.METRICS.index("veh_s"), X.METRICS.index("veh_m")
    km = {a: float(m[np.array(arms) == a].sum(0)[iv_m] / 1000) for a in ("clear", "bank")}
    speed = {a: float(3.6 * m[np.array(arms) == a].sum(0)[iv_m] / m[np.array(arms) == a].sum(0)[iv_s]) for a in ("clear", "bank")}
    return {"counts": counts, "roles": roles, "mask_len_share": float(np.asarray(net["link_len"])[mask].sum() / np.sum(net["link_len"])),
            "mask_links": int(mask.sum()), "links": int(len(mask)), "km": km, "speed_kmh": speed,
            "expo_link_h": {a: (np.asarray(buf.expo)[np.array(arms) == a].sum(0) / 3600).round(3).tolist() for a in ("clear", "bank")},
            "events": {"copy": ev["copy"].astype(int).tolist(), "link": ev["link"].astype(int).tolist(),
                       "t": np.asarray(ev["t"], float).round(1).tolist(), "role": ev["role"].astype(int).tolist()}}


def analyse(counts):
    """H1: RR on fogged links; secondary (Holm over 2): RR on clear links (spill-over), RR for the whole city."""
    cF, bF = counts["clear"]["F"], counts["bank"]["F"]
    cC, bC = counts["clear"]["C"], counts["bank"]["C"]
    h1 = poisson_test(bF[0], bF[1], cF[0], cF[1])
    spill = poisson_test(bC[0], bC[1], cC[0], cC[1])
    city = poisson_test(bF[0] + bC[0], bF[1] + bC[1], cF[0] + cC[0], cF[1] + cC[1])
    rej = holm([spill[3], city[3]])
    keys = ("rr", "lo", "hi", "p")
    return {"H1_fogged_links": dict(zip(keys, h1)) | {"success": bool(h1[0] > 1 and h1[3] < 0.05)},
            "S1_spill_clear_links": dict(zip(keys, spill)) | {"holm_reject": rej[0]},
            "S2_whole_city": dict(zip(keys, city)) | {"holm_reject": rej[1]}}


def by_speed(res, link_v, mask, cut_kmh=45.0):
    """Exploratory (not pre-registered on 2026-12-10): RR on fogged links split by speed limit (fast: limit > cut_kmh).
    At 40 m sight the sight-stopping speed v_sd = b (sqrt(1 + 2 s / b) - 1) is 34 to 43 km/h for b = 1.5 to 2.5 m/s^2,
    so drivers on faster links cannot stop for what they first see."""
    fast = np.asarray(link_v) * 3.6 > cut_kmh
    ev, n_c = res["events"], len(res["expo_link_h"]["clear"])
    link, copy = np.asarray(ev["link"], int), np.asarray(ev["copy"], int)
    E = max(copy.max() + 1, 2) if len(copy) else 2
    half = res.get("setup", {}).get("copies", E // 2)
    out = {}
    for name, sel in (("fast", mask & fast), ("slow", mask & ~fast)):
        k = {a: int((np.isin(link, np.nonzero(sel)[0]) & ((copy >= half) == (a == "bank"))).sum()) for a in ("clear", "bank")}
        t = {a: float(np.asarray(res["expo_link_h"][a])[sel].sum()) for a in ("clear", "bank")}
        rr = poisson_test(k["bank"], t["bank"], k["clear"], t["clear"])
        out[name] = {"links": int(sel.sum()), "k": k, "veh_h": t, "rr": rr[0], "lo": rr[1], "hi": rr[2], "p": rr[3]}
    assert n_c == len(mask)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default="results/fogbank/fogbank.json")
    a = ap.parse_args()
    kw = dict(SETUP) | (dict(copies=4, seconds=300.0, seed=5) if a.quick else {})
    res = run(**kw)
    an = analyse(res["counts"])
    print(json.dumps({"counts": res["counts"], "analysis": an}, indent=1))
    if not a.quick:
        os.makedirs(os.path.dirname(a.out), exist_ok=True)
        from xnet import network as NW
        from xnet import sim as X
        net, _, _ = NW.build("oakland")
        res = res | {"setup": kw}
        res["exploratory_by_speed"] = by_speed(res, net["link_v"], X.patch_links(net, kw["share"], seed=kw["mask_seed"]))
        print(json.dumps(res["exploratory_by_speed"], indent=1))
        json.dump(res | {"analysis": an}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
