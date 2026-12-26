"""Pedestrians who cross between the junctions (`Behaviour.mid_rate`, default 0 = nobody): does a 30 km/h limit protect them?

A pedestrian walks from the kerb to the centre line somewhere along a street. They step out only if every car on its way needs longer
than their crossing time plus U(-2, 2) seconds. About half of them therefore count on the driver to brake if a car comes at that gap.
A driver starts to brake one reaction time after the pedestrian is in view: by day at 80 m, at night only within `sight_ped` metres.

Arms, one compiled program, copies split evenly:

    base    by day, posted limits (40 km/h on 606 of Oakland's 622 links)
    limit   by day, 30 km/h everywhere (`Behaviour.vsl` on all links)
    aeb     by day, half the cars and vans brake by themselves for a pedestrian within 40 m
    night   posted limits, drivers see pedestrians within 30 m (descriptive)

    python -m avlab.midblock --quick        # small, prints only
    python -m avlab.midblock                # the registered run -> results/midblock/midblock.json
"""
import argparse
import json
import os

import numpy as np

from avlab.aeb import rate_ratio

SIGHT, RATE, FAST_KMH, LIMIT = 30.0, 300.0, 45.0, 30.0 / 3.6
ARMS = {"base": {}, "limit": dict(vsl=LIMIT), "aeb": dict(p_aeb=0.5, aeb_ped=40.0), "night": dict(sight_ped=SIGHT)}
COLS = ("strikes", "strike_speed", "crossings", "veh_m", "cross_strikes")  # per copy and link class (0 = slow link, 1 = fast link)


def simulate(behs, seed, seconds, warm_s=120.0, area="oakland", n_slots=1024):
    """Run len(behs) copies; returns (counters [E, NM], split [E, 2, len(COLS)]) measured after the warm-up."""
    import jax
    import jax.numpy as jnp
    from av_world import easy
    from xnet import sim as X
    net = easy._build(area)[0]
    J, nh = X.to_jnp(net), jnp.asarray(net["nh"])
    L, E = len(net["link_len"]), len(behs)
    J["link_vsl"] = jnp.ones(L, bool)  # read only by copies with vsl > 0
    fast = J["link_v"] * 3.6 > FAST_KMH
    B = jax.tree.map(lambda *x: jnp.asarray(x, jnp.float32), *behs)
    st = jax.vmap(X.reset, in_axes=(0, None, None))(jax.random.split(jax.random.PRNGKey(seed), E), J, n_slots)

    def one(s, b):
        o, d = X.step(s, J, b, nh, diag=True)
        on = s.trk < 2 * L
        cls = fast[jnp.where(on, s.trk // 2, J["mov_in"][jnp.maximum(s.trk - 2 * L, 0)])].astype(jnp.int32)
        x = jnp.stack([d["mid_hit"], jnp.where(d["mid_hit"], s.v, 0.0), jnp.zeros(n_slots), s.v * X.DT * s.alive,
                       d["ped_hit"] & ~d["mid_hit"]], 1).astype(jnp.float32)
        out = jnp.zeros((2, len(COLS))).at[cls].add(x)
        return o, out.at[fast.astype(jnp.int32), 2].add(d["mid_start"].astype(jnp.float32))

    @jax.jit
    def minute(st):
        st, xs = jax.lax.scan(lambda c, _: jax.vmap(one)(c, B), st, None, length=int(round(60.0 / X.DT)))
        return st, xs.sum(0)

    for _ in range(int(round(warm_s / 60.0))):
        st, _ = minute(st)
    m0, out = np.asarray(st.m), np.zeros((E, 2, len(COLS)))
    for i in range(int(round(seconds / 60.0))):
        st, x = minute(st)
        out += np.asarray(x, float)
        print(f"  {60 * (i + 1)} / {seconds:.0f} s", flush=True)
    return np.asarray(st.m) - m0, out


def run(copies=24, seconds=480.0, seed=61, warm_s=120.0, area="oakland", rate=RATE):
    from examples import _common as C
    from xnet import sim as X
    arm = np.repeat(list(ARMS), copies)
    m, sp = simulate([C.calibrated(mid_rate=rate, **ARMS[a]) for a in arm], seed, seconds, warm_s, area)
    rows = {}
    for a in ARMS:
        s, d = sp[arm == a], dict(zip(X.METRICS, m[arm == a].sum(0).tolist()))
        k = s[:, :, 0].sum(1)
        rows[a] = {"copies": copies, "strikes": int(k.sum()), "crossings": int(s[:, :, 2].sum()), "cross_strikes": int(s[:, :, 4].sum()),
                   "veh_km": d["veh_m"] / 1000, "strike_kmh": 3.6 * s[:, :, 1].sum() / max(k.sum(), 1),
                   "speed_kmh": 3.6 * d["veh_m"] / max(d["veh_s"], 1e-9), "crashes": int(sum(d[c] for c in X.CRASH_NAMES)),
                   "rear": int(d["imp_rear_n"]), "var_over_mean": float(k.var(ddof=1) / max(k.mean(), 1e-9)),
                   "split": {g: dict(zip(COLS, s.sum(0)[i].tolist())) for i, g in enumerate(("slow", "fast"))}}
    return rows


def analyse(rows):
    """Mid-block strikes per crossing. H1: limit / base < 1. S1: aeb / base < 1. Holm is not needed for one secondary test.
    The rest is descriptive."""
    def rr(a, b, k="strikes", per="crossings", g=None):
        x, y = (rows[a], rows[b]) if g is None else (rows[a]["split"][g], rows[b]["split"][g])
        return rate_ratio(round(x[k]), x[per], round(y[k]), y[per])
    out = {"H1_limit_vs_base": rr("limit", "base"), "S1_aeb_vs_base": rr("aeb", "base"), "night_vs_base": rr("night", "base"),
           "night_vs_base_slow": rr("night", "base", g="slow"), "night_vs_base_fast": rr("night", "base", g="fast"),
           "crosswalk_night_vs_base": rr("night", "base", "cross_strikes", "veh_km")}
    out["H1_met"] = bool(out["H1_limit_vs_base"]["RR"] < 1 and out["H1_limit_vs_base"]["p"] < 0.05)
    out["S1_met"] = bool(out["S1_aeb_vs_base"]["RR"] < 1 and out["S1_aeb_vs_base"]["p"] < 0.05)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--seed", type=int, default=61)
    a = ap.parse_args()
    kw = dict(copies=8, seconds=180.0, warm_s=60.0, seed=59) if a.quick else dict(seed=a.seed)
    rows = run(**kw)
    tests = analyse(rows)
    for n, r in (rows | tests).items():
        print(n, json.dumps(r))
    if not a.quick:
        os.makedirs("results/midblock", exist_ok=True)
        json.dump({"rows": rows, "tests": tests, "seed": a.seed, "seconds": 480.0, "warm_s": 120.0, "mid_rate": RATE, "sight_ped": SIGHT,
                   "fast_kmh": FAST_KMH}, open("results/midblock/midblock.json", "w"), indent=1)


if __name__ == "__main__":
    main()
