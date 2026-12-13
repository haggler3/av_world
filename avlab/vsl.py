"""A fog-triggered variable speed limit: copies with and without a limit in one compiled program.

`Behaviour.vsl` (2026-12-13, default 0 = off) caps the limit on the links of the mask `J["link_vsl"]` at vsl m/s in that
copy only, for every driver (AVs too), as a desired-speed cap and as the entry speed of new arrivals. Without the key the
simulator is unchanged. On 2026-12-12 a lower limit could only be set for every copy (avlab.linkmask.set_limit), so the
clear arm had it too. Here the clear arm keeps the normal limit and only the fogged copies get the lower one.

    Ff = links > 45 km/h (16), Fs = 40 km/h links with 11x Ff's length (avlab.fogspeed.masks); fog bank on Ff | Fs, sight 40 m
    J["link_vsl"] = Ff
    arms (one program, n copies each): clear (sight 0), bank (sight 40 m), vsl (sight 40 m, vsl = 40 km/h)
    lambda_a(R) = k_a(R) / t_a(R)   crash events per vehicle-hour on region R
    H1 : lambda_vsl(Ff) / lambda_bank(Ff) < 1           exact conditional Poisson test, two-sided p < 0.05
    S1 : lambda_vsl(Ff) / lambda_clear(Ff) < 1          (the limit removes more than the fog excess)
    S2 : lambda_vsl(city) / lambda_bank(city) < 1
    Holm over S1, S2

    python -m avlab.vsl --quick     # 4 copies per arm, 300 s
    python -m avlab.vsl             # results/vsl/vsl.json
"""
import argparse
import json
import os
import time

import numpy as np

from avlab.fog import holm, poisson_test

SETUP = dict(copies=64, sight=40.0, vsl_kmh=40.0, seconds=600.0, warm_s=120.0, seed=12, slow_k=11.0, slow_seed=1, cut_kmh=45.0)
ARMS = ("clear", "bank", "vsl")
KEYS = ("rr", "lo", "hi", "p")


def counts(ev_link, ev_copy, expo, regions, arm_of_copy):
    """{region: {arm: (k, veh_h)}}. ev_link, ev_copy per event; expo [E, L] vehicle-seconds; regions {name: [L] bool}."""
    ev_link, ev_copy = np.asarray(ev_link, int), np.asarray(ev_copy, int)
    expo, arm_of_copy = np.asarray(expo, float), np.asarray(arm_of_copy)
    out = {}
    for name, m in regions.items():
        m = np.asarray(m, bool)
        out[name] = {}
        for a in dict.fromkeys(arm_of_copy.tolist()):
            cs = arm_of_copy == a
            k = int((cs[ev_copy] & m[ev_link]).sum()) if len(ev_link) else 0
            out[name][a] = (k, float(expo[cs][:, m].sum() / 3600.0))
    return out


def ratio(c, num, den):
    return dict(zip(KEYS, poisson_test(c[num][0], c[num][1], c[den][0], c[den][1])))


def analyse(rc):
    h1 = ratio(rc["fast"], "vsl", "bank")
    s1 = ratio(rc["fast"], "vsl", "clear")
    s2 = ratio(rc["city"], "vsl", "bank")
    rej = holm([s1["p"], s2["p"]])
    return {"H1_vsl_vs_bank_fast": h1 | {"success": bool(h1["rr"] < 1 and h1["p"] < 0.05)},
            "S1_vsl_vs_clear_fast": s1 | {"holm_reject": bool(rej[0] and s1["rr"] < 1)},
            "S2_vsl_vs_bank_city": s2 | {"holm_reject": bool(rej[1] and s2["rr"] < 1)},
            "descriptive": {"fog_fast": ratio(rc["fast"], "bank", "clear"), "fog_slow": ratio(rc["slow"], "bank", "clear"),
                            "vsl_slow": ratio(rc["slow"], "vsl", "bank"), "vsl_rest": ratio(rc["rest"], "vsl", "bank")}}


def run(copies=96, sight=40.0, vsl_kmh=40.0, seconds=600.0, warm_s=120.0, seed=12, slow_k=11.0, slow_seed=1, cut_kmh=45.0):
    import jax
    import jax.numpy as jnp
    from avlab import crashlog as CL
    from avlab import fogspeed as FS
    from examples import _common as C
    from xnet import network as NW
    from xnet import sim as X
    net, geo, _ = NW.build("oakland")
    fast, slow = FS.masks(net, slow_k, slow_seed, cut_kmh)
    J, nh = X.to_jnp(net), jnp.asarray(net["nh"])
    J["link_fog"], J["link_vsl"] = jnp.asarray(fast | slow), jnp.asarray(fast)
    kw = {"clear": {}, "bank": dict(sight=sight), "vsl": dict(sight=sight, vsl=vsl_kmh / 3.6)}
    arms = [a for a in ARMS for _ in range(copies)]
    B = jax.tree.map(lambda *x: jnp.asarray(x, jnp.float32), *[C.calibrated(**kw[a]) for a in arms])
    st = jax.vmap(X.reset, in_axes=(0, None, None))(jax.random.split(jax.random.PRNGKey(seed), len(arms)), J, 1024)
    lg = CL.Logger(J, nh, B, cap=512, chunk_s=60.0)
    st, _ = lg.run(st, warm_s)
    st, buf = lg.run(st, seconds)
    rows = CL.table(buf)
    ev = CL.events(rows, CL.positions(net, geo, rows))
    regions = {"fast": fast, "slow": slow, "rest": ~(fast | slow), "city": np.ones_like(fast)}
    rc = counts(ev["link"], ev["copy"], np.asarray(buf.expo), regions, np.array(arms))
    m, A = np.asarray(st.m), np.array(arms)
    iv_s, iv_m = X.METRICS.index("veh_s"), X.METRICS.index("veh_m")
    speed = {a: float(3.6 * m[A == a].sum(0)[iv_m] / m[A == a].sum(0)[iv_s]) for a in ARMS}
    return {"region_counts": rc, "speed_kmh": speed,
            "events": {"copy": ev["copy"].astype(int).tolist(), "link": ev["link"].astype(int).tolist(),
                       "t": np.asarray(ev["t"], float).round(1).tolist(), "role": ev["role"].astype(int).tolist()}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default="results/vsl/vsl.json")
    a = ap.parse_args()
    kw = dict(SETUP) | (dict(copies=4, seconds=300.0, seed=5) if a.quick else {})
    t0 = time.time()
    res = run(**kw)
    an = analyse(res["region_counts"])
    print(json.dumps({"counts": res["region_counts"], "speed_kmh": res["speed_kmh"], "analysis": an}, indent=1))
    print(f"wall {time.time() - t0:.0f} s")
    if not a.quick:
        os.makedirs(os.path.dirname(a.out), exist_ok=True)
        json.dump(res | {"setup": kw, "analysis": an, "wall_s": time.time() - t0}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
