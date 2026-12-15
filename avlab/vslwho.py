"""Who ignores a fog speed limit: the fastest drivers against a random share of the same size.

`Behaviour.vsl_comply_fast` (2026-12-15, default 0 = random share) decides which human drivers ignore the variable limit of
`Behaviour.vsl` on the links of `J["link_vsl"]`. With it on, a driver ignores the limit when the quantile of its desired-speed
factor, u = (v0f - 0.9) / 0.3 (v0f ~ Uniform(0.9, 1.2)), is at least the compliance c. The share who ignores stays 1 - c;
only who they are changes. Non-compliers keep the link's normal limit, so their desired speed is v0f x link limit.

    Ff = links > 45 km/h (16), Fs = 40 km/h links with 11x Ff's length (avlab.fogspeed.masks); fog bank on Ff | Fs, sight 40 m
    J["link_vsl"] = Ff, vsl = 40 km/h, compliance c = 0.75
    arms (one program, n copies each): rand (a random 25 % ignores), fast (the fastest 25 % ignores)
    lambda_a(R) = k_a(R) / t_a(R)   crash events per vehicle-hour on region R
    H1 : lambda_fast(Ff) / lambda_rand(Ff) > 1        exact conditional Poisson test, two-sided p < 0.05
    S1 : the same on the city, S2 : the same on Fs;   Holm over S1, S2

    python -m avlab.vslwho --quick     # 4 copies per arm, 300 s
    python -m avlab.vslwho             # results/vslwho/vslwho.json
"""
import argparse
import json
import os
import time

import numpy as np

from avlab.fog import holm
from avlab.vsl import counts
from avlab.vslcomply import ratio

SETUP = dict(copies=112, comply=0.75, sight=40.0, vsl_kmh=40.0, seconds=600.0, warm_s=120.0, seed=15, slow_k=11.0,
             slow_seed=1, cut_kmh=45.0)
ARMS = {"rand": 0.0, "fast": 1.0}


def expected_rr(c, b, n=200001):
    """Paper model: if a driver's fog crash rate scales as v0f^b, the rate ratio of 'fastest 1 - c ignore' to 'random 1 - c
    ignore' among non-compliers is E[v^b | v in top 1 - c] / E[v^b], v ~ Uniform(0.9, 1.2)."""
    v = np.linspace(0.9, 1.2, n)
    w = v ** b
    return float(w[v >= 0.9 + 0.3 * c].mean() / w.mean())


def analyse(rc):
    h1, s1, s2 = (ratio(rc[r], "fast", "rand") for r in ("fast", "city", "slow"))
    rej = holm([s1["p"], s2["p"]])
    return {"H1_fast_vs_rand_Ff": h1 | {"success": bool(h1["rr"] > 1 and h1["p"] < 0.05)},
            "S1_fast_vs_rand_city": s1 | {"holm_reject": bool(rej[0])},
            "S2_fast_vs_rand_Fs": s2 | {"holm_reject": bool(rej[1])}}


def run(copies=112, comply=0.75, sight=40.0, vsl_kmh=40.0, seconds=600.0, warm_s=120.0, seed=15, slow_k=11.0, slow_seed=1,
        cut_kmh=45.0):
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
    arms = [a for a in ARMS for _ in range(copies)]
    B = jax.tree.map(lambda *x: jnp.asarray(x, jnp.float32), *[
        C.calibrated(sight=sight, vsl=vsl_kmh / 3.6, vsl_comply=comply, vsl_comply_fast=ARMS[a]) for a in arms])
    st = jax.vmap(X.reset, in_axes=(0, None, None))(jax.random.split(jax.random.PRNGKey(seed), len(arms)), J, 1024)
    lg = CL.Logger(J, nh, B, cap=512, chunk_s=60.0)
    st, _ = lg.run(st, warm_s)
    st, buf = lg.run(st, seconds)
    rows = CL.table(buf)
    ev = CL.events(rows, CL.positions(net, geo, rows))
    regions = {"fast": fast, "slow": slow, "city": np.ones_like(fast)}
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
    ap.add_argument("--out", default="results/vslwho/vslwho.json")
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
