"""Partial compliance with a fog-triggered speed limit: how much of the limit's benefit survives when some drivers ignore it.

`Behaviour.vsl_comply` (2026-12-14, default 1 = every driver obeys) makes each human driver obey the variable limit of
`Behaviour.vsl` on the links of `J["link_vsl"]` with probability c, drawn once per trip (`xnet.sim.trip_u`, a hash of slot
and trip start). A driver who does not obey keeps the link's normal limit as a desired-speed cap. AVs always obey.

    Ff = links > 45 km/h (16), Fs = 40 km/h links with 11x Ff's length (avlab.fogspeed.masks); fog bank on Ff | Fs, sight 40 m
    J["link_vsl"] = Ff, vsl = 40 km/h
    arms (one program, n copies each): bank (no limit), c100, c75, c50 (vsl with compliance 1, 0.75, 0.5)
    lambda_a(R) = k_a(R) / t_a(R)   crash events per vehicle-hour on region R
    H1 : lambda_c50(Ff) / lambda_c100(Ff) > 1                  exact conditional Poisson test, two-sided p < 0.05
    S1 : lambda_c75(Ff) / lambda_c100(Ff) > 1
    S2 : lambda_c50(Ff) / lambda_bank(Ff) > 0.5   (half the drivers obeying keeps less than half the benefit;
         the same test with exposure t_c50 scaled by 0.5)
    Holm over S1, S2

    python -m avlab.vslcomply --quick     # 4 copies per arm, 300 s
    python -m avlab.vslcomply             # results/vslcomply/vslcomply.json
"""
import argparse
import json
import os
import time

import numpy as np

from avlab.fog import holm, poisson_test
from avlab.vsl import counts

SETUP = dict(copies=48, sight=40.0, vsl_kmh=40.0, seconds=600.0, warm_s=120.0, seed=14, slow_k=11.0, slow_seed=1, cut_kmh=45.0)
ARMS = {"bank": None, "c100": 1.0, "c75": 0.75, "c50": 0.5}
KEYS = ("rr", "lo", "hi", "p")


def ratio(c, num, den, null=1.0):
    """Rate ratio num / den with its exact 95 % interval and the two-sided p of RR = null."""
    (k1, t1), (k2, t2) = c[num], c[den]
    _, lo, hi, p = poisson_test(k1, null * t1, k2, t2)
    rr = (k1 / t1) / (k2 / t2) if k2 > 0 else float("inf")
    return dict(zip(KEYS, (rr, lo * null, hi * null, p)))


def analyse(rc):
    f = rc["fast"]
    h1, s1, s2 = ratio(f, "c50", "c100"), ratio(f, "c75", "c100"), ratio(f, "c50", "bank", null=0.5)
    rej = holm([s1["p"], s2["p"]])
    return {"H1_c50_vs_c100_fast": h1 | {"success": bool(h1["rr"] > 1 and h1["p"] < 0.05)},
            "S1_c75_vs_c100_fast": s1 | {"holm_reject": bool(rej[0] and s1["rr"] > 1)},
            "S2_c50_vs_bank_fast_null_half": s2 | {"holm_reject": bool(rej[1] and s2["rr"] > 0.5)},
            "descriptive": {"c100_vs_bank_fast": ratio(f, "c100", "bank"), "c75_vs_bank_fast": ratio(f, "c75", "bank"),
                            "c50_vs_bank_city": ratio(rc["city"], "c50", "bank"),
                            "c100_vs_bank_city": ratio(rc["city"], "c100", "bank")}}


def run(copies=48, sight=40.0, vsl_kmh=40.0, seconds=600.0, warm_s=120.0, seed=14, slow_k=11.0, slow_seed=1, cut_kmh=45.0):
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
    kw = {a: dict(sight=sight) | ({} if c is None else dict(vsl=vsl_kmh / 3.6, vsl_comply=c)) for a, c in ARMS.items()}
    arms = [a for a in ARMS for _ in range(copies)]
    B = jax.tree.map(lambda *x: jnp.asarray(x, jnp.float32), *[C.calibrated(**kw[a]) for a in arms])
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
    ap.add_argument("--out", default="results/vslcomply/vslcomply.json")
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
