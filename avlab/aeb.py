"""Automatic emergency braking (AEB) in human-driven cars: does a pedestrian system have to work in the dark?
(`Behaviour.p_aeb`, default 0 = none.)

An equipped car brakes as hard as the road allows once avoiding contact needs more than 5 m/s^2 (`xnet.sim.AEB`). It always sees
vehicles. It sees a pedestrian on a crosswalk only within `Behaviour.aeb_ped` metres; 0 is a system that is blind to pedestrians.

Three cities at night (drivers see pedestrians within 30 m), one compiled program, copies split evenly over the arms:

    none    no car has AEB
    blind   a share p of cars and vans has AEB that sees vehicles only
    seeing  the same share, and it sees pedestrians up to 40 m

`simulate` also splits every count by whether the vehicle carries AEB. The hash that decides this does not look at the driver,
so inside one arm equipped and unequipped cars are a randomised comparison on the same streets.

    python -m avlab.aeb --quick        # small, prints only
    python -m avlab.aeb                # the registered run -> results/aeb/aeb.json
"""
import argparse
import json
import os

import numpy as np

from avlab.fog import holm, poisson_test

SIGHT, SHARE, RANGE = 30.0, 0.5, 40.0
ARMS = {"none": (0.0, 0.0), "blind": (SHARE, 0.0), "seeing": (SHARE, RANGE)}
# per-copy counters by group: 0 = without AEB, 1 = with AEB, 2 = other vehicles (buses, bicycles)
COLS = ("veh_m", "strikes", "strike_speed", "rear_striker", "rear_struck", "activations", "alarms")  # alarms: false ones (Behaviour.aeb_false)


def simulate(behs, seed, seconds, warm_s=120.0, area="oakland", n_slots=1024, share=SHARE):
    """Run len(behs) copies; returns (counters [E, NM], split [E, 3, len(COLS)]) measured after the warm-up. Groups use `share`
    in every arm, so in a city without AEB group 1 is the cars that would have had it."""
    import jax
    import jax.numpy as jnp
    from av_world import easy
    from xnet import sim as X
    net = easy._build(area)[0]
    J, nh = X.to_jnp(net), jnp.asarray(net["nh"])
    E = len(behs)
    B = jax.tree.map(lambda *x: jnp.asarray(x, jnp.float32), *behs)
    st = jax.vmap(X.reset, in_axes=(0, None, None))(jax.random.split(jax.random.PRNGKey(seed), E), J, n_slots)

    def one(s, b, was):
        o, d = X.step(s, J, b, nh, diag=True)
        car = ~s.av & ((s.kind == X.CAR) | (s.kind == X.VAN))
        g = jnp.where(car, X.aeb_equipped(s.uid, s.kind, s.av, share).astype(jnp.int32), 2)
        rear = d["rear"] & (d["lead"] >= 0)
        struck = jnp.zeros(n_slots, bool).at[jnp.where(rear, d["lead"], n_slots)].set(True, mode="drop")
        alarm = X.aeb_equipped(s.uid, s.kind, s.av, b.p_aeb) & s.alive & (s.v > 0.5) & X.aeb_false_alarm(s.uid, s.t, b.aeb_false)
        x = jnp.stack([s.v * X.DT * s.alive, d["ped_hit"], jnp.where(d["ped_hit"], s.v, 0.0), rear, struck, d["aeb"] & ~was, alarm], 1)
        return o, d["aeb"], jnp.zeros((3, len(COLS))).at[g].add(x.astype(jnp.float32))

    @jax.jit
    def minute(st, was):
        def body(c, _):
            o, was, x = jax.vmap(one)(c[0], B, c[1])
            return (o, was), x
        (st, was), xs = jax.lax.scan(body, (st, was), None, length=int(round(60.0 / X.DT)))
        return st, was, xs.sum(0)

    was = jnp.zeros((E, n_slots), bool)
    for _ in range(int(round(warm_s / 60.0))):
        st, was, _ = minute(st, was)
    m0, out = np.asarray(st.m), np.zeros((E, 3, len(COLS)))
    for i in range(int(round(seconds / 60.0))):
        st, was, x = minute(st, was)
        out += np.asarray(x, float)
        print(f"  {60 * (i + 1)} / {seconds:.0f} s", flush=True)
    return np.asarray(st.m) - m0, out


def run(copies=48, seconds=600.0, seed=51, warm_s=120.0, area="oakland"):
    from examples import _common as C
    from xnet import sim as X
    arm = np.repeat(list(ARMS), copies)
    m, sp = simulate([C.calibrated(sight_ped=SIGHT, p_aeb=ARMS[a][0], aeb_ped=ARMS[a][1]) for a in arm], seed, seconds, warm_s, area)
    out = {}
    for a in ARMS:
        d = dict(zip(X.METRICS, m[arm == a].sum(0).tolist()))
        k = m[arm == a][:, X.METRICS.index("pedestrian")]
        out[a] = {"copies": copies, "strikes": int(d["pedestrian"]), "veh_km": d["veh_m"] / 1000, "rear": int(d["imp_rear_n"]),
                  "crashes": int(sum(d[c] for c in X.CRASH_NAMES)), "by_type": {c: int(d[c]) for c in X.CRASH_NAMES},
                  "strike_kmh": 3.6 * d["imp_ped_speed"] / max(d["imp_ped_n"], 1), "speed_kmh": 3.6 * d["veh_m"] / max(d["veh_s"], 1e-9),
                  "peds": int(d["peds"]), "strikes_var_over_mean": float(k.var(ddof=1) / max(k.mean(), 1e-9)),
                  "split": {g: dict(zip(COLS, sp[arm == a].sum(0)[i].tolist())) for i, g in enumerate(("without", "with", "other"))}}
    return out


def rate_ratio(k1, t1, k2, t2):
    rr, lo, hi, p = poisson_test(k1, t1, k2, t2)
    return {"RR": rr, "lo": lo, "hi": hi, "p": p, "k": [int(k1), int(k2)]}


def analyse(rows):
    """H1: strikes per km, seeing / blind < 1. S1: strikes, blind / none. S2: inside the seeing arm,
    strikes per km of cars with AEB / cars without. Holm over S1 and S2. The rest is descriptive."""
    def arms(a, b, key):
        return rate_ratio(rows[a][key], rows[a]["veh_km"], rows[b][key], rows[b]["veh_km"])

    def inside(a, key):
        w, o = rows[a]["split"]["with"], rows[a]["split"]["without"]
        return rate_ratio(round(w[key]), w["veh_m"] / 1000, round(o[key]), o["veh_m"] / 1000)
    out = {"H1_seeing_vs_blind": arms("seeing", "blind", "strikes"), "S1_blind_vs_none": arms("blind", "none", "strikes"),
           "S2_with_vs_without_in_seeing": inside("seeing", "strikes"),
           "seeing_vs_none": arms("seeing", "none", "strikes"), "crashes_seeing_vs_none": arms("seeing", "none", "crashes"),
           "rear_seeing_vs_none": arms("seeing", "none", "rear"), "rear_blind_vs_none": arms("blind", "none", "rear"),
           "placebo_with_vs_without_in_none": inside("none", "strikes"), "struck_with_vs_without_in_seeing": inside("seeing", "rear_struck"),
           "unequipped_seeing_vs_none": rate_ratio(*[f(rows[a]["split"]["without"]) for a in ("seeing", "none")
                                                     for f in (lambda s: round(s["strikes"]), lambda s: s["veh_m"] / 1000)])}
    sec = ["S1_blind_vs_none", "S2_with_vs_without_in_seeing"]
    for n, r in zip(sec, holm([out[n]["p"] for n in sec])):
        out[n]["holm_reject"] = bool(r)
    out["H1_met"] = bool(out["H1_seeing_vs_blind"]["RR"] < 1 and out["H1_seeing_vs_blind"]["p"] < 0.05)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--seed", type=int, default=51)
    a = ap.parse_args()
    kw = dict(copies=8, seconds=120.0, warm_s=60.0, seed=50) if a.quick else dict(seed=a.seed)
    rows = run(**kw)
    tests = analyse(rows)
    for n, r in rows.items():
        print(n, json.dumps(r))
    for n, t in tests.items():
        print(n, t)
    if not a.quick:
        os.makedirs("results/aeb", exist_ok=True)
        json.dump({"rows": rows, "tests": tests, "seed": a.seed, "seconds": 600.0, "share": SHARE, "aeb_ped": RANGE, "sight_ped": SIGHT},
                  open("results/aeb/aeb.json", "w"), indent=1)


if __name__ == "__main__":
    main()
