"""Street lights on a budget: which K crosswalks should a dark city light? (`Behaviour.lit_plan`, default 0 = none.)

At night (`Behaviour.sight_ped`) a human driver sees a pedestrian only within sight_ped metres. A lit crosswalk is seen as
by day. J["leg_lit"] is a bool array [plans, crosswalks]; copy e uses row lit_plan - 1. The planner:

    1. train: simulate the dark city (seed A); count strikes k_i per crosswalk and vehicles n_i that cross it
    2. plans of K crosswalks:  crash = top K by k_i (ties: larger e_i),  traffic = top K by e_i = n_i x pedestrian rate_i,
       random = K drawn uniformly (several draws)
    3. test on fresh copies (seed B): strikes per vehicle-km under each plan
    H1: RR = rate(crash plan) / rate(random plan) < 1, exact conditional Poisson test

Ranking by past crashes overstates the gain (regression to the mean, Hauer 1997): sites are picked partly because they were
unlucky. `shrinkage` compares the share of strikes the plan's sites had in training with their share in the dark test copies.

    python -m avlab.lights --quick                 # small, prints only
    python -m avlab.lights --train                 # -> results/lights/train.json (strikes, traffic and plans)
    python -m avlab.lights                         # the test, reads train.json -> results/lights/lights.json
    python -m avlab.lights --transfer              # a rule without crash data in Squirrel Hill -> results/lights/transfer.json

The rule (`rule_score`) lights crosswalks that traffic reaches with no signal or stop sign, busiest and fastest first.
"""
import argparse
import json
import os

import numpy as np

from avlab.fog import holm, poisson_test

SIGHT = 30.0
PLANS = ("crash", "traffic", "random")


def leg_of_track(net, trk):
    """The crosswalk a vehicle reaches at the end of track trk: the approach crosswalk of a link, the exit crosswalk of a
    junction path (-1: none)."""
    trk = np.asarray(trk, int)
    L = len(net["link_len"])
    on = trk < 2 * L
    m = np.where(on, 0, trk - 2 * L)
    return np.where(on, np.asarray(net["link_leg_in"])[np.where(on, trk // 2, 0)],
                    np.asarray(net["link_leg_out"])[np.asarray(net["mov_out"])[m]])


def strikes_per_leg(net, rows, keep=None):
    """Pedestrian strikes per crosswalk from a crash-log table (avlab.crashlog.table)."""
    ok = rows["role"] == 4
    if keep is not None:
        ok = ok & keep
    leg = leg_of_track(net, rows["trk"][ok])
    return np.bincount(leg[leg >= 0], minlength=len(net["leg_node"]))


def traffic_per_leg(net, link_vs):
    """Vehicle-seconds per link -> a traffic proxy per crosswalk: vehicle passages, estimated as vehicle-seconds x limit /
    length, summed over the links that end or start at the crosswalk."""
    q = np.asarray(link_vs, float) * np.asarray(net["link_v"], float) / np.asarray(net["link_len"], float)
    out = np.zeros(len(net["leg_node"]))
    for key in ("link_leg_in", "link_leg_out"):
        leg = np.asarray(net[key])
        np.add.at(out, leg[leg >= 0], q[leg >= 0])
    return out


def free_speed(net):
    """Per crosswalk: the highest limit [m/s] at which traffic reaches it with no signal or stop sign of its own to slow it
    (0: none). Counts links that end at the crosswalk, and links that start at it when a straight move from such an
    uncontrolled link feeds them. Read from the map alone."""
    n = {k: np.asarray(net[k]) for k in ("link_leg_in", "link_leg_out", "link_axis", "link_stop", "link_v", "mov_in", "mov_out", "mov_turn")}
    free = (n["link_axis"] < 0) & ~n["link_stop"].astype(bool)
    out = np.zeros(len(net["leg_node"]))
    ok = free & (n["link_leg_in"] >= 0)
    np.maximum.at(out, n["link_leg_in"][ok], n["link_v"][ok])
    fed = free[n["mov_in"]] & (n["mov_turn"] == 1)
    leg = n["link_leg_out"][n["mov_out"]]
    ok = fed & (leg >= 0)
    np.maximum.at(out, leg[ok], n["link_v"][n["mov_in"]][ok])
    return out


def rule_score(net, passages):
    """The no-crash-data rule: vehicle passages x (uncontrolled speed)^2 x pedestrian rate."""
    return np.asarray(passages, float) * free_speed(net) ** 2 * np.asarray(net["leg_rate"], float)


def top(score, tie, k):
    """Boolean mask of the k largest scores; ties go to the larger `tie`."""
    order = np.lexsort((-np.asarray(tie, float), -np.asarray(score, float)))
    mask = np.zeros(len(order), bool)
    mask[order[:k]] = True
    return mask


def make_plans(strikes, expo, k, draws=4, seed=0):
    """Masks [2 + draws, legs]: crash, traffic, random x draws."""
    rng = np.random.default_rng(seed)
    rnd = []
    for _ in range(draws):
        m = np.zeros(len(expo), bool)
        m[rng.choice(len(expo), k, replace=False)] = True
        rnd.append(m)
    return np.stack([top(strikes, expo, k), top(expo, strikes, k)] + rnd)


def simulate(plan_of_copy, seed, seconds, warm_s=120.0, leg_lit=None, area="oakland", sight=SIGHT, vsl=None):
    """Night copies without AVs, copy e under lighting plan plan_of_copy[e] (0 = dark). area: any city easy.simulate knows.
    vsl: optional city-wide speed limit [m/s] per copy (0 = the posted limits). Returns (net, crash table,
    vehicle-seconds per link [E, L], counters [E, NM]) measured after the warm-up."""
    import jax
    import jax.numpy as jnp
    from avlab import crashlog as CL
    from av_world import easy
    from examples import _common as C
    from xnet import sim as X
    net = easy._build(area)[0]
    J, nh = X.to_jnp(net), jnp.asarray(net["nh"])
    if leg_lit is not None:
        J["leg_lit"] = jnp.asarray(leg_lit, bool)
    E = len(plan_of_copy)
    if vsl is not None:
        J["link_vsl"] = jnp.ones(len(net["link_len"]), bool)
    vs = [0.0] * E if vsl is None else vsl
    B = jax.tree.map(lambda *x: jnp.asarray(x, jnp.float32), *[C.calibrated(sight_ped=sight, lit_plan=float(p), vsl=float(v)) for p, v in zip(plan_of_copy, vs)])
    st = jax.vmap(X.reset, in_axes=(0, None, None))(jax.random.split(jax.random.PRNGKey(seed), E), J, 1024)
    lg = CL.Logger(J, nh, B, cap=256, chunk_s=60.0)
    st, _ = lg.run(st, warm_s)
    m0 = np.asarray(st.m)
    buf = None
    for i in range(int(round(seconds / 60.0))):
        st, buf = lg.run(st, 60.0, buf)
        print(f"  {60 * (i + 1)} / {seconds:.0f} s", flush=True)
    return net, CL.table(buf), np.asarray(buf.expo), np.asarray(st.m) - m0


def train(copies=48, seconds=600.0, seed=22, k=60, draws=4, warm_s=120.0):
    net, rows, expo, m = simulate([0] * copies, seed, seconds, warm_s)
    s = strikes_per_leg(net, rows)
    e = traffic_per_leg(net, expo.sum(0)) * np.asarray(net["leg_rate"], float)
    P = make_plans(s, e, k, draws)
    return {"seed": seed, "copies": copies, "seconds": seconds, "k": k, "legs": len(s), "strikes": s.tolist(), "expo": e.tolist(),
            "plans": {n: np.nonzero(p)[0].tolist() for n, p in zip(["crash", "traffic"] + [f"random{i}" for i in range(draws)], P)}}


def test(tr, copies=48, seconds=600.0, seed=23, warm_s=120.0):
    """One compiled program: dark, crash, traffic and random (copies split evenly over the draws)."""
    from xnet import sim as X
    names = list(tr["plans"])
    lit = np.zeros((len(names), tr["legs"]), bool)
    for i, n in enumerate(names):
        lit[i, tr["plans"][n]] = True
    draws = len(names) - 2
    arm = ["dark"] * copies + ["crash"] * copies + ["traffic"] * copies + ["random"] * copies
    plan = [0] * copies + [1] * copies + [2] * copies + [3 + i % draws for i in range(copies)]
    net, rows, _, m = simulate(plan, seed, seconds, warm_s, lit)
    arm, plan = np.asarray(arm), np.asarray(plan)
    out = {}
    for a in ("dark",) + PLANS:
        d = dict(zip(X.METRICS, m[arm == a].sum(0).tolist()))
        row_arm = arm[rows["copy"]] == a
        s = strikes_per_leg(net, rows, row_arm)
        lit_strikes = 0
        for p in sorted(set(plan[arm == a]) - {0}):
            lit_strikes += int(strikes_per_leg(net, rows, plan[rows["copy"]] == p)[lit[p - 1]].sum())
        out[a] = {"copies": int((arm == a).sum()), "strikes": int(d["pedestrian"]), "strikes_at_lit": lit_strikes,
                  "veh_km": d["veh_m"] / 1000, "crashes": int(sum(d[c] for c in X.CRASH_NAMES)),
                  "speed_kmh": 3.6 * d["veh_m"] / max(d["veh_s"], 1e-9), "strikes_per_leg": s.tolist()}
    return out


def analyse(rows, tr=None):
    """H1 crash vs random plan; S1 crash vs traffic plan; S2 random plan vs dark (Holm over S1, S2). With the training
    record: the share of strikes at each plan's sites in training and in the dark test copies."""
    def t(a, b):
        rr, lo, hi, p = poisson_test(rows[a]["strikes"], rows[a]["veh_km"], rows[b]["strikes"], rows[b]["veh_km"])
        return {"RR": rr, "lo": lo, "hi": hi, "p": p, "k": [rows[a]["strikes"], rows[b]["strikes"]]}
    out = {"H1_crash_vs_random": t("crash", "random"), "S1_crash_vs_traffic": t("crash", "traffic"), "S2_random_vs_dark": t("random", "dark"),
           "crash_vs_dark": t("crash", "dark"), "traffic_vs_dark": t("traffic", "dark")}
    sec = ["S1_crash_vs_traffic", "S2_random_vs_dark"]
    for n, r in zip(sec, holm([out[n]["p"] for n in sec])):
        out[n]["holm_reject"] = bool(r)
    out["H1_met"] = bool(out["H1_crash_vs_random"]["RR"] < 1 and out["H1_crash_vs_random"]["p"] < 0.05)
    if tr is not None:
        a, b = np.asarray(tr["strikes"], float), np.asarray(rows["dark"]["strikes_per_leg"], float)
        out["shrinkage"] = {n: {"train_share": float(a[ix].sum() / a.sum()), "test_share": float(b[ix].sum() / b.sum())}
                            for n, ix in tr["plans"].items()}
    return out


def pilot(area="squirrel_hill", copies=8, seconds=300.0, seed=25):
    """A short dark run of another city: vehicle passages per crosswalk (traffic counts), and total strikes for sizing."""
    net, rows, expo, m = simulate([0] * copies, seed, seconds, 60.0, area=area)
    return net, traffic_per_leg(net, expo.sum(0)), int(strikes_per_leg(net, rows).sum()), float(expo.sum() / 3600)


def transfer(area="squirrel_hill", copies=72, seconds=600.0, seed=26, share=0.1, draws=6, warm_s=120.0):
    """The rule in a city it was not derived from: random plans against the rule plan (top share of crosswalks by
    rule_score, traffic from `pilot`). H2: strikes per vehicle-km, rule / random < 1."""
    from xnet import sim as X
    net, passages, pilot_strikes, _ = pilot(area)
    k = int(round(share * len(passages)))
    rule = top(rule_score(net, passages), passages, k)
    lit = np.concatenate([rule[None], make_plans(np.zeros(len(passages)), passages, k, draws, seed=1)[2:]])
    arm = np.asarray(["rule"] * copies + ["random"] * copies)
    plan = [1] * copies + [2 + i % draws for i in range(copies)]
    net, rows, _, m = simulate(plan, seed, seconds, warm_s, lit, area=area)
    out = {}
    for a in ("random", "rule"):
        d = dict(zip(X.METRICS, m[arm == a].sum(0).tolist()))
        out[a] = {"copies": copies, "strikes": int(d["pedestrian"]), "veh_km": d["veh_m"] / 1000,
                  "strikes_per_leg": strikes_per_leg(net, rows, arm[rows["copy"]] == a).tolist()}

    def t(a, b):
        rr, lo, hi, p = poisson_test(out[a]["strikes"], out[a]["veh_km"], out[b]["strikes"], out[b]["veh_km"])
        return {"RR": rr, "lo": lo, "hi": hi, "p": p, "k": [out[a]["strikes"], out[b]["strikes"]]}
    tests = {"H2_rule_vs_random": t("rule", "random")}
    tests["H2_met"] = bool(tests["H2_rule_vs_random"]["RR"] < 1 and tests["H2_rule_vs_random"]["p"] < 0.05)
    return {"area": area, "k": k, "legs": len(passages), "seed": seed, "seconds": seconds, "pilot_strikes": pilot_strikes,
            "rule_legs": np.nonzero(rule)[0].tolist(), "rows": out, "tests": tests}


def sites(net, strikes, plan_legs):
    """Crosswalks and strikes by how traffic reaches them: free (no signal or stop sign) and fast (over 45 km/h), free and
    slower, signal, other; and inside / outside a plan among the free, slower ones."""
    s, f = np.asarray(strikes), free_speed(net) * 3.6
    sig, inside = np.asarray(net["leg_axis"]) >= 0, np.isin(np.arange(len(s)), plan_legs)
    slow = (f > 0) & (f <= 45)
    groups = {"free_fast": f > 45, "free_slower": slow, "signal": sig & (f == 0), "other": ~sig & (f == 0),
              "free_slower_in_rule": slow & inside, "free_slower_not_in_rule": slow & ~inside}
    return {k: {"crosswalks": int(g.sum()), "strikes": int(s[g].sum())} for k, g in groups.items()}


def diagnose():
    """Why the rule did or did not carry over (post hoc, no simulation) -> results/lights/sites.json."""
    from xnet import network as NW
    tr, d = json.load(open("results/lights/train.json")), json.load(open("results/lights/transfer.json"))
    oak, sq = NW.build("oakland")[0], NW.build(d["area"])[0]
    passages = np.asarray(tr["expo"]) / np.asarray(oak["leg_rate"])
    rule = np.nonzero(top(rule_score(oak, passages), passages, tr["k"]))[0]
    s = np.asarray(tr["strikes"])
    out = {"oakland_train": sites(oak, s, rule), "oakland_rule_share": float(s[rule].sum() / s.sum()),
           "squirrel_hill_random_arm": sites(sq, d["rows"]["random"]["strikes_per_leg"], d["rule_legs"]),
           "squirrel_hill_rule_arm": sites(sq, d["rows"]["rule"]["strikes_per_leg"], d["rule_legs"])}
    json.dump(out, open("results/lights/sites.json", "w"), indent=1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--transfer", action="store_true")
    ap.add_argument("--k", type=int, default=60)
    a = ap.parse_args()
    os.makedirs("results/lights", exist_ok=True)
    if a.quick:
        tr = train(copies=8, seconds=180.0, warm_s=60.0, k=a.k)
        rows = test(tr, copies=4, seconds=120.0, warm_s=60.0)
        for n, r in rows.items():
            print(n, {x: v for x, v in r.items() if x != "strikes_per_leg"})
        return
    if a.train:
        tr = train(k=a.k)
        json.dump(tr, open("results/lights/train.json", "w"))
        s = np.asarray(tr["strikes"])
        print("strikes", s.sum(), "at", (s > 0).sum(), "crosswalks; top K share", s[tr["plans"]["crash"]].sum() / s.sum(),
              "traffic plan share", s[tr["plans"]["traffic"]].sum() / s.sum())
        return
    if a.transfer:
        d = transfer()
        json.dump(d, open("results/lights/transfer.json", "w"), indent=1)
        for n, r in d["rows"].items():
            print(n, {x: v for x, v in r.items() if x != "strikes_per_leg"})
        print(d["tests"])
        print(diagnose())
        return
    tr = json.load(open("results/lights/train.json"))
    rows = test(tr)
    tests = analyse(rows, tr)
    json.dump({"rows": rows, "tests": tests, "seconds": 600.0, "seed": 23, "k": tr["k"], "legs": tr["legs"]},
              open("results/lights/lights.json", "w"), indent=1)
    for n, r in rows.items():
        print(n, {x: v for x, v in r.items() if x != "strikes_per_leg"})
    for n, v in tests.items():
        print(n, v)


if __name__ == "__main__":
    main()
