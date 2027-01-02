"""Which streets should be cleared of parked cars first? (`Behaviour.clear_plan` with J["link_clear"], default 0 = none.)

Parked cars hide approaching traffic from a pedestrian who crosses between the junctions (`Behaviour.mid_hide`, 15 m here). On a cleared
street nothing is hidden. The budget is a share of the street length on which people cross (links of at least MID["min_len"] metres).

    1. train: simulate the city with parked cars everywhere (seed A). Per link of length l: strikes k, vehicle-metres, and the time
       integral of v^3 over all vehicles on it
    2. score per metre of kerb:
         flow    vehicles that pass                 q = vehicle-metres / l
         record  strikes in all training copies     k / l   (ties: larger q)
         short   strikes in one training copy, a short crash record   k_1 / l   (ties in random order, so it ends as a random plan)
         energy  passing vehicles times speed squared, integral v^3 dt / l   (a plan in train.json, not an arm: it held no more strikes)
       a plan adds links from the highest score down, and skips a link that would break the budget; random = links in random order
    3. test on fresh copies (seeds B): strikes per crossing under each plan

    python -m avlab.clearkerb --quick      # small, prints only
    python -m avlab.clearkerb --train      # -> results/clearkerb/train.json (traffic, strikes and plans)
    python -m avlab.clearkerb              # the registered test, reads train.json -> results/clearkerb/clearkerb.json
"""
import argparse
import json
import os

import numpy as np

from avlab.aeb import rate_ratio
from avlab.fog import holm
from avlab.midblock import RATE

SIGHT, SHARE, DRAWS = 15.0, 0.20, 4
ARMS = ("parked", "random", "short", "flow", "record", "open")
COLS = ("strikes", "crossings", "veh_m", "v3", "strike_speed")  # per link


def eligible(net):
    from xnet import sim as X
    return np.asarray(net["link_len"], float) >= X.MID["min_len"]


def fill(net, order, budget_m):
    """Mask of the links taken in `order` while the total length stays within budget_m (a link that does not fit is skipped)."""
    ln, left = np.asarray(net["link_len"], float), float(budget_m)
    mask = np.zeros(len(ln), bool)
    for i in order:
        if ln[i] <= left:
            mask[i], left = True, left - ln[i]
    return mask


def scores(net, link):
    """link: dict of per-link sums from training (COLS, and "strikes_1": those of the first copy) -> score per metre of kerb."""
    ln = np.asarray(net["link_len"], float)
    return {"flow": np.asarray(link["veh_m"]) / ln, "energy": np.asarray(link["v3"]) / ln, "record": np.asarray(link["strikes"]) / ln,
            "short": np.asarray(link["strikes_1"]) / ln}


def make_plans(net, link, share=SHARE, draws=DRAWS, seed=0):
    """{"flow", "energy", "record", "short", "random0", ...: mask}, all within share x the eligible length."""
    ok = np.nonzero(eligible(net))[0]
    budget, sc = share * np.asarray(net["link_len"], float)[ok].sum(), scores(net, link)
    out = {n: fill(net, ok[np.lexsort((-sc["flow"][ok], -sc[n][ok]))], budget) for n in ("flow", "energy", "record")}
    rng = np.random.default_rng(seed)
    out["short"] = fill(net, ok[np.lexsort((rng.random(len(ok)), -sc["short"][ok]))], budget)
    return out | {f"random{i}": fill(net, rng.permutation(ok), budget) for i in range(draws)}


def simulate(behs, seed, seconds, warm_s=120.0, clear=None, area="oakland", n_slots=1024, chunk_s=60.0, series=False, walk=None):
    """Run len(behs) copies; returns per-link sums [E, L, len(COLS)] after the warm-up. clear: bool [plans, L] or None.
    walk: crossing weights, float [plans, L] or None (`Behaviour.walk_plan`).
    series: one such array per chunk_s seconds, [chunks, E, L, len(COLS)]."""
    import jax
    import jax.numpy as jnp
    from av_world import easy
    from xnet import sim as X
    net = easy._build(area)[0]
    J, nh = X.to_jnp(net), jnp.asarray(net["nh"])
    L, E = len(net["link_len"]), len(behs)
    if clear is not None:
        J["link_clear"] = jnp.asarray(clear, bool)
    if walk is not None:
        J["link_walk"] = jnp.asarray(walk, jnp.float32)
    B = jax.tree.map(lambda *x: jnp.asarray(x, jnp.float32), *behs)
    st = jax.vmap(X.reset, in_axes=(0, None, None))(jax.random.split(jax.random.PRNGKey(seed), E), J, n_slots)

    def one(c, b):
        s, acc = c
        o, d = X.step(s, J, b, nh, diag=True)
        on = s.alive & (s.trk < 2 * L)
        x = jnp.stack([d["mid_hit"], jnp.zeros(n_slots), s.v * X.DT, s.v ** 3 * X.DT, jnp.where(d["mid_hit"], s.v, 0.0)], 1).astype(jnp.float32)
        acc = acc.at[jnp.where(on, s.trk // 2, L)].add(x, mode="drop")
        return o, acc.at[:, 1].add(d["mid_start"].astype(jnp.float32))

    @jax.jit
    def chunk(st):
        c0 = (st, jnp.zeros((E, L, len(COLS)), jnp.float32))
        return jax.lax.scan(lambda c, _: (jax.vmap(one)(c, B), None), c0, None, length=int(round(chunk_s / X.DT)))[0]

    for _ in range(int(round(warm_s / chunk_s))):
        st, _ = chunk(st)
    out = []
    for i in range(int(round(seconds / chunk_s))):
        st, x = chunk(st)
        out.append(np.asarray(x, float))
        if not series:
            print(f"  seed {seed}: {chunk_s * (i + 1):.0f} / {seconds:.0f} s", flush=True)
    return np.stack(out) if series else sum(out)


def train(copies=16, seconds=480.0, seed=120, warm_s=120.0, area="oakland"):
    from av_world import easy
    from examples import _common as C
    net = easy._build(area)[0]
    x = simulate([C.calibrated(mid_rate=RATE, mid_hide=SIGHT)] * copies, seed, seconds, warm_s, None, area)
    link = {c: x[:, :, i].sum(0).tolist() for i, c in enumerate(COLS)} | {"strikes_1": x[0, :, 0].tolist()}
    plans = {n: np.nonzero(m)[0].tolist() for n, m in make_plans(net, link).items()}
    return {"area": area, "seed": seed, "copies": copies, "seconds": seconds, "share": SHARE, "mid_hide": SIGHT, "mid_rate": RATE,
            "link_len": np.asarray(net["link_len"], float).tolist(), "eligible": eligible(net).tolist(), "link": link, "plans": plans}


def run(tr, copies=12, seconds=480.0, seed=121, warm_s=120.0):
    """One batch of fresh copies: {arm: per-copy, per-link sums}. The random arm spreads its copies over the draws."""
    from examples import _common as C
    names = list(tr["plans"])
    clear = np.zeros((len(names), len(tr["link_len"])), bool)
    for i, n in enumerate(names):
        clear[i, tr["plans"][n]] = True
    arm, behs = np.repeat(ARMS, copies), []
    for i, a in enumerate(arm):
        plan = 0 if a in ("parked", "open") else 1 + names.index(f"random{i % copies % DRAWS}" if a == "random" else str(a))
        behs.append(C.calibrated(mid_rate=RATE, mid_hide=0.0 if a == "open" else SIGHT, clear_plan=float(plan)))
    x = simulate(behs, seed, seconds, warm_s, clear, tr["area"])
    return {a: x[arm == a] for a in ARMS}


def run_seeds(tr, seeds, **kw):
    """One process per seed (2 at a time on 4 cores), then the copies of all seeds together."""
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    if len(seeds) == 1:
        return summary(tr, [run(tr, seed=seeds[0], **kw)])
    with ProcessPoolExecutor(2, mp_context=get_context("spawn")) as ex:
        return summary(tr, [f.result() for f in [ex.submit(run, tr, seed=s, **kw) for s in seeds]])


def summary(tr, parts):
    rows = {}
    for a in ARMS:
        x = np.concatenate([p[a] for p in parts])
        k, t = x[:, :, 0].sum(1), x.sum((0, 1))
        rows[a] = {"copies": len(x), "strikes": int(t[0]), "crossings": int(t[1]), "veh_km": float(t[2] / 1000),
                   "strike_kmh": float(3.6 * t[4] / max(t[0], 1)), "var_over_mean": float(k.var(ddof=1) / max(k.mean(), 1e-9)),
                   "strikes_by_batch": [int(p[a][:, :, 0].sum()) for p in parts], "strikes_per_link": x[:, :, 0].sum(0).astype(int).tolist()}
    return rows


def analyse(rows, tr):
    """Strikes per crossing. H1: flow / random < 1. Secondary (Holm): S1 flow / parked, S2 flow / short, both two-sided.
    `held`: the share of strikes on each plan's links in training and in the fresh parked copies. The rest is descriptive."""
    def rr(a, b):
        return rate_ratio(rows[a]["strikes"], rows[a]["crossings"], rows[b]["strikes"], rows[b]["crossings"])
    out = {"H1_flow_vs_random": rr("flow", "random"), "S1_flow_vs_parked": rr("flow", "parked"), "S2_flow_vs_short": rr("flow", "short")}
    sec = ("S1_flow_vs_parked", "S2_flow_vs_short")
    for n, r in zip(sec, holm([out[n]["p"] for n in sec])):
        out[n]["holm_reject"] = bool(r)
    for a in ("random", "short", "record", "open"):
        out[f"{a}_vs_parked"] = rr(a, "parked")
    out["flow_vs_record"] = rr("flow", "record")
    old, new = np.asarray(tr["link"]["strikes"], float), np.asarray(rows["parked"]["strikes_per_link"], float)
    out["held"] = {n: {"train": float(old[ix].sum() / max(old.sum(), 1)), "fresh": float(new[ix].sum() / max(new.sum(), 1))} for n, ix in tr["plans"].items()}
    out["H1_met"] = bool(out["H1_flow_vs_random"]["RR"] < 1 and out["H1_flow_vs_random"]["p"] < 0.05)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--seeds", type=int, nargs="+", default=[121, 122])
    a = ap.parse_args()
    path = "results/clearkerb/"
    if a.quick:
        tr = train(copies=6, seconds=180.0, seed=118, warm_s=60.0)
        rows = run_seeds(tr, [119], copies=4, seconds=180.0, warm_s=60.0)
    elif a.train:
        os.makedirs(path, exist_ok=True)
        tr = train()
        json.dump(tr, open(path + "train.json", "w"))
        ln = np.asarray(tr["link_len"])
        for n, ix in tr["plans"].items():
            print(n, len(ix), "links", round(ln[ix].sum()), "m; share of training strikes", round(sum(tr["link"]["strikes"][i] for i in ix) / sum(tr["link"]["strikes"]), 3))
        return
    else:
        tr = json.load(open(path + "train.json"))
        rows = run_seeds(tr, a.seeds)
    tests = analyse(rows, tr)
    for n, r in rows.items():
        print(n, json.dumps({k: v for k, v in r.items() if k != "strikes_per_link"}))
    for n, r in tests.items():
        print(n, json.dumps(r))
    if not a.quick:
        json.dump({"rows": rows, "tests": tests, "seeds": a.seeds, "train_seed": tr["seed"], "seconds": 480.0, "warm_s": 120.0, "mid_rate": RATE,
                   "mid_hide": SIGHT, "share": SHARE}, open(path + "clearkerb.json", "w"), indent=1)


if __name__ == "__main__":
    main()
