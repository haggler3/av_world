"""People cross where the shops are (`Behaviour.walk_plan` with J["link_walk"], default 0 = the same rate on every metre of street).

Shops and places to eat come from Overture Maps (places theme); a small table for Oakland is in av_world/_data. For link i of length l_i:

    d_i = sum over shops of exp(-distance(shop, link i) / REACH)      shops farther than CUT metres do not count
    w_i = (1 - a) + a d_i / dbar,   dbar = length-weighted mean of d over the links on which people cross
    attempts to cross on link i per hour = mid_rate * l_i * w_i       (sum of l_i w_i = sum of l_i: as many attempts as before)

a (SHOPS) is the share of crossings that follow the shops; the rest is spread evenly.

The question: a city clears parked cars from 20 % of its street length (`avlab.clearkerb`). It can rank streets by traffic q_i, by people w_i, or by
q_i w_i, the number of times a person and a vehicle are at the same place. Which rule leaves the fewest pedestrians struck?

    python -m avlab.walkdemand --quick      # small, prints only
    python -m avlab.walkdemand --fetch      # shops of Oakland from Overture -> av_world/_data/oakland_shops.csv (needs internet)
    python -m avlab.walkdemand --train      # traffic and strikes -> results/walkdemand/train.json
    python -m avlab.walkdemand              # the registered test -> results/walkdemand/walkdemand.json
"""
import argparse
import csv
import json
import os

import numpy as np

from avlab import clearkerb as K
from avlab.aeb import rate_ratio
from avlab.fog import holm
from avlab.midblock import RATE

RELEASE, KINDS = "2026-12-16.0", ("food_and_drink", "shopping")
REACH, CUT, SHOPS = 50.0, 150.0, 0.5
ARMS = {"parked": 4, "random": 8, "flow": 32, "walk": 8, "both": 32}  # copies per batch: most go to the two arms of H1
OUT = "results/walkdemand/"


def fetch(out, bbox, release=RELEASE, min_conf=0.5):
    """Open shops and places to eat inside bbox (west, south, east, north) -> csv of lon, lat, kind, confidence."""
    import pyarrow.compute as pc
    import pyarrow.dataset as ds
    import pyarrow.fs as pafs
    from shapely import wkb
    w, s, e, n = bbox
    d = ds.dataset(f"overturemaps-us-west-2/release/{release}/theme=places/type=place/", format="parquet",
                   filesystem=pafs.S3FileSystem(anonymous=True, region="us-west-2"))
    f = (pc.field("bbox", "xmax") >= w) & (pc.field("bbox", "xmin") <= e) & (pc.field("bbox", "ymax") >= s) & (pc.field("bbox", "ymin") <= n)
    rows = []
    for r in d.to_table(columns=["taxonomy", "confidence", "geometry", "operating_status"], filter=f).to_pylist():
        kind = ((r["taxonomy"] or {}).get("hierarchy") or [None])[0]
        if kind in KINDS and (r["confidence"] or 0) >= min_conf and r["operating_status"] != "permanently_closed":
            p = wkb.loads(r["geometry"])
            rows.append((round(p.x, 6), round(p.y, 6), kind, round(r["confidence"], 2)))
    with open(out, "w", newline="") as fh:
        csv.writer(fh, lineterminator="\n").writerows([("lon", "lat", "kind", "confidence")] + sorted(rows))
    return len(rows)


def load_shops(path=None):
    """Shop positions in the metre grid of the built-in Pittsburgh areas, [n, 2]."""
    from av_world import data_path
    from pgh.mine import to_m
    with open(path or data_path("oakland_shops.csv")) as fh:
        ll = np.array([(float(r["lon"]), float(r["lat"])) for r in csv.DictReader(fh)])
    return np.stack(to_m(ll[:, 0], ll[:, 1]), 1)


def density(lines, xy, reach=REACH, cut=CUT):
    """d_i: shops near each polyline, each counted exp(-distance / reach)."""
    from shapely import distance, linestrings, points
    d = distance(np.array([linestrings(np.asarray(p)[:, :2]) for p in lines])[:, None], points(np.asarray(xy, float))[None])
    return np.where(d <= cut, np.exp(-d / reach), 0.0).sum(1)


def weights(ln, d, ok, share=SHOPS):
    """w_i, with sum(l w) = sum(l) over the links `ok` on which people cross."""
    ln, d = np.asarray(ln, float), np.asarray(d, float)
    return (1 - share) + share * d / ((ln * d)[ok].sum() / ln[ok].sum())


def oakland_weights(share=SHOPS):
    from av_world import easy
    net, geo = easy._build("oakland")[:2]
    return weights(net["link_len"], density(geo.link_pts, load_shops()), K.eligible(net), share)


def make_plans(net, veh_m, w, share=K.SHARE, draws=K.DRAWS, seed=0):
    """{"flow", "walk", "both", "random0", ...: mask}: links from the highest score down, within share x the eligible length."""
    ln, ok = np.asarray(net["link_len"], float), np.nonzero(K.eligible(net))[0]
    budget, q, rng = share * ln[ok].sum(), np.asarray(veh_m, float) / ln, np.random.default_rng(seed)
    out = {n: K.fill(net, ok[np.argsort(-s[ok], kind="stable")], budget) for n, s in (("flow", q), ("walk", w), ("both", q * w))}
    return out | {f"random{i}": K.fill(net, rng.permutation(ok), budget) for i in range(draws)}


def train(copies=16, seconds=480.0, seed=130, warm_s=120.0):
    from av_world import easy
    from examples import _common as C
    net, w = easy._build("oakland")[0], oakland_weights()
    x = K.simulate([C.calibrated(mid_rate=RATE, mid_hide=K.SIGHT, walk_plan=1.0)] * copies, seed, seconds, warm_s, None, walk=w[None])
    link = {c: x[:, :, i].sum(0).tolist() for i, c in enumerate(K.COLS)}
    plans = {n: np.nonzero(m)[0].tolist() for n, m in make_plans(net, link["veh_m"], w).items()}
    return {"seed": seed, "copies": copies, "seconds": seconds, "budget": K.SHARE, "mid_hide": K.SIGHT, "mid_rate": RATE, "shops_share": SHOPS,
            "reach_m": REACH, "link_len": np.asarray(net["link_len"], float).tolist(), "eligible": K.eligible(net).tolist(), "walk": w.tolist(),
            "link": link, "plans": plans}


def run(tr, copies=ARMS, seconds=480.0, seed=131, warm_s=120.0):
    """One batch of fresh copies: {arm: per-copy, per-link sums}. copies: {arm: number}. The random arm spreads its copies over the draws."""
    from examples import _common as C
    names = list(tr["plans"])
    clear = np.zeros((len(names), len(tr["link_len"])), bool)
    for i, n in enumerate(names):
        clear[i, tr["plans"][n]] = True
    arm, behs = np.repeat(list(copies), list(copies.values())), []
    for i, a in enumerate(arm):
        plan = 0 if a == "parked" else 1 + names.index(f"random{i % K.DRAWS}" if a == "random" else str(a))
        behs.append(C.calibrated(mid_rate=RATE, mid_hide=K.SIGHT, clear_plan=float(plan), walk_plan=1.0))
    x = K.simulate(behs, seed, seconds, warm_s, clear, walk=np.asarray(tr["walk"])[None])
    return {a: x[arm == a] for a in ARMS}


def run_seeds(tr, seeds, **kw):
    """One process per seed (2 at a time on 4 cores), then the copies of all seeds together."""
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    if len(seeds) == 1:
        return summary([run(tr, seed=seeds[0], **kw)])
    with ProcessPoolExecutor(2, mp_context=get_context("spawn")) as ex:
        return summary([f.result() for f in [ex.submit(run, tr, seed=s, **kw) for s in seeds]])


def summary(parts):
    rows = {}
    for a in ARMS:
        x = np.concatenate([p[a] for p in parts])
        k, t = x[:, :, 0].sum(1), x.sum((0, 1))
        rows[a] = {"copies": len(x), "strikes": int(t[0]), "crossings": int(t[1]), "veh_km": float(t[2] / 1000),
                   "strike_kmh": float(3.6 * t[4] / max(t[0], 1)), "var_over_mean": float(k.var(ddof=1) / max(k.mean(), 1e-9)),
                   "strikes_by_batch": [int(p[a][:, :, 0].sum()) for p in parts], "strikes_per_link": x[:, :, 0].sum(0).astype(int).tolist()}
    return rows


def analyse(rows, tr):
    """Strikes per crossing. H1: both / flow < 1. Secondary (Holm, two-sided): S1 flow / random, S2 walk / random. The rest is descriptive.
    held: share of strikes on each plan's links, in training and in the fresh parked copies."""
    def rr(a, b):
        return rate_ratio(rows[a]["strikes"], rows[a]["crossings"], rows[b]["strikes"], rows[b]["crossings"])
    out = {"H1_both_vs_flow": rr("both", "flow"), "S1_flow_vs_random": rr("flow", "random"), "S2_walk_vs_random": rr("walk", "random")}
    sec = ("S1_flow_vs_random", "S2_walk_vs_random")
    for n, r in zip(sec, holm([out[n]["p"] for n in sec])):
        out[n]["holm_reject"] = bool(r)
    for a in list(ARMS)[1:]:
        out[f"{a}_vs_parked"] = rr(a, "parked")
    out["walk_vs_flow"], out["both_vs_walk"] = rr("walk", "flow"), rr("both", "walk")
    old, new = np.asarray(tr["link"]["strikes"], float), np.asarray(rows["parked"]["strikes_per_link"], float)
    out["held"] = {n: {"train": float(old[ix].sum() / max(old.sum(), 1)), "fresh": float(new[ix].sum() / max(new.sum(), 1))} for n, ix in tr["plans"].items()}
    out["H1_met"] = bool(out["H1_both_vs_flow"]["RR"] < 1 and out["H1_both_vs_flow"]["p"] < 0.05)
    return out


def main():
    ap = argparse.ArgumentParser()
    for f in ("quick", "fetch", "train"):
        ap.add_argument(f"--{f}", action="store_true")
    ap.add_argument("--seeds", type=int, nargs="+", default=[131, 132, 133, 134, 135, 136])
    a = ap.parse_args()
    if a.fetch:
        from xnet.network import AREAS
        m = 0.002  # about 200 m: a shop just outside the box still draws people to the streets at its edge
        w, s, e, n = AREAS["oakland"]
        return print(fetch("av_world/_data/oakland_shops.csv", (w - m, s - m, e + m, n + m)), "shops")
    if a.quick:
        tr = train(copies=4, seconds=120.0, seed=128, warm_s=60.0)
        rows = run_seeds(tr, [129], copies=dict.fromkeys(ARMS, 3), seconds=120.0, warm_s=60.0)
    elif a.train:
        os.makedirs(OUT, exist_ok=True)
        tr = train()
        json.dump(tr, open(OUT + "train.json", "w"))
        ln, k = np.asarray(tr["link_len"]), np.asarray(tr["link"]["strikes"])
        for n, ix in tr["plans"].items():
            print(n, len(ix), "links", round(ln[ix].sum()), "m; share of training strikes", round(k[ix].sum() / k.sum(), 3))
        return print("strikes", k.sum(), "crossings", sum(tr["link"]["crossings"]))
    else:
        tr = json.load(open(OUT + "train.json"))
        rows = run_seeds(tr, a.seeds)
    tests = analyse(rows, tr)
    for n, r in rows.items():
        print(n, json.dumps({k: v for k, v in r.items() if k != "strikes_per_link"}))
    for n, r in tests.items():
        print(n, json.dumps(r))
    if not a.quick:
        json.dump({"rows": rows, "tests": tests, "seeds": a.seeds, "train_seed": tr["seed"], "seconds": 480.0, "warm_s": 120.0, "mid_rate": RATE,
                   "mid_hide": K.SIGHT, "budget": K.SHARE, "shops_share": SHOPS}, open(OUT + "walkdemand.json", "w"), indent=1)


if __name__ == "__main__":
    main()
