"""Street lights from a realistic record: a few past strikes in the whole city, not 237. (Builds on `avlab.lights`.)

`avlab.lights` chose crosswalks from 48 simulated copies of the same city. A real city has one record with a handful of night
strikes, so most of its budget of K lights goes to crosswalks with no strike at all. Empirical Bayes (Hauer 1997) fills them in:

    g_i  = crosswalk class: 0 controlled (signal or stop sign on every way in), 1 free, 2 free and faster than 45 km/h
    SPF  : mu_i = exp(c_city + a[g_i]) x_i^b         x_i = vehicle passages x pedestrian rate (mean 1 in each city)
           strikes y_i ~ negative binomial, variance mu_i + alpha mu_i^2
           fitted on other cities (Oakland, Squirrel Hill), saved in results/lights/spf.json
    new city: m_i = mu_i scaled so that sum m_i = sum y_i;  w_i = 1 / (1 + alpha m_i);  EB_i = w_i m_i + (1 - w_i) y_i
    plans : raw = top K by y_i (ties: larger x_i);   SPF = top K by mu_i (no strikes used);   EB = top K by EB_i

Test in Boston, which no rule has seen. Each of the N dark copies is one independent record and gets its own raw and EB plan;
each plan then runs in one fresh copy. H1: strikes per vehicle-km, EB / raw < 1, exact conditional Poisson test.

    python -m avlab.lightseb --fit        # the SPF, no simulation
    python -m avlab.lightseb --quick      # small, prints only
    python -m avlab.lightseb              # history + test -> results/lights/eb.json
    python -m avlab.lightseb --curve      # share of later strikes covered by record length, no simulation -> eb.json
    python -m avlab.lightseb --replicate  # EB against SPF on a fresh seed -> eb.json
"""
import argparse
import json

import numpy as np

from avlab import lights as LT
from avlab.fog import holm, poisson_test

SPF, OUT = "results/lights/spf.json", "results/lights/eb.json"


def classes(net):
    f = LT.free_speed(net) * 3.6
    return np.where(f > 45, 2, np.where(f > 0, 1, 0))


def scaled(x):
    x = np.asarray(x, float)
    return np.maximum(x / x.mean(), 0.01)  # a crosswalk with no recorded traffic keeps a small exposure


def fit_spf(cities):
    """Negative-binomial fit. cities: list of (strikes, class, scaled exposure). Free parameters: one intercept per city,
    a[1], a[2] (a[0] = 0), b, log alpha."""
    from scipy.optimize import minimize
    from scipy.special import gammaln
    y = np.concatenate([c[0] for c in cities]).astype(float)
    g = np.concatenate([c[1] for c in cities])
    lx = np.log(np.concatenate([c[2] for c in cities]))
    city = np.repeat(np.arange(len(cities)), [len(c[0]) for c in cities])
    n = len(cities)

    def nll(q):
        a = np.r_[0.0, q[n:n + 2]]
        mu, r = np.exp(np.clip(q[city] + a[g] + q[n + 2] * lx, -30, 30)), np.exp(-q[n + 3])
        return -np.sum(gammaln(y + r) - gammaln(r) - gammaln(y + 1) + r * np.log(r / (r + mu)) + y * np.log(mu / (r + mu)))
    s = minimize(nll, np.r_[np.full(n, -3.0), 2.0, 3.0, 0.0, 0.0], method="Nelder-Mead", options={"maxiter": 20000, "maxfev": 20000, "fatol": 1e-8, "xatol": 1e-6})
    q = s.x
    return {"a": [0.0, float(q[n]), float(q[n + 1])], "b": float(q[n + 2]), "alpha": float(np.exp(q[n + 3])), "nll": float(s.fun), "converged": bool(s.success)}


def predict(spf, g, x):
    return np.exp(np.asarray(spf["a"])[g]) * scaled(x) ** spf["b"]


def eb(y, mu, alpha):
    """Empirical Bayes estimate per crosswalk; mu is first scaled to the record's total (with no strikes at all: mu)."""
    y = np.asarray(y, float)
    m = mu * (y.sum() / mu.sum()) if y.sum() > 0 else mu
    w = 1.0 / (1.0 + alpha * m)
    return w * m + (1 - w) * y


def fit():
    """The SPF from the saved Oakland training strikes and the Squirrel Hill random arm (10 % of its crosswalks were lit)."""
    from xnet import network as NW
    tr, sq = json.load(open("results/lights/train.json")), json.load(open("results/lights/transfer.json"))
    oak, squ = NW.build("oakland")[0], NW.build("squirrel_hill")[0]
    _, passages, _, _ = LT.pilot("squirrel_hill")
    s = fit_spf([(np.asarray(tr["strikes"]), classes(oak), scaled(tr["expo"])),
                 (np.asarray(sq["rows"]["random"]["strikes_per_leg"]), classes(squ), scaled(passages * np.asarray(squ["leg_rate"])))])
    s["source"] = "oakland train.json (seed 22) and squirrel_hill transfer.json random arm (seed 26)"
    json.dump(s, open(SPF, "w"), indent=1)
    return s


def history(area, copies, seconds, seed, warm_s=120.0):
    """N dark copies: strikes [N, legs] and exposure x [legs] (traffic counts pooled over the copies)."""
    net, rows, expo, _ = LT.simulate([0] * copies, seed, seconds, warm_s, area=area)
    y = np.stack([LT.strikes_per_leg(net, rows, rows["copy"] == c) for c in range(copies)])
    return net, y, LT.traffic_per_leg(net, expo.sum(0)) * np.asarray(net["leg_rate"], float)


def plans(y, mu, x, alpha, k):
    """Lit masks [2 N + 1, legs]: raw plan of each record, EB plan of each record, the SPF plan."""
    return np.stack([LT.top(r, x, k) for r in y] + [LT.top(eb(r, mu, alpha), x, k) for r in y] + [LT.top(mu, x, k)])


def arms(rows_of_arm, P, seed, seconds, area, warm_s=120.0):
    """One compiled run. rows_of_arm: {arm: row of P per copy}. Strikes, strikes at lit crosswalks and vehicle-km per arm."""
    from xnet import sim as X
    arm = np.repeat(list(rows_of_arm), [len(v) for v in rows_of_arm.values()])
    row = np.concatenate(list(rows_of_arm.values())).astype(int)
    net, rows, _, m = LT.simulate(row + 1, seed, seconds, warm_s, P, area=area)
    ped, out = rows["role"] == 4, {}
    leg = np.where(ped, LT.leg_of_track(net, rows["trk"]), -1)
    for a in rows_of_arm:
        q = ped & (arm[rows["copy"]] == a)
        d = dict(zip(X.METRICS, m[arm == a].sum(0).tolist()))
        out[a] = {"copies": int((arm == a).sum()), "strikes": int(d["pedestrian"]), "strikes_at_lit": int(P[row[rows["copy"][q]], leg[q]].sum()),
                  "veh_km": d["veh_m"] / 1000, "strikes_per_copy": np.bincount(rows["copy"][q], minlength=len(arm))[arm == a].tolist()}
    return out


def replicate(seed=34, times=2):
    """EB against SPF again on a fresh seed, each saved record's EB plan in `times` copies -> eb.json["replication"]."""
    from av_world import easy
    d = json.load(open(OUT))
    net, y, x, s = easy._build(d["area"])[0], unpack(d), np.asarray(d["history"]["expo"]), d["spf"]
    P, n = plans(y, predict(s, classes(net), x), x, s["alpha"], d["k"]), len(y)
    r = arms({"eb": np.tile(n + np.arange(n), times), "spf": np.full(n * times, 2 * n)}, P, seed, d["seconds"], d["area"])
    test = dict(zip(("RR", "lo", "hi", "p"), poisson_test(r["eb"]["strikes"], r["eb"]["veh_km"], r["spf"]["strikes"], r["spf"]["veh_km"])))
    a, b = (d["rows"][q] for q in ("eb", "spf"))
    pooled = poisson_test(a["strikes"] + r["eb"]["strikes"], a["veh_km"] + r["eb"]["veh_km"], b["strikes"] + r["spf"]["strikes"], b["veh_km"] + r["spf"]["veh_km"])
    differ = (P[n:2 * n] & ~P[2 * n]).sum(1)
    d["replication"] = {"seed": seed, "rows": r, "eb_vs_spf": test, "pooled_eb_vs_spf": dict(zip(("RR", "lo", "hi", "p"), pooled)),
                        "lights_that_differ": [int(differ.min()), float(differ.mean()), int(differ.max())]}
    json.dump(d, open(OUT, "w"), indent=1)
    return d["replication"]


def test(area="boston", copies=64, seconds=600.0, seeds=(31, 32), share=0.1, warm_s=120.0):
    spf = json.load(open(SPF))
    net, y, x = history(area, copies, seconds, seeds[0], warm_s)
    mu, k = predict(spf, classes(net), x), int(round(share * y.shape[1]))
    P = plans(y, mu, x, spf["alpha"], k)
    print("history: strikes per record", y.sum(1).mean(), "zero records", int((y.sum(1) == 0).sum()), "of", copies, flush=True)
    out = arms({"raw": np.arange(copies), "eb": copies + np.arange(copies), "spf": np.full(copies, 2 * copies)}, P, seeds[1], seconds, area, warm_s)
    return {"area": area, "k": k, "legs": int(y.shape[1]), "seeds": list(seeds), "seconds": seconds, "spf": spf,
            "history": {"strikes": [np.nonzero(r)[0].repeat(r[np.nonzero(r)[0]]).tolist() for r in y], "expo": x.tolist(),
                        "classes": {str(c): [int((classes(net) == c).sum()), int(y[:, classes(net) == c].sum())] for c in range(3)}},
            "rows": out}


def analyse(rows):
    def t(a, b):
        return dict(zip(("RR", "lo", "hi", "p"), poisson_test(rows[a]["strikes"], rows[a]["veh_km"], rows[b]["strikes"], rows[b]["veh_km"])))
    out = {"H1_eb_vs_raw": t("eb", "raw"), "S1_eb_vs_spf": t("eb", "spf"), "spf_vs_raw": t("spf", "raw")}
    out["H1_met"] = bool(out["H1_eb_vs_raw"]["RR"] < 1 and out["H1_eb_vs_raw"]["p"] < 0.05)
    return out


def unpack(d):
    y = np.zeros((len(d["history"]["strikes"]), d["legs"]), int)
    for r, legs in zip(y, d["history"]["strikes"]):
        np.add.at(r, np.asarray(legs, int), 1)
    return y


def curve(y, mu, x, alpha, k, sizes=(1, 2, 4, 8, 16, 32), reps=200, seed=0):
    """Pool r records, plan, and score the share of the strikes in all other records that fall on the lit crosswalks.
    Mean and 2.5 / 97.5 % quantiles over random choices of the r records."""
    rng, tot, out = np.random.default_rng(seed), y.sum(0), []
    spf = LT.top(mu, x, k)
    for r in sizes:
        res = []
        for _ in range(reps):
            h = y[rng.choice(len(y), r, replace=False)].sum(0)
            rest = tot - h
            res.append([rest[p].sum() / rest.sum() for p in (LT.top(h, x, k), LT.top(eb(h, mu, alpha), x, k), spf)] + [h.sum()])
        res = np.asarray(res, float)
        q = np.percentile(res[:, :3], [2.5, 97.5], axis=0)
        out.append({"records": r, "strikes": float(res[:, 3].mean())} |
                   {n: [float(res[:, i].mean()), float(q[0, i]), float(q[1, i])] for i, n in enumerate(("raw", "eb", "spf"))})
    return out


def finish():
    """Offline part: the curve, and Holm over the four secondary tests (S1 here, S2 to S4 in results/severity/severity.json)."""
    from av_world import easy
    d, sev = json.load(open(OUT)), json.load(open("results/severity/severity.json"))["tests"]
    net, y, x, s = easy._build(d["area"])[0], unpack(d), np.asarray(d["history"]["expo"]), d["spf"]
    d["curve"] = curve(y, predict(s, classes(net), x), x, s["alpha"], d["k"])
    p = {"S1_eb_vs_spf": d["tests"]["S1_eb_vs_spf"]["p"]} | {n: r["p"] for n, r in sev.items() if n[:2] in ("S2", "S3", "S4")}
    d["holm"] = {n: {"p": q, "reject": bool(r)} for (n, q), r in zip(p.items(), holm(list(p.values())))}
    json.dump(d, open(OUT, "w"), indent=1)
    return d


def main():
    ap = argparse.ArgumentParser()
    for f in ("fit", "quick", "curve", "replicate"):
        ap.add_argument("--" + f, action="store_true")
    a = ap.parse_args()
    if a.fit:
        print(fit())
    elif a.replicate:
        print(replicate())
    elif a.curve:
        d = finish()
        print(*d["curve"], d["holm"], sep="\n")
    else:
        d = test(copies=6, seconds=120.0, warm_s=60.0, seeds=(1, 2)) if a.quick else test()
        d["tests"] = analyse(d["rows"])
        print(d["history"]["classes"], d["rows"], d["tests"], sep="\n")
        if not a.quick:
            json.dump(d, open(OUT, "w"), indent=1)


if __name__ == "__main__":
    main()
