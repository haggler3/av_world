"""Failure map of the lane falsifier: how big is the avoidable-failure region, where is it, and a search that spreads over it.

Read-only over `avlab.falsify` (the 7-parameter lane scenario, the AV stack under test and the avoidability reference); `xnet/`
is untouched. The simulator for one scenario costs about 30 microseconds in a batch, so a uniform Monte Carlo over the cube is
cheap enough to give ground truth.

    mc_map(key, N)    N uniform scenarios -> failure rate p with a Wilson 95 % interval, k-means modes of the failures,
                      and the failure rate by fifth of each parameter.
    mode_search(key)  budget B = n0 + rounds * n scenarios:
                          n0 uniform draws; then each round cluster the failures found so far (k-means, k <= kmax) and draw
                          n scenarios, each from a cluster chosen with probability proportional to 1 / (1 + its size)
                          (rare modes get more draws), from N(cluster mean, max(1.5 * cluster std, sd_min)^2), clipped to
                          the cube; with probability `explore` a draw is uniform instead.
    coverage(th, modes, radius)   share of ground-truth modes with a found failure within `radius` (unit cube).

    python -m avlab.failmap --quick     # 16k map, 2 seeds
    python -m avlab.failmap             # 262k map + the pre-registered comparison -> results/failmap/failmap.json
"""
import argparse
import json
import os
import time

from avlab import falsify as F  # sets the PRNG implementation before jax is imported elsewhere

import jax  # noqa: E402
import numpy as np  # noqa: E402

OUT = "results/failmap"


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return float(max(c - h, 0.0)), float(min(c + h, 1.0))


def kmeans(x, k, seed=0, iters=30):
    """Plain k-means with k-means++ start. Returns labels [n] and centres [k, d]. k is cut to the number of points."""
    x = np.asarray(x, float)
    k = max(1, min(k, len(x)))
    rng = np.random.default_rng(seed)
    c = [x[rng.integers(len(x))]]
    for _ in range(k - 1):
        d2 = np.min([((x - ci) ** 2).sum(1) for ci in c], axis=0)
        c.append(x[rng.choice(len(x), p=d2 / d2.sum())] if d2.sum() > 0 else x[rng.integers(len(x))])
    c = np.array(c)
    for _ in range(iters):
        lab = np.argmin(((x[:, None, :] - c[None]) ** 2).sum(-1), axis=1)
        new = np.array([x[lab == j].mean(0) if (lab == j).any() else c[j] for j in range(k)])
        if np.allclose(new, c):
            break
        c = new
    return lab, c


def pick_k(x, kmax=6, seed=0):
    """k in 1..kmax with the largest mean silhouette (k = 1 if fewer than 4 points)."""
    if len(x) < 4:
        return 1
    best, bk = -1.0, 1
    d = np.sqrt(((x[:, None] - x[None]) ** 2).sum(-1))
    for k in range(2, min(kmax, len(x) - 1) + 1):
        lab, _ = kmeans(x, k, seed)
        if len(set(lab)) < 2:
            continue
        s = []
        for i in range(len(x)):
            same = lab == lab[i]
            a = d[i, same].sum() / max(same.sum() - 1, 1)
            b = min(d[i, lab == j].mean() for j in set(lab) if j != lab[i])
            s.append((b - a) / max(a, b, 1e-9))
        m = float(np.mean(s))
        if m > best:
            best, bk = m, k
    return bk if best > 0.25 else 1


def mc_map(key, N=262144, model=None, chunk=32768, kmax=6):
    from avlab import reflex as RF
    sim = F._sim(RF.Reflex() if model is None else model)
    ths, fails, avo = [], [], []
    chunk = min(chunk, N)
    for _ in range(N // chunk):
        key, k = jax.random.split(key)
        th = jax.random.uniform(k, (chunk, 7))
        r = sim(th)
        ths.append(np.asarray(th)); fails.append(np.asarray(r["fail"])); avo.append(np.asarray(r["avoidable"]))
    th, f, av = np.concatenate(ths), np.concatenate(fails), np.concatenate(avo)
    lo, hi = wilson(int(f.sum()), len(f))
    fx = th[f]
    k = pick_k(fx[:2000], kmax)
    lab, cen = kmeans(fx, k) if len(fx) else (np.zeros(0, int), np.zeros((0, 7)))
    modes = [dict(share=float((lab == j).mean()), centre=cen[j].tolist(), centre_phys=(F.LO + cen[j] * (F.HI - F.LO)).tolist(),
                  spread=float(fx[lab == j].std(0).mean())) for j in range(len(cen))]
    byparam = {}
    for i, nm in enumerate(F.NAMES):
        b = np.minimum((th[:, i] * 5).astype(int), 4)
        byparam[nm] = [float(f[b == q].mean()) for q in range(5)]
    return dict(N=len(f), failures=int(f.sum()), rate=float(f.mean()), rate_ci=[lo, hi], avoidable_share=float(av.mean()),
                k=int(k), modes=modes, rate_by_fifth=byparam), th, f


def _sample(key, mu, sd, n):
    return np.clip(mu + sd * np.asarray(jax.random.normal(key, (n, 7))), 0.0, 1.0)


def mode_search(key, model=None, n0=256, rounds=3, n=256, kmax=3, explore=0.1, sd_min=0.04):
    """Cluster-guided search. Returns thetas, scores, fail flags (as `falsify.cem2` does)."""
    from avlab import reflex as RF
    sim = F._sim(RF.Reflex() if model is None else model)
    rng = np.random.default_rng(int(np.asarray(jax.random.randint(key, (), 0, 2**30))))
    key, k = jax.random.split(key)
    th = np.asarray(jax.random.uniform(k, (n0, 7)))
    r = sim(th)
    ths, scs, fl = [th], [np.asarray(r["score"])], [np.asarray(r["fail"])]
    for _ in range(rounds):
        allth, allf = np.concatenate(ths), np.concatenate(fl)
        fx = allth[allf]
        key, k1, k2 = jax.random.split(key, 3)
        if len(fx) == 0:
            new = np.asarray(jax.random.uniform(k1, (n, 7)))
        else:
            lab, cen = kmeans(fx, min(kmax, pick_k(fx, kmax)))
            sizes = np.array([(lab == j).sum() for j in range(len(cen))], float)
            sds = np.array([max(1.0, 0) * 1.5 * fx[lab == j].std(0) if (lab == j).sum() > 1 else np.zeros(7) for j in range(len(cen))])
            sds = np.maximum(sds, sd_min)
            w = 1.0 / (1.0 + sizes); w /= w.sum()
            pick = rng.choice(len(cen), size=n, p=w)
            z = np.asarray(jax.random.normal(k1, (n, 7)))
            new = np.clip(cen[pick] + sds[pick] * z, 0.0, 1.0)
            uni = rng.random(n) < explore
            new[uni] = np.asarray(jax.random.uniform(k2, (n, 7)))[uni]
        r = sim(new)
        ths.append(new); scs.append(np.asarray(r["score"])); fl.append(np.asarray(r["fail"]))
    return np.concatenate(ths), np.concatenate(scs), np.concatenate(fl)


def coverage(th_fail, modes, radius=0.2):
    """Share of ground-truth mode centres with at least one found failure within `radius`."""
    if not modes:
        return float("nan")
    if len(th_fail) == 0:
        return 0.0
    return float(np.mean([np.min(np.linalg.norm(th_fail - np.array(m["centre"]), axis=1)) <= radius for m in modes]))


def experiment(modes, seeds=30, model=None):
    rows = []
    for s in range(seeds):
        _, _, f_r = F.random_search(jax.random.PRNGKey(2000 + s), model)
        th_c, _, f_c = F.cem2(jax.random.PRNGKey(1000 + s), model, 64, 4, 4, True)
        th_g, _, f_g = mode_search(jax.random.PRNGKey(3000 + s), model)
        th_r = F.random_search(jax.random.PRNGKey(2000 + s), model)[0]
        rows.append(dict(seed=s, rnd=int(f_r.sum()), cem=int(f_c.sum()), guided=int(f_g.sum()),
                         cem_distinct=F.distinct(th_c[f_c]), guided_distinct=F.distinct(th_g[f_g]), rnd_distinct=F.distinct(th_r[f_r]),
                         rnd_cov=coverage(th_r[f_r], modes), cem_cov=coverage(th_c[f_c], modes), guided_cov=coverage(th_g[f_g], modes)))
    return rows


def summarise(rows):
    out = dict(seeds=len(rows))
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(rows), (5000, len(rows)))
    g = np.array([x["guided"] for x in rows]); c = np.array([x["cem"] for x in rows]); r = np.array([x["rnd"] for x in rows])
    q = (g[idx].sum(1) + .5) / (c[idx].sum(1) + .5)
    out["H1"] = dict(guided_total=int(g.sum()), cem_total=int(c.sum()), rnd_total=int(r.sum()),
                     guided_median=float(np.median(g)), cem_median=float(np.median(c)),
                     ratio_vs_cem=float((g.sum() + .5) / (c.sum() + .5)), ratio_ci=[float(np.percentile(q, 2.5)), float(np.percentile(q, 97.5))],
                     p=F.wilcoxon(g, c))
    gd = np.array([x["guided_distinct"] for x in rows]); cd = np.array([x["cem_distinct"] for x in rows])
    gc = np.array([x["guided_cov"] for x in rows]); cc = np.array([x["cem_cov"] for x in rows])
    ps = [F.wilcoxon(gd, cd), F.wilcoxon(gc, cc)]
    hp = F.holm(ps)
    out["secondary"] = dict(distinct=dict(guided_median=float(np.median(gd)), cem_median=float(np.median(cd)), p=ps[0], holm=float(hp[0])),
                            coverage=dict(guided_mean=float(gc.mean()), cem_mean=float(cc.mean()), rnd_mean=float(np.mean([x["rnd_cov"] for x in rows])),
                                          p=ps[1], holm=float(hp[1])))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--seeds", type=int, default=30)
    a = ap.parse_args()
    t0 = time.time()
    m, th, f = mc_map(jax.random.PRNGKey(7), 16384 if a.quick else 262144)
    print(json.dumps({k: v for k, v in m.items() if k != "rate_by_fifth"}, indent=1)[:1500])
    rows = experiment(m["modes"], 2 if a.quick else a.seeds)
    summ = summarise(rows)
    summ["seconds"] = round(time.time() - t0, 1)
    print(json.dumps(summ, indent=1))
    if not a.quick:
        os.makedirs(OUT, exist_ok=True)
        np.savez_compressed(f"{OUT}/map_failures.npz", fail_theta=th[f].astype(np.float16))
        json.dump(dict(map=m, summary=summ, rows=rows), open(f"{OUT}/failmap.json", "w"), indent=1)


if __name__ == "__main__":
    main()
