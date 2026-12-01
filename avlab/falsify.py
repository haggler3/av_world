"""Falsification: a cross-entropy search for avoidable crashes of an AV policy on a scripted lane. `xnet/` is untouched.

A scenario is a point theta in the unit cube [0, 1]^7 that sets one straight-lane encounter (`decode`):

    v      AV and leader speed at t = 0                 6 .. 15 m/s
    th     AV time gap to the leader at t = 0          0.8 .. 3.0 s     (gap = th * v)
    b      leader braking                                0 .. 8 m/s^2   (holds until the leader stops)
    tb     leader brake onset                            1 .. 6 s
    cg     cut-in gap ahead of the AV                    3 .. 30 m
    cdv    cut-in speed minus AV speed at the cut-in    -8 .. +2 m/s     (the cut-in car keeps its speed)
    tc     cut-in time                                   1 .. 6 s

The AV under test sees the scene through `avlab.reflex` (default: 2.0 s delayed view with constant-velocity prediction,
fused with a 10 m zero-delay reflex) and drives with the careful IDM policy of `avlab.teb` (a = 3u up, 8u down, as in the
scripted lanes of `avlab.reflex_plot`). All N scenarios run together in one jitted `lax.scan` (0.2 s steps, 12 s).

Avoidable. A crash counts only when a reference driver avoids it. The reference is a reaction-time model in the spirit of the
"competent and careful driver" of UN R157 Annex 3: it starts from the AV's own state at the first hazard (cut-in or brake
onset), keeps its speed for 0.75 s, then brakes at 7.6 m/s^2 until it is no faster than the car in front. It sees the
truth. With two hazards the reference is run twice, from the AV's state at each, and must keep a gap > 0 (counted from its
hazard on) in both. A scenario where a reference hits is unavoidable and is not a failure of the AV.

Search. Minimise the score s(theta) = AV minimum gap [m] if the reference keeps a gap > 0, else 50 (unavoidable). The
cross-entropy method (CEM) keeps a diagonal Gaussian over the cube:

    mu, sd = 0.5, 0.3
    repeat G times:  draw n thetas ~ N(mu, sd^2) clipped to [0, 1];  score them;
                     elite = the n * rho with the lowest score;  mu, sd = (1 - a) (mu, sd) + a (mean, std of elite), sd >= 0.02
Baseline: n * G thetas drawn uniformly from the cube (same number of simulations).

    python -m avlab.falsify --quick           # one seed of each, prints counts
    python -m avlab.falsify                   # the pre-registered comparison -> results/falsify/falsify.json

Seeds reproduce only with JAX_DEFAULT_PRNG_IMPL=unsafe_rbg, which this module sets if jax is not imported first.
"""
import argparse
import functools
import json
import os
import time

os.environ.setdefault("JAX_DEFAULT_PRNG_IMPL", "unsafe_rbg")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

DT, L, T_S = 0.2, 4.5, 12.0
NAMES = ("v", "th", "b", "tb", "cg", "cdv", "tc")
LO = np.array([6.0, 0.8, 0.0, 1.0, 3.0, -8.0, 1.0], np.float32)
HI = np.array([15.0, 3.0, 8.0, 6.0, 30.0, 2.0, 6.0], np.float32)
REF_REACT, REF_BRAKE = 0.75, 7.6
UNAVOIDABLE = 50.0
OUT = "results/falsify"


def decode(theta):
    """[N, 7] unit-cube points -> dict of physical parameters, each [N]."""
    p = jnp.asarray(LO) + jnp.clip(theta, 0.0, 1.0) * jnp.asarray(HI - LO)
    return {k: p[:, i] for i, k in enumerate(NAMES)}


def obs_of(v, gap, vl):
    """Batched version of avlab.sensornoise_plot._obs (desired speed 15.5 m/s, a leader always present)."""
    n = v.shape[0]
    o = jnp.zeros((n, 28), jnp.float32)
    o = o.at[:, 0].set(v / 15).at[:, 3].set(15.5 / 15).at[:, 16].set(1.0)
    o = o.at[:, 8].set(1.0).at[:, 9].set(jnp.clip(gap / 50, -0.1, 3.0)).at[:, 10].set(vl / 15)
    o = o.at[:, 11].set(jnp.clip((v - vl) / 10, -2, 2))
    o = o.at[:, 25].set(jnp.clip(jnp.maximum(v - vl, 0) ** 2 / (2 * jnp.maximum(gap - 2, 0.5)) / 8, 0, 2))
    return o.at[:, 26].set(jnp.clip(gap / jnp.maximum(v, 1) / 3, 0, 2))


def front(p, t, x):
    """Position of the rear of the car in front of a follower at x [N], and its speed, at time t (open loop)."""
    tbk = jnp.maximum(t - p["tb"], 0.0)
    t_stop = jnp.where(p["b"] > 0, p["v"] / jnp.maximum(p["b"], 1e-6), jnp.inf)
    tau = jnp.minimum(tbk, t_stop)
    lx = p["th"] * p["v"] + L + p["v"] * t - 0.5 * p["b"] * tau ** 2       # leader front-of-follower frame: rear = lx - L
    lv = jnp.where(tbk < t_stop, p["v"] - p["b"] * tbk, 0.0)
    return lx - L, lv


def simulate(theta, model=None, return_traj=False):
    """Run AV and reference on every scenario. Returns dict of [N] arrays (and [T, N] traces if return_traj)."""
    from avlab import reflex as RF
    from avlab import teb as T
    model = RF.Reflex() if model is None else model
    p = decode(theta)
    n = theta.shape[0]
    K = int(T_S / DT)
    t_b = p["tb"] + jnp.where(p["b"] > 0.05, 0.0, jnp.inf)
    t_h1, t_h2 = jnp.minimum(t_b, p["tc"]), jnp.maximum(t_b, p["tc"])
    t_h2 = jnp.where(jnp.isfinite(t_h2), t_h2, t_h1)
    mem0 = RF.init_mem_for(model)(n)

    def world(t, x, v, cut, started):
        """Advance the one cut-in car (rear, speed) and return the front (rear, speed) seen by a follower at x.
        The cut-in car appears at tc, cg ahead of the AV at v_AV + cdv, only if it fits 2 m behind the leader; it never
        passes the leader (it is held 2 m behind and takes the leader's speed)."""
        lrear, lv = front(p, t, x)
        first = (t >= p["tc"]) & ~started
        fits = x + L + p["cg"] + L + 2.0 <= lrear
        cr = jnp.where(first, jnp.where(fits, x + L + p["cg"], jnp.inf), cut[0])
        cv = jnp.where(first, jnp.maximum(v + p["cdv"], 0.0), cut[1])
        blocked = cr + L + 2.0 > lrear
        cr = jnp.where(blocked & jnp.isfinite(cr), lrear - L - 2.0, cr)
        cv = jnp.where(blocked, jnp.minimum(cv, lv), cv)
        return (cr, cv), started | first

    def seen(x, cut, lrear, lv):
        use = cut[0] < lrear
        return jnp.where(use, cut[0], lrear), jnp.where(use, cut[1], lv)

    def step(c, k):
        x, v, mem, cut, refs, hit, mg, imp, started = c
        t = k * DT
        cut, started = world(t, x, v, cut, started)
        lrear, lv = front(p, t, x)
        fr, fv = seen(x, cut, lrear, lv)
        gap = fr - x - L
        o, mem = RF.perceive(obs_of(v, gap, fv), None, mem, model)
        u = T.idm_policy_masked(o, None, jnp.ones(n, bool))[0][:, 0]
        a = jnp.where(u >= 0, 3 * u, 8 * u)
        newhit = (gap <= 0) & ~hit
        imp = jnp.where(newhit, v - fv, imp)
        hit = hit | (gap <= 0)
        mg = jnp.minimum(mg, gap)
        # reference: same state until the hazard; then 0.75 s at constant speed; then -7.6 m/s^2 until no faster than the front
        new_refs, rgaps = [], []
        for (xr, vr, mgr), t_haz in zip(refs, (t_h1, t_h2)):
            rfr, rfv = seen(xr, cut, lrear, lv)
            rgap = rfr - xr - L
            mgr = jnp.minimum(mgr, jnp.where(t < t_haz, 1e3, rgap))
            pre = t < t_haz
            brake = (t >= t_haz + REF_REACT) & (vr > rfv)
            new_refs.append((xr, vr, mgr, pre, brake, rfv))
            rgaps.append(rgap)
        v_av = jnp.where(hit, v, jnp.maximum(v + a * DT, 0.0))
        x = jnp.where(hit, x, x + v_av * DT)
        v = v_av
        refs = []
        for xr, vr, mgr, pre, brake, rfv in new_refs:
            vr2 = jnp.where(pre, v, jnp.where(brake, jnp.maximum(vr - REF_BRAKE * DT, jnp.minimum(rfv, vr)), vr))
            refs.append((jnp.where(pre, x, xr + vr2 * DT), vr2, mgr))
        refs = tuple(refs)
        # the cut-in car moves at its own speed
        cut = (cut[0] + cut[1] * DT, cut[1])
        return (x, v, mem, cut, refs, hit, mg, imp, started), (gap, rgaps[0], rgaps[1], v, fv, o[:, 9] * 50)

    z = jnp.zeros(n)
    big = jnp.full(n, 1e3)
    c0 = (z, p["v"], mem0, (jnp.full(n, jnp.inf), z), ((z, p["v"], big), (z, p["v"], big)), jnp.zeros(n, bool), big, z, jnp.zeros(n, bool))
    c, tr = jax.lax.scan(step, c0, jnp.arange(K))
    out = dict(hit=c[5], min_gap=c[6], ref_min_gap=jnp.minimum(c[4][0][2], c[4][1][2]), impact=c[7])
    out["avoidable"] = out["ref_min_gap"] > 0
    out["fail"] = out["hit"] & out["avoidable"]
    out["score"] = jnp.where(out["avoidable"], out["min_gap"], UNAVOIDABLE)
    out["smooth"] = smooth_score(out["min_gap"], out["ref_min_gap"])
    if return_traj:
        out["traj"] = dict(gap=tr[0], ref_gap1=tr[1], ref_gap2=tr[2], v=tr[3], v_front=tr[4], seen=tr[5])
        out["t_h1"], out["t_h2"] = t_h1, t_h2
    return out


def smooth_score(av_gap, ref_gap):
    """A search score with no plateau. Failures (AV gap <= 0 while the reference keeps a gap) score below 0.

    avoidable (ref_gap > 0):  av_gap - ref_gap       (negative once the AV does worse than the reference by its own margin)
    unavoidable:              UNAVOIDABLE_BASE - ref_gap   (positive and larger the deeper the reference crashes, so the search
                                                      still sees a slope towards the edge of the avoidable region)
    The lowest score is wanted. Unlike `score`, scenarios the reference also hits are ranked, not tied at 50."""
    return jnp.where(ref_gap > 0, jnp.minimum(av_gap, 1e2) - jnp.minimum(ref_gap, 1e2), 20.0 - ref_gap)


@functools.lru_cache(None)
def _sim(model):
    return jax.jit(lambda th: simulate(th, model))


def cem(key, model=None, n=128, G=8, rho=0.1, alpha=0.7, sd_min=0.02):
    """Cross-entropy search. Returns all thetas [G*n, 7], their scores and fail flags, and the final (mu, sd)."""
    from avlab import reflex as RF
    sim = _sim(RF.Reflex() if model is None else model)
    mu, sd = jnp.full(7, 0.5), jnp.full(7, 0.3)
    ths, scs, fails = [], [], []
    ne = max(int(n * rho), 2)
    for g in range(G):
        key, k = jax.random.split(key)
        th = jnp.clip(mu + sd * jax.random.normal(k, (n, 7)), 0.0, 1.0)
        r = sim(th)
        el = th[jnp.argsort(r["score"])[:ne]]
        mu = (1 - alpha) * mu + alpha * el.mean(0)
        sd = jnp.maximum((1 - alpha) * sd + alpha * el.std(0), sd_min)
        ths.append(np.asarray(th)); scs.append(np.asarray(r["score"])); fails.append(np.asarray(r["fail"]))
    return np.concatenate(ths), np.concatenate(scs), np.concatenate(fails), (np.asarray(mu), np.asarray(sd))


def cem_restarts(key, model=None, n=128, R=4, G=2, rho=0.1, alpha=0.7, sd_min=0.02, score="smooth"):
    """R independent CEM runs of G generations of n scenarios each (budget R*G*n, as `cem` with R*G generations).
    Each restart starts from a fresh wide Gaussian (mu = 0.5, sd = 0.3), except that the first generation of restart r > 0 is
    drawn only from points at least 0.25 (unit-cube distance) from every earlier restart's final mean, when such points exist
    among 4n candidates (otherwise it takes the 4n candidates' farthest n). Returns thetas, scores, fail flags, restart index."""
    from avlab import reflex as RF
    sim = _sim(RF.Reflex() if model is None else model)
    ne = max(int(n * rho), 2)
    ths, scs, fails, ridx, centres = [], [], [], [], []
    for r in range(R):
        mu, sd = jnp.full(7, 0.5), jnp.full(7, 0.3)
        for g in range(G):
            key, k = jax.random.split(key)
            if g == 0 and centres:
                cand = jnp.clip(mu + sd * jax.random.normal(k, (4 * n, 7)), 0.0, 1.0)
                d = jnp.min(jnp.linalg.norm(cand[:, None, :] - jnp.stack(centres)[None], axis=-1), axis=1)
                th = cand[jnp.argsort(-d)[:n]]
            else:
                th = jnp.clip(mu + sd * jax.random.normal(k, (n, 7)), 0.0, 1.0)
            out = sim(th)
            sc = out["smooth"] if score == "smooth" else out["score"]
            el = th[jnp.argsort(sc)[:ne]]
            mu = (1 - alpha) * mu + alpha * el.mean(0)
            sd = jnp.maximum((1 - alpha) * sd + alpha * el.std(0), sd_min)
            ths.append(np.asarray(th)); scs.append(np.asarray(sc)); fails.append(np.asarray(out["fail"]))
            ridx += [r] * n
        centres.append(mu)
    return np.concatenate(ths), np.concatenate(scs), np.concatenate(fails), np.asarray(ridx)


def random_search(key, model=None, n=128, G=8):
    from avlab import reflex as RF
    sim = _sim(RF.Reflex() if model is None else model)
    th = jax.random.uniform(key, (n * G, 7))
    r = sim(th)
    return np.asarray(th), np.asarray(r["score"]), np.asarray(r["fail"])


def distinct(thetas, radius=0.15):
    """Greedy count of failures at least `radius` apart (unit-cube Euclidean distance)."""
    keep = []
    for t in thetas:
        if all(np.linalg.norm(t - s) >= radius for s in keep):
            keep.append(t)
    return len(keep)


def wilcoxon(x, y):
    from scipy import stats
    d = np.asarray(x, float) - np.asarray(y, float)
    if np.all(d == 0):
        return 1.0
    return float(stats.wilcoxon(x, y, zero_method="wilcox", alternative="two-sided").pvalue)


def holm(ps):
    ps = np.asarray(ps, float)
    order = np.argsort(ps)
    m, adj, run = len(ps), np.empty(len(ps)), 0.0
    for i, j in enumerate(order):
        run = max(run, (m - i) * ps[j])
        adj[j] = min(run, 1.0)
    return adj


def experiment(seeds=30, n=128, G=8, model=None):
    rows = []
    for s in range(seeds):
        th_c, sc_c, f_c, (mu, sd) = cem(jax.random.PRNGKey(1000 + s), model, n, G)
        th_r, sc_r, f_r = random_search(jax.random.PRNGKey(2000 + s), model, n, G)
        rows.append(dict(seed=s, cem_fail=int(f_c.sum()), rnd_fail=int(f_r.sum()),
                         cem_distinct=distinct(th_c[f_c]), rnd_distinct=distinct(th_r[f_r]),
                         cem_first=int(np.argmax(f_c)) if f_c.any() else None,
                         rnd_first=int(np.argmax(f_r)) if f_r.any() else None,
                         cem_best=float(sc_c.min()), rnd_best=float(sc_r.min()),
                         cem_worst_theta=th_c[np.argmin(sc_c)].tolist(), mu=mu.tolist(), sd=sd.tolist()))
    return rows


def summarise(rows, budget):
    cf = np.array([r["cem_fail"] for r in rows]); rf = np.array([r["rnd_fail"] for r in rows])
    cd = np.array([r["cem_distinct"] for r in rows]); rd = np.array([r["rnd_distinct"] for r in rows])
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(rows), (5000, len(rows)))
    ratio = (cf[idx].sum(1) + 0.5) / (rf[idx].sum(1) + 0.5)
    p1 = wilcoxon(cf, rf)
    p2 = wilcoxon(cd, rd)
    any_c, any_r = int((cf > 0).sum()), int((rf > 0).sum())
    from scipy import stats
    p3 = float(stats.binomtest(int(((cf > 0) & (rf == 0)).sum()), int(((cf > 0) != (rf > 0)).sum()) or 1).pvalue) \
        if ((cf > 0) != (rf > 0)).any() else 1.0
    return dict(budget=budget, seeds=len(rows),
                cem_fail_rate=float(cf.sum() / (budget * len(rows))), rnd_fail_rate=float(rf.sum() / (budget * len(rows))),
                fail_ratio=float((cf.sum() + 0.5) / (rf.sum() + 0.5)),
                fail_ratio_ci=[float(np.percentile(ratio, 2.5)), float(np.percentile(ratio, 97.5))],
                cem_fail_median=float(np.median(cf)), rnd_fail_median=float(np.median(rf)),
                p_H1_wilcoxon=p1,
                cem_distinct_median=float(np.median(cd)), rnd_distinct_median=float(np.median(rd)),
                seeds_with_failure=dict(cem=any_c, rnd=any_r),
                p_secondary_raw=dict(distinct=p2, any_failure_mcnemar=p3),
                p_secondary_holm=dict(zip(["distinct", "any_failure_mcnemar"], holm([p2, p3]).tolist())))


def experiment2(seeds=40, n=128, model=None, base=5000):
    """2026-12-01: plain CEM vs smooth-score CEM vs restart CEM vs uniform random, same budget (8 generations of n), per seed."""
    rows = []
    for s in range(seeds):
        row = dict(seed=s)
        for name, fn in (("plain", lambda k: cem_restarts(k, model, n, 1, 8, score="old")),
                         ("smooth", lambda k: cem_restarts(k, model, n, 1, 8, score="smooth")),
                         ("restart", lambda k: cem_restarts(k, model, n, 4, 2, score="smooth")),
                         ("random", lambda k: random_search(k, model, n, 8))):
            out = fn(jax.random.PRNGKey(base + s))
            th, f = out[0], out[2]
            row[name] = dict(fail=int(f.sum()), distinct=distinct(th[f]) if f.any() else 0)
        rows.append(row)
    return rows


def summarise2(rows):
    g = lambda m, k: np.array([r[m][k] for r in rows])
    p1 = wilcoxon(g("restart", "distinct"), g("plain", "distinct"))
    p_s1 = wilcoxon(g("restart", "distinct"), g("random", "distinct"))
    p_s3 = wilcoxon(g("smooth", "distinct"), g("plain", "distinct"))
    from scipy import stats
    a, b = int(((g("restart", "fail") > 0) & (g("plain", "fail") == 0)).sum()), int(((g("restart", "fail") == 0) & (g("plain", "fail") > 0)).sum())
    p_s2 = float(stats.binomtest(a, a + b).pvalue) if a + b else 1.0
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(rows), (5000, len(rows)))
    d = (g("restart", "distinct") - g("plain", "distinct"))
    boot = np.median(d[idx], axis=1)
    ps = [p_s1, p_s2, p_s3]
    return dict(seeds=len(rows), p_H1=p1, median_distinct={m: float(np.median(g(m, "distinct"))) for m in ("plain", "smooth", "restart", "random")},
                mean_distinct={m: float(g(m, "distinct").mean()) for m in ("plain", "smooth", "restart", "random")},
                seeds_with_failure={m: int((g(m, "fail") > 0).sum()) for m in ("plain", "smooth", "restart", "random")},
                median_diff_restart_minus_plain=float(np.median(d)), median_diff_ci=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                p_secondary_raw=dict(restart_vs_random=p_s1, seeds_restart_vs_plain=p_s2, smooth_vs_plain=p_s3),
                p_secondary_holm=dict(zip(["restart_vs_random", "seeds_restart_vs_plain", "smooth_vs_plain"], holm(ps).tolist())),
                discordant=dict(restart_only=a, plain_only=b))


def main2():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    from avlab import reflex as RF
    t0 = time.time()
    rows = experiment2(3 if a.quick else 40)
    summ = summarise2(rows)
    clean = RF.Reflex(delay_s=0.0, range_m=0.0)
    summ["clean_restart_fail_per_seed"] = [int(cem_restarts(jax.random.PRNGKey(5000 + s), clean)[2].sum()) for s in range(3 if a.quick else 40)]
    summ["seconds"] = round(time.time() - t0, 1)
    print(json.dumps(summ, indent=1))
    if not a.quick:
        os.makedirs(OUT, exist_ok=True)
        json.dump(dict(summary=summ, rows=rows), open(f"{OUT}/falsify_restarts.json", "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--seeds", type=int, default=30)
    a = ap.parse_args()
    t0 = time.time()
    seeds = 2 if a.quick else a.seeds
    rows = experiment(seeds)
    summ = summarise(rows, 128 * 8)
    from avlab import reflex as RF
    clean = RF.Reflex(delay_s=0.0, range_m=0.0)
    cf = [int(cem(jax.random.PRNGKey(1000 + s), clean)[2].sum()) for s in range(seeds)]
    summ["clean_cem_fail_per_seed"] = cf
    summ["seconds"] = round(time.time() - t0, 1)
    print(json.dumps(summ, indent=1))
    if not a.quick:
        os.makedirs(OUT, exist_ok=True)
        json.dump(dict(summary=summ, rows=rows, params=dict(names=NAMES, lo=LO.tolist(), hi=HI.tolist(),
                                                            ref_react_s=REF_REACT, ref_brake=REF_BRAKE, n=128, G=8)),
                  open(f"{OUT}/falsify.json", "w"), indent=1)


if __name__ == "__main__":
    import sys
    if "--restarts" in sys.argv:
        sys.argv.remove("--restarts")
        main2()
    else:
        main()
