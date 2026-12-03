"""Failure probability of a falsification scenario family, by cross-entropy importance sampling.

`avlab.falsify` looks for failing scenarios. This module estimates how OFTEN a scenario drawn uniformly from the 7-cube fails,
p = P(fail), with a confidence interval, using the same number of simulations as plain Monte Carlo.

Proposal: q(theta) = lam * 1 + (1 - lam) * prod_d Beta(theta_d; a_d, b_d), on the unit cube (the target density is 1).
Stage s = 1..S: draw n from q, score with `falsify.smooth_score`, keep the rho*n lowest scores (the elite), weight each
elite by 1 / q, and refit every Beta by weighted moments (blend alpha with the old parameters). The final n_f draws from the
last q give p_hat = mean(fail / q); the stage draws are not used, so the estimate is unbiased.
"""
from __future__ import annotations

import json
import os
import sys

os.environ.setdefault("JAX_DEFAULT_PRNG_IMPL", "unsafe_rbg")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from jax.scipy.stats import beta as jbeta  # noqa: E402

D = 7
OUT = "results/falsify"
TUNED = dict(lam=0.3, S=3, n=192, n_f=448, rho=0.15, alpha=0.5)   # chosen on probe seeds 9000+, reported but not tested


def log_q(theta, a, b, lam):
    """log of the mixture density at theta [N, D]."""
    th = jnp.clip(theta, 1e-4, 1 - 1e-4)
    lb = jbeta.logpdf(th, a, b).sum(-1)
    return jnp.logaddexp(jnp.log(lam), jnp.log1p(-lam) + lb)


def draw(key, n, a, b, lam):
    k1, k2, k3 = jax.random.split(key, 3)
    u = jax.random.uniform(k1, (n, D))
    be = jax.random.beta(k2, jnp.broadcast_to(a, (n, D)), jnp.broadcast_to(b, (n, D)))
    return jnp.where((jax.random.uniform(k3, (n, 1)) < lam), u, be)


def fit_beta(theta, w):
    """Weighted method-of-moments Beta per dimension; shapes floored at 1 (no mass piling at the edges)."""
    w = w / w.sum()
    m = (w[:, None] * theta).sum(0)
    v = (w[:, None] * (theta - m) ** 2).sum(0) + 1e-4
    k = jnp.maximum(m * (1 - m) / v - 1.0, 2.0)
    return jnp.maximum(m * k, 1.0), jnp.maximum((1 - m) * k, 1.0)


def estimate(key, model=None, S=3, n=256, n_f=256, rho=0.1, alpha=0.7, lam=0.1):
    """Returns dict(p, se, lo, hi, k_fail, n_sims, a, b)."""
    from avlab import falsify as F
    from avlab import reflex as RF
    sim = F._sim(RF.Reflex() if model is None else model)
    a = b = jnp.ones(D)
    ne = max(int(n * rho), 3)
    for _ in range(S):
        key, k = jax.random.split(key)
        th = draw(k, n, a, b, lam)
        r = sim(th)
        sc = F.smooth_score(r)
        idx = jnp.argsort(sc)[:ne]
        w = jnp.exp(-log_q(th[idx], a, b, lam))
        a2, b2 = fit_beta(th[idx], w)
        a, b = (1 - alpha) * a + alpha * a2, (1 - alpha) * b + alpha * b2
    key, k = jax.random.split(key)
    th = draw(k, n_f, a, b, lam)
    r = sim(th)
    z = np.asarray(r["fail"], float) * np.exp(-np.asarray(log_q(th, a, b, lam)))
    p = float(z.mean())
    se = float(z.std(ddof=1) / np.sqrt(n_f))
    return dict(p=p, se=se, lo=max(p - 1.96 * se, 0.0), hi=p + 1.96 * se, k_fail=int(np.asarray(r["fail"]).sum()),
                n_sims=S * n + n_f, a=np.asarray(a).tolist(), b=np.asarray(b).tolist())


def monte_carlo(key, model=None, n=1024):
    """Plain Monte Carlo with the same budget: p_hat = failures / n and a Wilson-style normal interval."""
    from avlab import falsify as F
    from avlab import reflex as RF
    sim = F._sim(RF.Reflex() if model is None else model)
    r = sim(jax.random.uniform(key, (n, D)))
    k = int(np.asarray(r["fail"]).sum())
    p = k / n
    se = float(np.sqrt(max(p * (1 - p), 1.0 / n * 0.0) / n))
    return dict(p=p, se=se, lo=max(p - 1.96 * se, 0.0), hi=p + 1.96 * se, k_fail=k, n_sims=n)


def experiment(reps=60, truth=None):
    from scipy import stats
    from avlab.falsify import wilcoxon
    truth = truth or json.load(open(f"{OUT}/pfail_truth.json"))
    pt = truth["p"]
    rows = []
    for s in range(reps):
        e = estimate(jax.random.PRNGKey(3000 + s))
        m = monte_carlo(jax.random.PRNGKey(4000 + s))
        t = estimate(jax.random.PRNGKey(5000 + s), **TUNED)
        rows.append(dict(rep=s, is_p=e["p"], is_se=e["se"], is_lo=e["lo"], is_hi=e["hi"], is_k=e["k_fail"],
                         mc_p=m["p"], mc_k=m["k_fail"], tuned_p=t["p"], tuned_k=t["k_fail"]))
    ise = np.array([r["is_p"] for r in rows]) - pt
    mce = np.array([r["mc_p"] for r in rows]) - pt
    rel = np.array([r["is_p"] for r in rows]) / pt - 1
    cover = np.mean([r["is_lo"] <= pt <= r["is_hi"] for r in rows])
    boot = np.random.default_rng(0)
    ratios = []
    for _ in range(2000):
        i = boot.integers(0, reps, reps)
        ratios.append((mce[i] ** 2).mean() / (ise[i] ** 2).mean())
    tune = np.array([r["tuned_p"] for r in rows]) - pt
    sec_tuned = dict(mse_ratio_mc_over_tuned=float((mce ** 2).mean() / (tune ** 2).mean()), median_final_failures=float(np.median([r["tuned_k"] for r in rows])))
    p_w = wilcoxon(mce ** 2, ise ** 2)
    se_rel = rel.std(ddof=1) / np.sqrt(reps)
    t_bias = float(stats.ttest_1samp(rel, 0.0).pvalue)
    sec = dict(bias_rel=float(rel.mean()), bias_se=float(se_rel), bias_p=t_bias, coverage=float(cover))
    return dict(truth=truth, reps=reps, rows=rows, mse_is=float((ise ** 2).mean()), mse_mc=float((mce ** 2).mean()),
                mse_ratio=float((mce ** 2).mean() / (ise ** 2).mean()), ratio_ci=[float(np.percentile(ratios, 2.5)), float(np.percentile(ratios, 97.5))],
                wilcoxon_p=p_w, rel_sd_is=float(np.std([r["is_p"] for r in rows], ddof=1) / pt),
                rel_sd_mc=float(np.std([r["mc_p"] for r in rows], ddof=1) / pt), secondary=sec, tuned=sec_tuned, median_final_failures_default=float(np.median([r['is_k'] for r in rows])))


def main():
    reps = 6 if "--quick" in sys.argv else 60
    out = experiment(reps)
    os.makedirs(OUT, exist_ok=True)
    path = f"{OUT}/pfail{'_quick' if reps == 6 else ''}.json"
    json.dump(out, open(path, "w"), indent=1)
    print({k: v for k, v in out.items() if k not in ("rows",)})


if __name__ == "__main__":
    main()
