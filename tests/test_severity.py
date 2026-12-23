"""avlab.severity (fatality risk from impact speed) and avlab.lightseb (empirical Bayes lighting plans)."""
import numpy as np

from avlab import lights as LT
from avlab import lightseb as EB
from avlab import severity as SV


def test_risk_curve_matches_published_points():
    # the conference abstract of the same team: 5 % at 28, 10 % at 36, 50 % at 57, 75 % at 67, 90 % at 78 km/h
    p = SV.p_fatal([28, 36, 57, 67, 78])
    assert np.allclose(p, [0.05, 0.10, 0.50, 0.75, 0.90], atol=0.015)
    assert abs((p[1] / (1 - p[1])) / (p[0] / (1 - p[0])) - 1.11 ** 8) < 1e-9


def test_per_copy_counts_only_pedestrians():
    rows = {"role": np.array([4, 1, 4, 4]), "copy": np.array([0, 0, 2, 2]), "v": np.array([57, 99, 57, 0]) / 3.6}
    k, d = SV.per_copy(rows, 3)
    assert k.tolist() == [1, 0, 2] and np.allclose(d, [0.5, 0, 0.5 + SV.p_fatal(0.0)])


def test_ratio_tests():
    rng = np.random.default_rng(0)
    t = np.ones(40)
    a, b = rng.poisson(2, 40), rng.poisson(6, 40)
    r = SV.ratio_test(a, t, b, t, reps=2000)
    assert abs(r["RR"] - a.sum() / b.sum()) < 1e-12 and r["lo"] < r["RR"] < r["hi"] < 1 and r["p"] < 0.01
    ps = [SV.ratio_test(rng.poisson(3, 20), t[:20], rng.poisson(3, 20), t[:20], reps=400, seed=i)["p"] for i in range(200)]
    assert np.mean(np.asarray(ps) < 0.05) < 0.10  # the test keeps its level under the null
    s = SV.ratio_of_ratios(a * 0.1, a, b * 0.5, b, reps=2000)
    assert abs(s["RR"] - 0.2) < 1e-9 and s["p"] < 0.01


def test_eb_estimate():
    mu, y = np.array([1.0, 1.0, 2.0]), np.array([0, 4, 0])
    e = EB.eb(y, mu, alpha=0.5)  # m = [1, 1, 2], w = [2/3, 2/3, 1/2]
    assert np.allclose(e, [2 / 3, 2 / 3 + 4 / 3, 1.0])
    assert np.allclose(EB.eb(np.zeros(3), mu, 0.5), mu * 1 / (1 + 0.5 * mu))  # no record: the SPF, shrunk, same order
    assert np.allclose(EB.eb(y, mu, 1e9), y, atol=1e-6)  # an SPF that explains nothing: the counts


def test_spf_fit_recovers_parameters():
    rng = np.random.default_rng(1)
    cities = []
    for c in (-2.0, -1.0):
        g, x = rng.integers(0, 3, 3000), rng.lognormal(0, 0.8, 3000)
        x = EB.scaled(x)
        mu = np.exp(c + np.array([0, 1.5, 2.5])[g]) * x ** 0.6
        cities.append((rng.poisson(mu * rng.gamma(1 / 2.0, 2.0, 3000)), g, x))
    s = EB.fit_spf(cities)
    assert s["converged"] and np.allclose(s["a"][1:], [1.5, 2.5], atol=0.35)
    assert abs(s["b"] - 0.6) < 0.12 and abs(s["alpha"] - 2.0) < 0.5


def test_plans_and_curve():
    y = np.array([[2, 0, 0, 0, 0], [0, 1, 0, 0, 0], [2, 0, 0, 1, 0]])
    mu, x = np.array([1.0, 5.0, 9.0, 1.0, 1.0]), np.array([1.0, 1.0, 1.0, 1.0, 9.0])
    P = EB.plans(y, mu, x, 1.0, 2)
    assert P.shape == (7, 5) and (P.sum(1) == 2).all()
    assert P[0].tolist() == LT.top(y[0], x, 2).tolist() and P[0, 4]   # raw fills up with the busiest crosswalk
    assert P[-1].tolist() == [False, True, True, False, False]
    c = EB.curve(y, mu, x, 1.0, 2, sizes=(1,), reps=20)[0]
    assert all(0 <= c[n][1] <= c[n][0] <= c[n][2] <= 1 for n in ("raw", "eb", "spf"))
