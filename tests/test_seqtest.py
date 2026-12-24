"""avlab.seqtest: the sequential test of two crash rates."""
import json
import os

import numpy as np
import pytest

from avlab import seqtest as SQ


def test_e_value_matches_the_definition():
    t = SQ.RateTest().update(3, 900.0, 9, 880.0).update(1, 500.0, 4, 700.0)

    def lik(r):
        q, s = r * 900 / (r * 900 + 880), r * 500 / (r * 500 + 700)
        return q ** 3 * (1 - q) ** 9 * s * (1 - s) ** 4
    mix = sum(w * lik(np.exp(g)) for g, w in zip(SQ.GRID, SQ.W))
    assert abs(t.e - mix / lik(1.0)) < 1e-9 * t.e
    lo, hi = t.interval()
    for r in (lo, hi):  # the ends of the interval are the ratios with e = 20
        assert abs(mix / lik(r) - 20) < 0.5
    assert lo < t.ratio < hi


def test_expected_e_value_is_one_without_a_difference():
    from scipy import stats
    n = 12  # the definition of an e-value, by summing over every outcome of one look
    e = SQ.e_paths(np.arange(n + 1)[:, None], (n - np.arange(n + 1))[:, None], 0.3)[:, 0]
    assert abs((stats.binom.pmf(np.arange(n + 1), n, 0.3) * e).sum() - 1) < 1e-9


def test_paths_agree_with_the_class():
    rng = np.random.default_rng(0)
    a, b, ta, tb = rng.poisson(5, 8), rng.poisson(9, 8), rng.uniform(90, 110, 8), rng.uniform(90, 110, 8)
    r = SQ.replay(np.stack([a, ta, b, tb], 1))
    assert np.allclose(SQ.e_paths(a, b, ta / (ta + tb)), [x["e"] for x in r])
    assert r[-1]["k"] == [a.sum(), b.sum()]


def test_false_alarms_and_power():
    null = SQ.operating(1.0, 100, 10, reps=3000)
    assert null["sequential"] <= 0.05 and null["peeking"] > 0.10 and null["fixed"] < 0.07
    alt = SQ.operating(0.5, 150, 10, reps=1000)
    assert alt["sequential"] > 0.95 and alt["exposure_used"] < 0.6


def test_interval_covers_the_truth_at_every_look():
    rng, miss = np.random.default_rng(3), 0
    for _ in range(150):
        r = SQ.replay(np.stack([rng.poisson(6, 8), np.ones(8), rng.poisson(10, 8), np.ones(8)], 1))
        miss += any(not x["lo"] <= 0.6 <= x["hi"] for x in r)
    assert miss / 150 <= 0.08


def test_verdicts():
    assert SQ.RateTest().verdict() == "undecided"
    assert SQ.RateTest().update(10, 1.0, 60, 1.0).verdict() == "lower"
    assert SQ.RateTest().update(60, 1.0, 10, 1.0).verdict() == "higher"
    assert SQ.RateTest(target=0.5).update(300, 1.0, 300, 1.0).verdict() == "weaker than planned"
    assert SQ.RateTest().update(0, 1.0, 0, 1.0).e == pytest.approx(1.0)
    with pytest.raises(ValueError):
        SQ.RateTest().update(1, 0.0, 1, 1.0)


def test_compare_runs_and_counts():
    with pytest.raises(ValueError, match="unknown outcome"):
        SQ.compare({}, {}, outcome="pedestrians")
    r = SQ.compare({"sight_ped": 15.0}, {"sight_ped": 0.0}, copies=2, seconds=40.0, look_s=20.0, warm_s=20.0, stop=False, verbose=False)
    assert r["k"].shape == r["km"].shape == (2, 2, 2) and (r["km"] > 0).all()
    assert (r["rows"]["role"] == 4).sum() == r["k"].sum()  # the crash log and the counters agree


@pytest.mark.skipif(not os.path.exists(SQ.OUT), reason="no saved experiment")
def test_saved_experiment_reproduces():
    d = json.load(open(SQ.OUT))
    t = json.loads(json.dumps(SQ.analyse(d["k"], d["km"])))
    assert t["H1"] == d["tests"]["H1"] and t["S1"] == d["tests"]["S1"] and t["same_city"] == d["tests"]["same_city"]
