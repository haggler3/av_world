"""avlab.falsify: scenario decoding, the reference driver, and the search loop (fast)."""
import jax
import jax.numpy as jnp
import numpy as np

from avlab import falsify as F
from avlab import reflex as RF

CLEAN = RF.Reflex(delay_s=0.0, range_m=0.0)


def test_decode_bounds():
    p = F.decode(jnp.asarray([[0.0] * 7, [1.0] * 7]))
    for i, k in enumerate(F.NAMES):
        assert np.allclose(np.asarray(p[k]), [F.LO[i], F.HI[i]])


def test_quiet_scenario_is_safe():
    # no leader braking, cut-in far ahead and faster: nobody comes close
    th = jnp.asarray([[0.5, 1.0, 0.0, 0.5, 1.0, 1.0, 0.5]])
    r = F.simulate(th, RF.Reflex())
    assert not bool(r["hit"][0]) and bool(r["avoidable"][0]) and float(r["min_gap"][0]) > 5


def test_reference_cannot_avoid_a_close_slow_cut_in():
    # a car 3 m ahead and 8 m/s slower: the 0.75 s reference hits, so the scenario is unavoidable (score 50)
    th = jnp.asarray([[1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0]])
    r = F.simulate(th, CLEAN)
    assert not bool(r["avoidable"][0]) and float(r["score"][0]) == F.UNAVOIDABLE


def test_clean_av_has_no_avoidable_failures_and_delay_does():
    th = jax.random.uniform(jax.random.PRNGKey(0), (512, 7))
    assert int(F._sim(CLEAN)(th)["fail"].sum()) == 0
    assert int(F._sim(RF.Reflex(range_m=0.0))(th)["fail"].sum()) > 0


def test_cem_shapes_and_holm():
    th, sc, f, (mu, sd) = F.cem(jax.random.PRNGKey(3), None, n=32, G=2)
    assert th.shape == (64, 7) and sc.shape == (64,) and f.dtype == bool and mu.shape == (7,) and (sd >= 0.02).all()
    assert np.allclose(F.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    assert F.distinct(np.zeros((5, 7))) == 1


def test_smooth_score_orders_and_has_no_plateau():
    s = F.smooth_score(jnp.asarray([-2.0, 3.0, -1.0, -1.0]), jnp.asarray([4.0, 4.0, -3.0, -9.0]))
    s = np.asarray(s)
    assert s[0] < s[1] < 0 + 20 and s[0] < 0          # a failure scores below a safe avoidable run
    assert s[2] != s[3] and s[2] < s[3]               # unavoidable runs are ranked, not tied; shallower is closer to avoidable
    assert s[1] < s[2]                                # any avoidable run ranks ahead of an unavoidable one


def test_cem_restarts_shapes_and_budget():
    th, sc, f, ridx = F.cem_restarts(jax.random.PRNGKey(1), None, n=16, R=3, G=2)
    assert th.shape == (96, 7) and sc.shape == (96,) and f.shape == (96,) and set(ridx) == {0, 1, 2}
