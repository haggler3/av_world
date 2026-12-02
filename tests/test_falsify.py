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


def test_cem2_budget_and_smooth_score():
    th, sc, f = F.cem2(jax.random.PRNGKey(4), None, n=16, G=2, R=3)
    assert th.shape == (96, 7) and sc.shape == (96,) and f.dtype == bool
    r = F.simulate(jax.random.uniform(jax.random.PRNGKey(0), (64, 7)))
    s = np.asarray(F.smooth_score(r)); av = np.asarray(r["avoidable"])
    assert (s[av] == np.asarray(r["min_gap"])[av]).all() and (s[~av] >= F.UNAVOIDABLE).all()
