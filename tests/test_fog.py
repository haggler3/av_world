"""Fog for human drivers (`Behaviour.sight`): default off and bit-identical, hides far objects, and the test math."""
import jax
import jax.numpy as jnp
import numpy as np

from avlab import fog as F
from xnet import sim as X


def test_default_off():
    assert X.Behaviour().sight == 0.0


def _run(sight, seed=0, steps=150):
    from examples import _common as C
    from xnet import network as NW
    net, _, _ = NW.build("oakland")
    J, nh = X.to_jnp(net), jnp.asarray(net["nh"])
    b = jax.tree.map(lambda x: jnp.asarray(x, jnp.float32), C.calibrated(sight=sight))
    st = X.reset(jax.random.PRNGKey(seed), J, 512)
    st = jax.jit(lambda s: jax.lax.scan(lambda q, _: (X.step(q, J, b, nh), None), s, None, length=steps)[0])(st)
    return np.asarray(st.m), np.asarray(st.s)


def test_huge_sight_equals_off():
    # a sight longer than any gap hides nothing: identical to the default
    m0, s0 = _run(0.0)
    m1, s1 = _run(1e7)
    assert np.array_equal(m0, m1) and np.array_equal(s0, s1)


def test_short_sight_changes_driving():
    m0, _ = _run(0.0)
    m1, _ = _run(5.0)
    assert not np.array_equal(m0, m1)


def test_poisson_test_and_holm():
    rr, lo, hi, p = F.poisson_test(30, 100.0, 10, 100.0)
    assert abs(rr - 3.0) < 1e-9 and lo < 3.0 < hi and p < 0.01
    rr, lo, hi, p = F.poisson_test(10, 100.0, 10, 100.0)
    assert abs(rr - 1.0) < 1e-9 and p > 0.9 and lo < 1 < hi
    assert F.holm([0.01, 0.04, 0.5]) == [True, False, False]
    assert F.holm([0.001, 0.02, 0.03]) == [True, True, True]
