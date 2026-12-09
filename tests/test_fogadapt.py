"""Speed adaptation in fog (`Behaviour.fog_adapt`): default off, inert without fog, changes driving with fog, and the v_sd math."""
import jax
import jax.numpy as jnp
import numpy as np

from avlab import fogadapt as FA
from xnet import sim as X


def test_default_off():
    assert X.Behaviour().fog_adapt == 0.0


def _run(seed=0, steps=150, **kw):
    from examples import _common as C
    from xnet import network as NW
    net, _, _ = NW.build("oakland")
    J, nh = X.to_jnp(net), jnp.asarray(net["nh"])
    b = jax.tree.map(lambda x: jnp.asarray(x, jnp.float32), C.calibrated(**kw))
    st = X.reset(jax.random.PRNGKey(seed), J, 512)
    st = jax.jit(lambda s: jax.lax.scan(lambda q, _: (X.step(q, J, b, nh), None), s, None, length=steps)[0])(st)
    return np.asarray(st.m), np.asarray(st.s)


def test_adapt_without_fog_is_inert():
    # fog_adapt is read only when sight > 0: identical to the default
    m0, s0 = _run()
    m1, s1 = _run(fog_adapt=1.0)
    assert np.array_equal(m0, m1) and np.array_equal(s0, s1)


def test_adapt_in_fog_changes_driving():
    m0, s0 = _run(sight=25.0)
    m1, s1 = _run(sight=25.0, fog_adapt=1.0)
    assert not np.array_equal(s0, s1)


def test_v_sd_stops_within_sight():
    for s in (10.0, 40.0, 120.0):
        for b in (1.5, 2.5):
            v = FA.v_sd(s, b)
            assert abs(v * 1.0 + v ** 2 / (2 * b) - s) < 1e-9  # 1 s reaction + braking at b = sight
    assert FA.v_sd(40.0, 1.5) < FA.v_sd(40.0, 2.5) < FA.v_sd(80.0, 2.5)
