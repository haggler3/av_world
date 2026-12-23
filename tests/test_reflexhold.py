"""avlab.reflexhold: hold 0 equals avlab.reflexfault; a held track coasts through a burst and expires."""
import jax
import jax.numpy as jnp
import numpy as np

from avlab import reflexfault as RX
from avlab import reflexhold as RH


def _obs(n, gap=20.0, v=10.0, vl=8.0, has=1.0):
    o = jnp.zeros((n, 28))
    return o.at[:, 0].set(v / 15).at[:, 8].set(has).at[:, 9].set(gap / 50 if has else 3.0).at[:, 10].set(vl / 15 * has)


GAPS = [30.0] * 10 + [6.0] * 15          # a cut-in to 6 m at step 10


def test_hold_zero_equals_reflexfault():
    kw = dict(delay_s=1.0, p_miss=0.3, burst_s=0.6, sigma=0.1)
    a, b = RH.Hold(**kw), RX.Fault(**kw)
    ma, mb = RH.init_mem_for(a)(64), RX.init_mem_for(b)(64)
    for t, g in enumerate(GAPS):
        oa, ma = RH.perceive(_obs(64, gap=g), jax.random.PRNGKey(t), ma, a)
        ob, mb = RX.perceive(_obs(64, gap=g), jax.random.PRNGKey(t), mb, b)
        assert np.array_equal(np.asarray(oa), np.asarray(ob))


def _scripted(hold_s, blind=range(12, 17)):
    """One reading at step 10-11, then the reflex is blind for steps 12-16 (1.0 s) and works again."""
    on, off = RH.Hold(delay_s=2.0, hold_s=hold_s), RH.Hold(delay_s=2.0, hold_s=hold_s, p_miss=0.999, burst_s=1e6)
    mem, gaps = RH.init_mem_for(on)(1), []
    for t, g in enumerate(GAPS):
        m = off if t in blind else on
        if t in blind:
            mem = mem._replace(miss=jnp.ones(1, bool))
        o, mem = RH.perceive(_obs(1, gap=g), jax.random.PRNGKey(t), mem, m)
        gaps.append(50 * float(o[0, 9]) if o[0, 8] > 0.5 else None)
    return gaps


def test_hold_bridges_a_burst_and_coasts():
    no, yes = _scripted(0.0), _scripted(1.0)
    assert np.isclose(no[11], 6.0) and np.isclose(yes[11], 6.0)
    # without a hold the delayed view (still showing the old 30 m leader) comes back during the burst
    assert all(no[t] > 20 for t in range(12, 17))
    # with a hold the track coasts at constant velocity: closing 2 m/s -> 0.4 m per step
    assert np.allclose(yes[12:17], [6.0 - 0.4 * i for i in range(1, 6)], atol=1e-4)
    assert np.isclose(yes[17], 6.0)


def test_hold_expires():
    yes = _scripted(0.6)          # 3 steps of coasting, then back to the delayed view
    assert np.allclose(yes[12:15], [5.6, 5.2, 4.8], atol=1e-4)
    assert yes[15] > 20
