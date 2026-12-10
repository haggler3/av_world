"""Fog banks (`J["link_fog"]` with `Behaviour.sight`): inert without fog, a full mask equals uniform fog, an empty mask
equals clear weather, a partial mask changes driving, and the inside / outside split of crashes and exposure."""
import jax
import jax.numpy as jnp
import numpy as np

from avlab import fogbank as FB
from xnet import sim as X


def _run(mask=None, seed=0, steps=150, **kw):
    from examples import _common as C
    from xnet import network as NW
    net, _, _ = NW.build("oakland")
    J, nh = X.to_jnp(net), jnp.asarray(net["nh"])
    if mask is not None:
        J["link_fog"] = jnp.asarray(mask(net) if callable(mask) else mask)
    b = jax.tree.map(lambda x: jnp.asarray(x, jnp.float32), C.calibrated(**kw))
    st = X.reset(jax.random.PRNGKey(seed), J, 512)
    st = jax.jit(lambda s: jax.lax.scan(lambda q, _: (X.step(q, J, b, nh), None), s, None, length=steps)[0])(st)
    return np.asarray(st.m), np.asarray(st.s)


def test_mask_without_fog_is_inert():
    m0, s0 = _run()
    m1, s1 = _run(mask=lambda n: X.patch_links(n, 0.5, seed=0))
    assert np.array_equal(m0, m1) and np.array_equal(s0, s1)


def test_full_and_empty_masks():
    mu, su = _run(sight=25.0, fog_adapt=0.5)
    mf, sf = _run(mask=lambda n: np.ones(len(n["link_len"]), bool), sight=25.0, fog_adapt=0.5)
    assert np.array_equal(mu, mf) and np.array_equal(su, sf)  # every link fogged = uniform fog
    m0, s0 = _run()
    me, se = _run(mask=lambda n: np.zeros(len(n["link_len"]), bool), sight=25.0, fog_adapt=0.5)
    assert np.array_equal(m0, me) and np.array_equal(s0, se)  # no link fogged = clear weather


def test_partial_mask_changes_driving():
    _, su = _run(sight=25.0)
    _, sp = _run(mask=lambda n: X.patch_links(n, 0.5, seed=0), sight=25.0)
    _, s0 = _run()
    assert not np.array_equal(su, sp) and not np.array_equal(s0, sp)


def test_split_counts():
    mask = np.array([True, False, True])
    expo = np.array([[3600, 7200, 0], [0, 3600, 3600], [3600, 0, 0]], float)  # 3 copies x 3 links, vehicle-seconds
    arms = np.array(["clear", "bank", "bank"])
    c = FB.split_counts([0, 1, 2, 2], [0, 1, 1, 2], expo, mask, arms)
    assert c["clear"] == {"F": (1, 1.0), "C": (0, 2.0)}
    assert c["bank"] == {"F": (2, 2.0), "C": (1, 1.0)}
    an = FB.analyse(c | {"clear": {"F": (10, 1.0), "C": (10, 1.0)}, "bank": {"F": (30, 1.0), "C": (10, 1.0)}})
    assert abs(an["H1_fogged_links"]["rr"] - 3.0) < 1e-12 and an["H1_fogged_links"]["success"]
    assert abs(an["S1_spill_clear_links"]["rr"] - 1.0) < 1e-12 and not an["S1_spill_clear_links"]["holm_reject"]
