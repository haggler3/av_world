"""Behaviour.sight_gap (fog hides arriving cross traffic at gap acceptance) and avlab.foggap."""
import jax
import jax.numpy as jnp
import numpy as np

from avlab import foggap as G
from xnet import sim as X


def _run(seed=0, steps=600, **kw):
    from examples import _common as C
    from xnet import network as NW
    net, _, _ = NW.build("oakland")
    J, nh = X.to_jnp(net), jnp.asarray(net["nh"])
    b = jax.tree.map(lambda x: jnp.asarray(x, jnp.float32), C.calibrated(**kw))
    st = X.reset(jax.random.PRNGKey(seed), J, 512)
    st = jax.jit(lambda s: jax.lax.scan(lambda q, _: (X.step(q, J, b, nh), None), s, None, length=steps)[0])(st)
    return np.asarray(st.m), np.asarray(st.s), np.asarray(st.v)


def _eq(a, b):
    return all(np.array_equal(x, y) for x, y in zip(a, b))


def test_default_off_and_inert_without_fog():
    assert X.Behaviour().sight_gap == 0.0
    assert _eq(_run(), _run(sight_gap=1.0))                     # no fog: the flag is never read
    fog = _run(sight=30.0)
    assert _eq(fog, _run(sight=30.0, sight_gap=0.0))
    assert not _eq(fog, _run(sight=30.0, sight_gap=1.0))       # on: some drivers accept gaps they could not see


def test_isd_and_hidden_share():
    assert abs(G.isd(36.0) - 75.0) < 1e-9                      # 10 m/s x 7.5 s
    assert G.hidden_share(100.0, 36.0, 4.5) == 0.0             # sight beyond the critical gap: nothing hidden
    assert abs(G.hidden_share(30.0, 36.0, 4.5) - (1 - 30 / 45)) < 1e-12
    assert G.hidden_share(0.0, 50.0, 4.0) == 1.0


def test_analyse():
    rows = {"clear": {"junction": 5, "crashes": 20, "veh_h": 1000.0}, "fog": {"junction": 5, "crashes": 40, "veh_h": 1000.0},
            "fog+gap": {"junction": 40, "crashes": 80, "veh_h": 1000.0}}
    an = G.analyse(rows)
    assert an["H1_met"] and abs(an["H1_junction_gap_vs_fog"]["RR"] - 8.0) < 1e-12
    assert an["S1_all_gap_vs_fog"]["holm_reject"] and not an["S2_junction_fog_vs_clear"]["holm_reject"]
