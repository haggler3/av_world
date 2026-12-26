"""Behaviour.mid_rate (pedestrians who cross between the junctions) and avlab.midblock."""
import jax
import jax.numpy as jnp
import numpy as np

from avlab import midblock as M
from tests.test_foggap import _eq, _run
from xnet import sim as X


def test_default_off_is_identical():
    assert X.Behaviour().mid_rate == 0.0
    base = _run()
    assert _eq(base, _run(mid_margin=-2.0))                    # off: the margin is never read
    assert _eq(base, _run(mid_rate=-1.0))                      # compiled in, but nobody crosses: the same run


def _crossings(margin, seconds=120):
    from examples import _common as C
    from xnet import network as NW
    net, _, _ = NW.build("oakland")
    J, nh = X.to_jnp(net), jnp.asarray(net["nh"])
    b = jax.tree.map(lambda x: jnp.asarray(x, jnp.float32), C.calibrated(mid_rate=600.0, mid_margin=margin))

    def body(s, _):
        o, d = X.step(s, J, b, nh, diag=True)
        return o, (d["mid_hit"], d["mid_start"], o.mid, d["ped_hit"])
    st = jax.vmap(X.reset, in_axes=(0, None, None))(jax.random.split(jax.random.PRNGKey(3), 2), J, 512)
    run = jax.jit(jax.vmap(lambda s: jax.lax.scan(body, s, None, length=int(seconds / X.DT))[1]))
    return net, [np.asarray(x) for x in run(st)]


def test_crossings_and_strikes():
    net, (hit, start, mid, ped) = _crossings(8.0)              # patient pedestrians
    assert start.sum() > 200 and hit.sum() == 0
    long_ = net["link_len"] >= X.MID["min_len"]
    assert not start[:, :, ~long_].any()
    x, left, full = mid[:, :, 0], mid[:, :, 1], mid[:, :, 2]
    on = left > 0
    share = (x / net["link_len"])[on]
    assert share.min() >= 0.2 - 1e-5 and share.max() <= 0.8 + 1e-5
    assert (left <= full + 1e-6).all()
    assert np.allclose(full[on], np.broadcast_to(net["link_lanes"] * X.MID["lane"] / X.MID["walk"], full.shape)[on])
    _, (hit, start, mid, ped) = _crossings(-9.0)               # everybody steps out one second ahead of a car
    assert hit.sum() > 0 and (ped | ~hit).all()                # every mid-block strike is also counted as a pedestrian strike


def _row(k, cr=10000):
    g = {"strikes": k, "crossings": cr}
    return {"strikes": k, "crossings": cr, "cross_strikes": 0, "veh_km": 100.0, "split": {"slow": g, "fast": g}}


def test_analyse():
    t = M.analyse({"base": _row(150), "limit": _row(75), "aeb": _row(149), "night": _row(150)})
    assert t["H1_met"] and abs(t["H1_limit_vs_base"]["RR"] - 0.5) < 1e-12 and not t["S1_met"]
