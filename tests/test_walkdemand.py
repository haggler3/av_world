"""Behaviour.walk_plan (more people cross on some streets, J["link_walk"]) and avlab.walkdemand."""
import jax
import jax.numpy as jnp
import numpy as np

from avlab import clearkerb as K
from avlab import walkdemand as W
from tests.test_foggap import _eq
from xnet import network as NW
from xnet import sim as X


def _runs(plans, walk, rates, steps=600, seed=0):
    """Per copy: final (m, s, v) and the crossings started on each link [L]; same key everywhere."""
    from examples import _common as C
    net, _, _ = NW.build("oakland")
    J, nh = X.to_jnp(net), jnp.asarray(net["nh"])
    if walk is not None:
        J["link_walk"] = jnp.asarray(walk, jnp.float32)
    B = jax.tree.map(lambda *x: jnp.asarray(x, jnp.float32), *[C.calibrated(mid_rate=r, walk_plan=p) for p, r in zip(plans, rates)])
    st = X.reset(jax.random.PRNGKey(seed), J, 512)
    st = jax.tree.map(lambda x: jnp.broadcast_to(x, (len(plans),) + x.shape), st)

    def one(c, _):
        s, n = c
        o, d = jax.vmap(lambda a, b: X.step(a, J, b, nh, diag=True))(s, B)
        return (o, n + d["mid_start"]), None
    (st, n), _ = jax.jit(lambda s: jax.lax.scan(one, (s, jnp.zeros((len(plans), len(net["link_len"])), jnp.int32)), None, length=steps))(st)
    return [(tuple(np.asarray(x[i]) for x in (st.m, st.s, st.v)), np.asarray(n[i])) for i in range(len(plans))]


def test_even_zero_some():
    assert X.Behaviour().walk_plan == 0.0
    L = len(NW.build("oakland")[0]["link_len"])
    half = np.arange(L) % 2 == 0
    even, ones, zeros, some, off, off_plan = _runs([0, 1, 2, 3, 0, 3], [np.ones(L), np.zeros(L), 2.0 * half], [600.0] * 4 + [0.0] * 2)
    assert _eq(even[0], ones[0])                      # no plan and weights of 1: the same rate on every metre
    assert even[1].sum() > 50 and zeros[1].sum() == 0 and _eq(zeros[0], off[0])   # weight 0: nobody crosses
    assert some[1][~half].sum() == 0 and some[1][half].sum() > 1.5 * even[1][half].sum()
    assert _eq(off[0], off_plan[0])                   # mid_rate 0: a plan is never read
    base, = _runs([1], None, [600.0])
    assert _eq(base[0], even[0])                      # no J["link_walk"]: the field is never read


def test_density_and_weights():
    lines = [np.array([[0.0, 0.0], [100.0, 0.0]]), np.array([[0.0, 120.0], [100.0, 120.0]]), np.array([[0.0, 900.0], [100.0, 900.0]])]
    d = W.density(lines, [[50.0, 0.0], [50.0, 50.0]], reach=50.0, cut=60.0)
    assert np.allclose(d, [1 + np.exp(-1), 0.0, 0.0])     # the second line is 70 m from the nearer shop, beyond the cut
    ln, ok = np.array([100.0, 300.0, 50.0]), np.array([True, True, False])
    w = W.weights(ln, [2.0, 0.0, 9.0], ok, share=0.5)
    assert np.allclose(w[:2], [2.5, 0.5]) and np.isclose((ln * w)[ok].sum(), ln[ok].sum())
    assert np.allclose(W.weights(ln, [2.0, 0.0, 9.0], ok, share=0.0), 1.0)


def test_oakland_shops():
    w = W.oakland_weights()
    net = NW.build("oakland")[0]
    ln, ok = np.asarray(net["link_len"], float), K.eligible(net)
    assert len(W.load_shops()) > 300 and np.isclose((ln * w)[ok].sum(), ln[ok].sum()) and w[ok].min() >= 0.5 and w[ok].max() > 5


def test_plans_and_analysis():
    net = {"link_len": np.array([50.0, 100.0, 100.0, 100.0, 100.0])}
    p = W.make_plans(net, [9e9, 400.0, 300.0, 200.0, 100.0], np.array([9.0, 0.5, 1.0, 1.2, 3.0]), share=0.25, draws=2)
    assert [np.nonzero(p[n])[0].tolist() for n in ("flow", "walk")] == [[1], [4]]
    assert np.nonzero(p["both"])[0].tolist() == [2]      # q w = 2.0, 3.0, 2.4, 3.0: a tie goes to the lower index
    assert len(p) == 5 and all(m.sum() == 1 and not m[0] for m in p.values())
    rows = {a: {"strikes": k, "crossings": 40000, "strikes_per_link": [k // 2, k - k // 2]} for a, k in zip(W.ARMS, (600, 560, 450, 440, 340))}
    t = W.analyse(rows, {"link": {"strikes": [30, 10]}, "plans": {"flow": [0]}})
    assert t["H1_met"] and np.isclose(t["H1_both_vs_flow"]["RR"], 340 / 450)
    assert t["S1_flow_vs_random"]["holm_reject"] and t["S2_walk_vs_random"]["holm_reject"] and t["walk_vs_flow"]["p"] > 0.05
