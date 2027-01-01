"""Behaviour.clear_plan (streets cleared of parked cars, J["link_clear"]) and avlab.clearkerb."""
import jax
import jax.numpy as jnp
import numpy as np

from avlab import clearkerb as K
from tests.test_foggap import _eq
from xnet import network as NW
from xnet import sim as X


def _runs(plans, clear, hides, steps=600, seed=0):
    """Final (m, s, v) of one copy per plan, same key, with J["link_clear"] = clear (None: no key)."""
    from examples import _common as C
    net, _, _ = NW.build("oakland")
    J, nh = X.to_jnp(net), jnp.asarray(net["nh"])
    if clear is not None:
        J["link_clear"] = jnp.asarray(clear)
    B = jax.tree.map(lambda *x: jnp.asarray(x, jnp.float32), *[C.calibrated(mid_rate=600.0, mid_hide=h, clear_plan=p) for p, h in zip(plans, hides)])
    st = X.reset(jax.random.PRNGKey(seed), J, 512)
    st = jax.tree.map(lambda x: jnp.broadcast_to(x, (len(plans),) + x.shape), st)
    f = jax.vmap(lambda s, b: X.step(s, J, b, nh))
    st = jax.jit(lambda s: jax.lax.scan(lambda q, _: (f(q, B), None), s, None, length=steps)[0])(st)
    return [tuple(np.asarray(x[i]) for x in (st.m, st.s, st.v)) for i in range(len(plans))]


def test_plans_all_none_some():
    assert X.Behaviour().clear_plan == 0.0
    L = len(NW.build("oakland")[0]["link_len"])
    clear = np.stack([np.ones(L, bool), np.zeros(L, bool), np.arange(L) % 2 == 0])
    parked, every, none, half, open_, open_plan = _runs([0, 1, 2, 3, 0, 3], clear, [10.0, 10.0, 10.0, 10.0, 0.0, 0.0])
    assert _eq(parked, none)                         # no plan and an empty plan: parked cars everywhere
    assert _eq(every, open_) and _eq(open_, open_plan)   # every street cleared = an open kerb, where a plan is never read
    assert not _eq(half, parked) and not _eq(half, open_)
    base, = _runs([1], None, [10.0])
    assert _eq(base, parked)                         # no J["link_clear"]: the field is never read


def test_planner():
    net = {"link_len": np.array([50.0, 100.0, 100.0, 200.0, 100.0])}
    assert K.fill(net, [3, 1, 2], 250.0).tolist() == [False, False, False, True, False]
    assert K.fill(net, [1, 3, 2], 250.0).tolist() == [False, True, True, False, False]        # 200 m no longer fits, 100 m does
    link = {"veh_m": [9e9, 100.0, 300.0, 400.0, 200.0], "v3": [9e9, 9e3, 1e3, 2e3, 1e3], "strikes": [9, 0, 0, 4, 1], "strikes_1": [5, 1, 0, 0, 1]}
    assert K.scores(net, link)["flow"][1:].tolist() == [1.0, 3.0, 2.0, 2.0]
    p = K.make_plans(net, link, share=0.4, draws=2)                                           # 200 of 500 m; link 0 is too short to cross
    assert np.nonzero(p["flow"])[0].tolist() == [2, 4] and np.nonzero(p["energy"])[0].tolist() == [1, 2]
    assert np.nonzero(p["record"])[0].tolist() == [3]
    assert np.nonzero(p["short"])[0].tolist() == [1, 4]
    assert all(not m[0] and np.asarray(net["link_len"])[m].sum() <= 200.0 for m in p.values()) and len(p) == 6


def test_analyse():
    rows = {a: {"strikes": k, "crossings": 40000, "strikes_per_link": [k // 2, k - k // 2]} for a, k in zip(K.ARMS, (450, 420, 330, 300, 310, 100))}
    tr = {"link": {"strikes": [30, 10]}, "plans": {"flow": [0]}}
    t = K.analyse(rows, tr)
    assert t["H1_met"] and abs(t["H1_flow_vs_random"]["RR"] - 300 / 420) < 1e-12
    assert t["S1_flow_vs_parked"]["holm_reject"] and not t["S2_flow_vs_short"]["holm_reject"]
    assert t["held"]["flow"] == {"train": 0.75, "fresh": 0.5}
