"""Behaviour.lit_plan (street lights at crosswalks) and avlab.lights."""
import jax
import jax.numpy as jnp
import numpy as np

from avlab import lights as LT
from xnet import network as NW
from xnet import sim as X


def _runs(plans, lit, sights, seed=0, steps=600):
    """Final (m, s, v) of one copy per plan, same key, with J["leg_lit"] = lit (None: no key)."""
    from examples import _common as C
    net, _, _ = NW.build("oakland")
    J, nh = X.to_jnp(net), jnp.asarray(net["nh"])
    if lit is not None:
        J["leg_lit"] = jnp.asarray(lit)
    B = jax.tree.map(lambda *x: jnp.asarray(x, jnp.float32), *[C.calibrated(sight_ped=s, lit_plan=p) for p, s in zip(plans, sights)])
    st = X.reset(jax.random.PRNGKey(seed), J, 512)
    st = jax.tree.map(lambda x: jnp.broadcast_to(x, (len(plans),) + x.shape), st)
    f = jax.vmap(lambda s, b: X.step(s, J, b, nh))
    st = jax.jit(lambda s: jax.lax.scan(lambda q, _: (f(q, B), None), s, None, length=steps)[0])(st)
    return [tuple(np.asarray(x[i]) for x in (st.m, st.s, st.v)) for i in range(len(plans))]


def _eq(a, b):
    return all(np.array_equal(x, y) for x, y in zip(a, b))


def test_lights_off_all_and_some():
    assert X.Behaviour().lit_plan == 0.0
    G = len(NW.build("oakland")[0]["leg_node"])
    lit = np.stack([np.ones(G, bool), np.zeros(G, bool)])
    dark, all_lit, none_lit, day, day_lit = _runs([0, 1, 2, 0, 1], lit, [15.0, 15.0, 15.0, 0.0, 0.0])
    assert _eq(dark, none_lit)       # plan 0 and an empty plan are the dark city
    assert _eq(all_lit, day)         # every crosswalk lit = daylight
    assert _eq(day, day_lit)         # by day the lights are never read
    assert not _eq(dark, day)
    base, = _runs([1], None, [15.0])
    assert _eq(base, dark)           # no J["leg_lit"]: the field is never read


def test_planner_math():
    net = {"link_len": np.array([10.0, 20.0]), "link_v": np.array([10.0, 10.0]), "link_leg_in": np.array([0, -1]),
           "link_leg_out": np.array([-1, 2]), "mov_out": np.array([1, 0]), "leg_node": np.zeros(3)}
    assert LT.leg_of_track(net, [0, 1, 2, 4, 5]).tolist() == [0, 0, -1, 2, -1]
    rows = {"role": np.array([4, 4, 1, 4]), "trk": np.array([0, 4, 0, 2])}
    assert LT.strikes_per_leg(net, rows).tolist() == [1, 0, 1]
    assert LT.traffic_per_leg(net, [2.0, 4.0]).tolist() == [2.0, 0.0, 2.0]
    assert LT.top([1, 3, 1, 0], [0, 0, 5, 9], 2).tolist() == [False, True, True, False]
    P = LT.make_plans(np.arange(10), np.arange(10)[::-1], 3, draws=2)
    assert P.shape == (4, 10) and (P.sum(1) == 3).all()
    assert np.nonzero(P[0])[0].tolist() == [7, 8, 9] and np.nonzero(P[1])[0].tolist() == [0, 1, 2]


def test_analyse():
    def row(k, legs):
        return {"strikes": k, "veh_km": 1000.0, "strikes_per_leg": legs}
    rows = {"dark": row(200, [100, 100]), "crash": row(60, [0, 60]), "traffic": row(80, [0, 80]), "random": row(150, [50, 100])}
    an = LT.analyse(rows, {"strikes": [3, 1], "plans": {"crash": [0]}})
    assert abs(an["H1_crash_vs_random"]["RR"] - 0.4) < 1e-12 and an["H1_met"]
    assert an["shrinkage"]["crash"] == {"train_share": 0.75, "test_share": 0.5}


def test_rule_score():
    # link 0 (free, 10 m/s) ends at crosswalk 0 and feeds link 2 straight across crosswalk 1; link 1 has a stop sign
    net = {"link_leg_in": np.array([0, 2, -1]), "link_leg_out": np.array([-1, -1, 1]), "link_axis": np.array([-1, -1, -1]),
           "link_stop": np.array([0, 1, 0]), "link_v": np.array([10.0, 12.0, 8.0]), "mov_in": np.array([0, 1]), "mov_out": np.array([2, 2]),
           "mov_turn": np.array([1, 1]), "leg_node": np.zeros(3), "leg_rate": np.array([1.0, 0.5, 1.0])}
    assert LT.free_speed(net).tolist() == [10.0, 10.0, 0.0]
    assert LT.rule_score(net, [2.0, 2.0, 9.0]).tolist() == [200.0, 100.0, 0.0]
    out = LT.sites(net | {"leg_axis": np.array([-1, -1, 0])}, [3, 2, 1], [0])
    assert out["free_slower"] == {"crosswalks": 2, "strikes": 5} and out["signal"] == {"crosswalks": 1, "strikes": 1}
    assert out["free_slower_in_rule"]["strikes"] == 3 and out["free_fast"]["crosswalks"] == 0 and out["other"]["crosswalks"] == 0
