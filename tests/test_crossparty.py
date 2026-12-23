"""Other party of junction and lane-change crashes (2026-12-20): diag outputs, crash-log columns and the pair tests."""
import jax
import jax.numpy as jnp
import numpy as np

from avlab import crashlog as CL
from avlab import crossparty as P
from xnet import network as NW
from xnet import sim as X


def test_junction_rows_name_each_other_and_step_is_unchanged():
    net, geo, _ = NW.build("oakland")
    J, nh = X.to_jnp(net), jnp.asarray(net["nh"])
    from examples import _common as C
    B = jax.tree.map(lambda *x: jnp.asarray(x, jnp.float32), *[C.calibrated(p_av=0.5, sight=20.0, sight_gap=1.0)] * 4)
    st0 = jax.vmap(X.reset, in_axes=(0, None, None))(jax.random.split(jax.random.PRNGKey(5), 4), J, 1024)
    # one step with and without diag gives the same state
    a = jax.vmap(lambda s, b: X.step(s, J, b, nh))(st0, B)
    b, d = jax.vmap(lambda s, b: X.step(s, J, b, nh, diag=True))(st0, B)
    for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b)):
        assert np.array_equal(np.asarray(x), np.asarray(y))
    assert d["in_other"].shape == d["ss_other"].shape == st0.v.shape
    lg = CL.Logger(J, nh, B, cap=256, chunk_s=60.0)
    _, buf = lg.run(st0, 300.0)
    rows = CL.table(buf)
    jn = rows["role"] == 2
    assert jn.sum() > 0
    assert (rows["other"][jn] >= 0).all() and (rows["other"][jn] != rows["slot"][jn]).all()
    key = {(c, round(t * 10), s): o for c, t, s, o in zip(rows["copy"][jn], rows["t"][jn], rows["slot"][jn], rows["other"][jn])}
    assert all(key.get((c, k, o)) == s for (c, k, s), o in key.items())  # each junction row's party points back at it
    assert 2 * len(P.pairs(rows)["a"]) == jn.sum()
    lc = rows["role"] == 3
    assert (rows["other"][lc] >= 0).all()


def test_pair_math():
    rows = {"role": np.array([2, 2, 2, 2, 1]), "other": np.array([4, 3, 9, 7, 2]), "slot": np.array([3, 4, 7, 9, 0]),
            "t": np.zeros(5), "copy": np.zeros(5, int), "av": np.array([0, 1, 0, 0, 1]), "other_av": np.array([1, 0, 0, 0, 0])}
    p = P.pairs(rows)
    assert p["a"].tolist() == [3, 7] and P.type_counts(p).tolist() == [1, 1, 0]
    rr, lo, hi, pv = P.h1(np.array([10, 5, 0]), 50.0, 50.0)  # 5 AV partners vs 20 human partners, equal exposure
    assert abs(rr - 0.25) < 1e-12 and lo < 0.25 < hi and pv < 0.01
    s = P.s2_test(np.array([1, 2, 1]))  # a = (2 + 2) / 8 = 0.5
    assert abs(s["a"] - 0.5) < 1e-12 and abs(s["expected"] - 1.0) < 1e-12
