"""Who hits whom (2026-12-18): crash-log rows carry the other party of a rear-end crash, and the pair tests."""
import jax
import jax.numpy as jnp
import numpy as np

from avlab import crashlog as CL
from avlab import whohit as W
from xnet import network as NW
from xnet import sim as X


def test_other_party_is_the_leader_and_log_stays_passive():
    net, geo, _ = NW.build("oakland")
    J, nh = X.to_jnp(net), jnp.asarray(net["nh"])
    from avrl import ladder as LD
    behs = [X.Behaviour(**(dict(LD.knobs()) | dict(sight=20.0, p_av=0.5)))] * 4
    B = jax.tree.map(lambda *x: jnp.asarray(x, jnp.float32), *behs)
    st0 = jax.vmap(X.reset, in_axes=(0, None, None))(jax.random.split(jax.random.PRNGKey(3), 4), J, 1024)
    lg = CL.Logger(J, nh, B, cap=256, chunk_s=60.0)
    st1, buf = lg.run(st0, 300.0)
    st2 = jax.lax.scan(lambda s, _: (jax.vmap(lambda si, b: X.step(si, J, b, nh))(s, B), None), st0, None,
                       length=int(round(300.0 / X.DT)))[0]
    for a, b in zip(jax.tree.leaves(st1), jax.tree.leaves(st2)):
        assert np.array_equal(np.asarray(a), np.asarray(b))
    rows = CL.table(buf)
    rear = rows["role"] == 1
    assert rear.sum() > 0
    assert (rows["other"][rear] >= 0).all() and (rows["other"][rear] != rows["slot"][rear]).all()
    named = np.isin(rows["role"], (1, 2, 3))  # rear-end, junction and lane-change rows name the other party (2026-12-19)
    assert (rows["other"][~named] == -1).all() and (rows["other_v"][~named] == -1).all()
    n = W.pair_counts(rows)
    assert n.sum() == rear.sum()


def test_pair_counts_and_share_test():
    rows = {"role": np.array([1, 1, 1, 2, 1]), "other": np.array([5, 7, 9, -1, 3]), "t": np.zeros(5),
            "av": np.array([0, 0, 1, 1, 0]), "other_av": np.array([1, 1, 0, -1, 0])}
    n = W.pair_counts(rows)
    assert n.tolist() == [[1, 2], [1, 0]]
    r = W.share_test(15, 5)
    assert abs(r["share"] - 0.75) < 1e-12 and r["lo"] < 0.75 < r["hi"]
    assert abs(r["p"] - 0.04138946533203125) < 1e-9  # 2 * P(X >= 15 | n=20, 1/2)
    assert W.share_test(0, 0)["p"] == 1.0
