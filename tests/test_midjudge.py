"""Behaviour.mid_judge (pedestrians who judge a gap by distance) and avlab.midjudge."""
import jax
import jax.numpy as jnp
import numpy as np

from avlab import midjudge as M
from tests.test_foggap import _eq, _run
from xnet import sim as X


def test_default_off_is_identical():
    assert X.Behaviour().mid_judge == 0.0
    assert _eq(_run(), _run(mid_judge=1.0, mid_vref=3.0))      # nobody crosses mid-block: never read
    by_time = _run(mid_rate=600.0)
    assert _eq(by_time, _run(mid_rate=600.0, mid_vref=3.0))    # by time: the assumed speed is never read
    assert not _eq(by_time, _run(mid_rate=600.0, mid_judge=1.0))


def test_gap_rule():
    """The nearest car behind a pedestrian who has just stepped out: every distance judge (margin 20 s) had 1 + vref * 20 m free,
    a time judge had 1 + v * 20 m, which for a slow car is much less."""
    from examples import _common as C
    from xnet import network as NW
    net, _, _ = NW.build("oakland")
    J, nh, L = X.to_jnp(net), jnp.asarray(net["nh"]), len(net["link_len"])

    def nearest(judge):
        b = jax.tree.map(lambda x: jnp.asarray(x, jnp.float32), C.calibrated(mid_rate=3000.0, mid_margin=18.0, mid_judge=judge, mid_vref=4.0))

        def body(s, _):
            o, d = X.step(s, J, b, nh, diag=True)
            link = jnp.where(s.trk < 2 * L, s.trk // 2, 0)
            gap = o.mid[0][link] - s.s
            near = s.alive & (s.trk < 2 * L) & d["mid_start"][link] & (gap > 0)
            return o, (jnp.where(near, gap, 1e9).min(), d["mid_start"].sum())
        st = jax.vmap(X.reset, in_axes=(0, None, None))(jax.random.split(jax.random.PRNGKey(5), 2), J, 512)
        g, n = jax.jit(jax.vmap(lambda s: jax.lax.scan(body, s, None, length=300)[1]))(st)
        return float(g.min()), int(n.sum())
    # crossing time >= 2.77 s, so the gap is at least 2.77 + 18 - 2 = 18.7 s and the distance at least 1 + 4 * 18.7 = 76 m
    (g_dist, n_dist), (g_time, n_time) = nearest(1.0), nearest(0.0)
    assert n_dist > 100 and n_time > 100
    assert g_dist > 75.0 and g_time < 40.0


def test_ratio_of_ratios_and_analyse():
    r = M.ratio_of_ratios([100, 80, 200, 80], [1000, 1000, 1000, 1000])
    assert abs(r["RRR"] - 0.5) < 1e-12 and abs(r["se_log"] - (1 / 100 + 1 / 80 + 1 / 200 + 1 / 80) ** 0.5) < 1e-12
    assert r["lo"] < 0.5 < r["hi"] and r["p"] < 0.05
    assert np.isfinite(M.ratio_of_ratios([10, 5, 9, 0], [100] * 4)["RRR"])
    rng = np.random.default_rng(0)                              # no interaction: false alarms near 5 %
    ps = [M.ratio_of_ratios(rng.poisson([170, 124, 170, 124]), [1] * 4)["p"] for _ in range(2000)]
    assert 0.03 < np.mean(np.array(ps) < 0.05) < 0.07
    rows = {a: {"strikes": k, "crossings": 50000} for a, k in zip(M.ARMS, (170, 124, 300, 100))}
    t = M.analyse(rows)
    assert t["H1_met"] and t["S1_met"] and t["S2_met"]
    rows["dist_posted"]["strikes"] = 171
    assert not M.analyse(rows)["S2_met"]
