"""Behaviour.mid_hide (parked cars hide pedestrians who cross between the junctions) and avlab.midhide."""
import jax
import jax.numpy as jnp
import numpy as np

from avlab import midhide as H
from tests.test_foggap import _eq, _run
from xnet import sim as X


def test_default_off_is_identical():
    assert X.Behaviour().mid_hide == 0.0
    assert _eq(_run(), _run(mid_hide=10.0))                    # nobody crosses mid-block: never read
    base = _run(mid_rate=600.0)
    assert _eq(base, _run(mid_rate=600.0, mid_hide=1e6))       # they see farther than the street is long
    assert _eq(base, _run(mid_rate=600.0, mid_hide=-1.0))      # compiled in, but not asked for
    assert not _eq(base, _run(mid_rate=600.0, mid_hide=10.0))


def test_who_is_waited_for():
    """The nearest coming car when a pedestrian steps out: with an open kerb never within its gap, behind parked cars never within mid_hide
    unless it was slow enough, and sometimes a fast one just beyond mid_hide."""
    from examples import _common as C
    from xnet import network as NW
    net, _, _ = NW.build("oakland")
    J, nh, L = X.to_jnp(net), jnp.asarray(net["nh"]), len(net["link_len"])

    def gaps(hide):
        b = jax.tree.map(lambda x: jnp.asarray(x, jnp.float32), C.calibrated(mid_rate=3000.0, mid_hide=hide))

        def body(s, _):
            o, d = X.step(s, J, b, nh, diag=True)
            link = jnp.where(s.trk < 2 * L, s.trk // 2, 0)
            gap = o.mid[0][link] - s.s
            ok = s.alive & (s.trk < 2 * L) & d["mid_start"][link] & (gap > 0)
            # no median crossing is shorter than one lane, 2.77 s, and the margin is at least -2 s: a gap under 1 + v * 1 s is always refused
            return o, (jnp.where(ok & (gap < 1.0 + s.v), gap, 1e9).min(), d["mid_start"].sum())
        st = jax.vmap(X.reset, in_axes=(0, None, None))(jax.random.split(jax.random.PRNGKey(5), 2), J, 512)
        g, n = jax.jit(jax.vmap(lambda s: jax.lax.scan(body, s, None, length=300)[1]))(st)
        return float(g.min()), int(n.sum())
    (g_open, n_open), (g_hide, n_hide) = gaps(0.0), gaps(5.0)
    assert n_open > 100 and n_hide > 100
    assert g_open == 1e9 and 5.0 < g_hide < 14.0


def test_sight_line():
    c, eye, off = 3.0, 0.5, 1.8
    d = H.sight_line(c, eye, off)
    assert abs((-eye) + (off + eye) * c / d) < 1e-12           # the line from eye to driver crosses the parked cars' edge at the corner
    assert abs(H.clear_kerb(d, eye, off) - c) < 1e-12


def test_analyse():
    rows = {a: {"strikes": k, "crossings": 40000} for a, k in zip(H.ARMS, (110, 400, 300, 220, 120, 112, 5, 40))}
    t = H.analyse(rows)
    assert t["H1_met"] and t["S1_met"] and t["S2_met"] and abs(t["H1_d15_aeb_vs_open"]["RR"] - 40 / 110) < 1e-12
    assert abs(t["interaction_aeb_x_hidden"]["RRR"] - (40 / 300) / (5 / 110)) < 1e-9
    rows["d15_aeb"]["strikes"] = 105
    assert not H.analyse(rows)["H1_met"]
    assert np.isfinite(t["interaction_aeb_x_hidden"]["p"])
