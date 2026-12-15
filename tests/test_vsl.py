"""Variable speed limit (`J["link_vsl"]` with `Behaviour.vsl`): inert when off, equal to a fixed limit when on everywhere it
applies, and the per-region counting of avlab.vsl."""
import jax
import jax.numpy as jnp
import numpy as np

from avlab import vsl as V
from xnet import sim as X


def _run(vsl_mask=None, limit=None, seed=0, steps=150, **kw):
    from avlab import fogspeed as FS
    from avlab import linkmask as LM
    from examples import _common as C
    from xnet import network as NW
    net, _, _ = NW.build("oakland")
    fast, _ = FS.masks(net)
    J, nh = X.to_jnp(net), jnp.asarray(net["nh"])
    if vsl_mask is not None:
        J["link_vsl"] = jnp.asarray(fast if vsl_mask == "fast" else np.zeros_like(fast))
    if limit is not None:
        J = LM.set_limit(J, fast, limit)
    b = jax.tree.map(lambda x: jnp.asarray(x, jnp.float32), C.calibrated(**kw))
    st = X.reset(jax.random.PRNGKey(seed), J, 512)
    st = jax.jit(lambda s: jax.lax.scan(lambda q, _: (X.step(q, J, b, nh), None), s, None, length=steps)[0])(st)
    return np.asarray(st.m), np.asarray(st.s), np.asarray(st.v)


def _eq(a, b):
    return all(np.array_equal(x, y) for x, y in zip(a, b))


def test_off_is_inert():
    base = _run()
    assert _eq(base, _run(vsl=40 / 3.6))                 # field without the mask is never read
    assert _eq(base, _run(vsl_mask="fast"))              # mask with vsl = 0
    assert _eq(base, _run(vsl_mask="empty", vsl=40 / 3.6))  # empty mask


def test_vsl_equals_fixed_limit():
    on = _run(vsl_mask="fast", vsl=40 / 3.6, seed=3, steps=300)
    assert _eq(on, _run(limit=40.0, seed=3, steps=300))  # same as setting the limit on those links for every copy
    assert not _eq(on, _run(seed=3, steps=300))


def test_counts_and_analyse():
    expo = np.array([[3600, 0], [7200, 3600], [3600, 3600]], float)
    rc = V.counts([0, 0, 1, 0], [0, 1, 1, 2], expo, {"a": np.array([True, False]), "all": np.array([True, True])},
                  np.array(["clear", "bank", "vsl"]))
    assert rc["a"] == {"clear": (1, 1.0), "bank": (1, 2.0), "vsl": (1, 1.0)}
    assert rc["all"]["bank"] == (2, 3.0)
    fake = {"fast": {"clear": (10, 1.0), "bank": (80, 1.0), "vsl": (5, 1.0)},
            "city": {"clear": (30, 9.0), "bank": (100, 9.0), "vsl": (25, 9.0)}}
    fake |= {"slow": fake["fast"], "rest": fake["fast"]}
    an = V.analyse(fake)
    assert an["H1_vsl_vs_bank_fast"]["success"] and abs(an["H1_vsl_vs_bank_fast"]["rr"] - 1 / 16) < 1e-12
    assert an["S2_vsl_vs_bank_city"]["holm_reject"]


def test_trip_u_uniform_and_fixed_per_trip():
    t0 = jnp.asarray(np.repeat(np.arange(0, 400, 1.0), 1) * X.DT * 7, jnp.float32)
    st = X.State(*[None] * len(X.State._fields))._replace(t0=t0)
    u = np.asarray(X.trip_u(st))
    assert u.min() >= 0 and u.max() < 1 and abs(u.mean() - 0.5) < 0.05
    assert np.array_equal(u, np.asarray(X.trip_u(st)))  # same slot and trip start: same draw
    assert abs(np.corrcoef(u[:-1], u[1:])[0, 1]) < 0.15


def test_full_compliance_is_inert_and_zero_compliance_is_no_limit():
    on = _run(vsl_mask="fast", vsl=40 / 3.6, seed=3, steps=300)
    assert _eq(on, _run(vsl_mask="fast", vsl=40 / 3.6, vsl_comply=1.0, seed=3, steps=300))
    none = _run(vsl_mask="fast", vsl=40 / 3.6, vsl_comply=0.0, seed=3, steps=300)
    assert not _eq(on, none)
    half = _run(vsl_mask="fast", vsl=40 / 3.6, vsl_comply=0.5, seed=3, steps=300)
    assert not _eq(half, on) and not _eq(half, none)


def test_fastest_ignore_flag():
    """Behaviour.vsl_comply_fast: inert at full compliance, a different set of ignorers at c = 0.5."""
    on = _run(vsl_mask="fast", vsl=40 / 3.6, seed=3, steps=300)
    assert _eq(on, _run(vsl_mask="fast", vsl=40 / 3.6, vsl_comply=1.0, vsl_comply_fast=1.0, seed=3, steps=300))
    none = _run(vsl_mask="fast", vsl=40 / 3.6, vsl_comply=0.0, seed=3, steps=300)
    assert _eq(none, _run(vsl_mask="fast", vsl=40 / 3.6, vsl_comply=0.0, vsl_comply_fast=1.0, seed=3, steps=300))
    rand = _run(vsl_mask="fast", vsl=40 / 3.6, vsl_comply=0.5, seed=3, steps=300)
    fast = _run(vsl_mask="fast", vsl=40 / 3.6, vsl_comply=0.5, vsl_comply_fast=1.0, seed=3, steps=300)
    assert not _eq(rand, fast)


def test_vslwho_expected_rr_and_analyse():
    from avlab import vslwho as W
    assert abs(W.expected_rr(0.75, 0.0) - 1.0) < 1e-9          # b = 0: who ignores does not matter
    assert 1.4 < W.expected_rr(0.75, 4) < 1.5 and W.expected_rr(0.75, 10) > W.expected_rr(0.5, 10) > 1.5
    fake = {r: {"rand": (20, 1.0), "fast": (40, 1.0)} for r in ("fast", "city")} | {"slow": {"rand": (5, 1.0), "fast": (5, 1.0)}}
    an = W.analyse(fake)
    assert an["H1_fast_vs_rand_Ff"]["success"] and abs(an["H1_fast_vs_rand_Ff"]["rr"] - 2.0) < 1e-12
    assert not an["S2_fast_vs_rand_Fs"]["holm_reject"]
