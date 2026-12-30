"""Behaviour.aeb_confirm / aeb_window / aeb_false_s (emergency braking that waits for m of n detections) and avlab.aebconfirm."""
import jax
import jax.numpy as jnp
import numpy as np

from avlab import aebconfirm as A
from tests.test_foggap import _eq, _run
from xnet import sim as X

UID, LEG = jnp.arange(20000), jnp.arange(20000) % 97
STEPS = 40


def _alarm(rate, **kw):
    f = jax.jit(lambda t: X.aeb_false_alarm(UID, t, rate, **kw))
    return np.stack([np.asarray(f(jnp.float32(100.0 + X.DT * i))) for i in range(STEPS)])


def _sees(view=99.0, **kw):
    f = jax.jit(lambda t: X.aeb_sees(UID, LEG, t, 0.5, 0.2, in_view=view, **kw))
    return np.stack([np.asarray(f(jnp.float32(100.0 + X.DT * i))) for i in range(STEPS)])


def _rule(det, m, n, hold):
    """The rule written the slow way: det [steps, N]."""
    ok = np.stack([det[max(i - n + 1, 0):i + 1].sum(0) >= m for i in range(len(det))])
    return np.stack([ok[max(i - hold, 0):i + 1].any(0) for i in range(len(det))])


def test_default_off_is_identical():
    b = X.Behaviour()
    assert b.aeb_confirm == b.aeb_false_s == 0.0
    base = _run()
    assert _eq(base, _run(aeb_confirm=2.0, aeb_false_s=1.0))                                  # no AEB: never read
    kw = dict(sight_ped=15.0, p_aeb=1.0, aeb_miss=0.5, aeb_miss_s=0.2, aeb_hold_s=1.0, aeb_false=600.0)
    old = _run(**kw)
    assert _eq(old, _run(**kw, aeb_confirm=-1.0))                                             # compiled in, but not asked for
    assert not _eq(old, _run(**kw, aeb_confirm=2.0))


def test_false_alarms_follow_the_rule():
    raw = _alarm(3600.0)                                                                      # a false detection in 20 % of the steps
    for m, n, hold in ((1, 1, 0), (2, 3, 0), (3, 5, 0), (2, 3, 5)):
        got = _alarm(3600.0, hold=hold * X.DT, confirm=float(m), window=float(n))
        assert (got[10:] == _rule(raw, m, n, hold)[10:]).all(), (m, n, hold)


def test_a_false_detection_that_lasts():
    raw = _alarm(3600.0)
    long = _alarm(3600.0, last=1.0)
    assert (long[10:] == _rule(raw, 1, 5, 0)[10:]).all()                                      # five steps of 0.2 s
    got = _alarm(3600.0, last=1.0, hold=1.0, confirm=2.0)
    assert (got[14:] == _rule(long, 2, 3, 5)[14:]).all()


def test_pedestrians_follow_the_rule():
    raw = _sees()
    for m, n, hold in ((2, 3, 0), (2, 3, 5)):
        got = _sees(hold=hold * X.DT, confirm=float(m), window=float(n))
        assert (got[10:] == _rule(raw, m, n, hold)[10:]).mean() > 0.999                       # float32 time at the edge of a spell


def test_no_detection_from_before_the_pedestrian_was_there():
    raw = _sees()
    assert not _sees(0.0, hold=1.0, confirm=2.0).any()                                        # one step in view: two are impossible
    assert (_sees(0.0, hold=1.0, confirm=1.0, window=1.0) == raw).mean() > 0.999              # the memory has nothing to remember yet
    assert (_sees(0.2, confirm=2.0)[1:] == (raw[1:] & raw[:-1])).mean() > 0.999               # two steps in view: both must be hits


def test_age_of_a_crossing():
    from examples import _common as C
    from xnet import network as NW
    net, _, _ = NW.build("oakland")
    J, nh = X.to_jnp(net), jnp.asarray(net["nh"])
    beh = C.calibrated(p_aeb=1.0, aeb_confirm=2.0)
    f = jax.jit(lambda s: X.step(s, J, beh, nh))
    s, seen = X.reset(jax.random.PRNGKey(0), J, 256), 0
    for _ in range(300):
        o = f(s)
        on, was = np.asarray(o.ped_t) > 0, np.asarray(s.ped_t) > 0
        assert (np.asarray(o.ped_age)[on & ~was] == 0).all()
        np.testing.assert_allclose(np.asarray(o.ped_age)[on & was], np.asarray(s.ped_age)[on & was] + X.DT, atol=1e-4)
        s, seen = o, seen + int((on & ~was).sum())
    assert seen > 20


def test_analyse():
    def row(struck, strikes):
        return {"with": {"veh_m": 1e6, "rear_struck": struck, "strikes": strikes}}
    an = A.analyse({"raw": row(10, 40), "mem": row(60, 1), "conf_mem": row(3, 2), "mem_long": row(90, 1), "conf_mem_long": row(80, 2)})
    assert an["H1_met"] and abs(an["H1_both_conf_mem_vs_raw"]["RR"] - 0.1) < 1e-12
    assert an["S1_struck_conf_mem_vs_mem"]["holm_reject"] and an["S2_struck_conf_mem_long_vs_conf_mem"]["holm_reject"]
