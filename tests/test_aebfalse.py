"""Behaviour.aeb_false (false alarms in emergency braking), Behaviour.react_lead (a reaction time to a braking leader) and avlab.aebfalse."""
import functools

import jax
import jax.numpy as jnp
import numpy as np

from avlab import aebfalse as A
from tests.test_foggap import _eq, _run
from xnet import sim as X

UID = jnp.arange(20000)


def _alarm(rate, hold=0.0, steps=40):
    return np.stack([np.asarray(X.aeb_false_alarm(UID, jnp.float32(100.0 + X.DT * i), rate, hold)) for i in range(steps)])


def test_false_alarms_off_are_never_read():
    assert X.Behaviour().aeb_false == X.Behaviour().react_lead == 0.0
    assert _eq(_run(), _run(aeb_false=600.0, aeb_hold_s=1.0))                  # no AEB: never read
    aeb = _run(sight_ped=15.0, p_aeb=1.0)
    assert _eq(aeb, _run(sight_ped=15.0, p_aeb=1.0, aeb_false=-1.0))           # compiled in, but no alarm ever starts
    assert not _eq(aeb, _run(sight_ped=15.0, p_aeb=1.0, aeb_false=600.0))


def test_zero_reaction_time_is_the_default():
    assert _eq(_run(), _run(react_lead=1e-9))                                  # compiled in, but everyone notices at once
    assert not _eq(_run(), _run(react_lead=1.0))


def test_alarm_rate_and_memory():
    raw, held = _alarm(600.0), _alarm(600.0, 1.0)
    assert abs(raw.mean() / (600.0 * X.DT / 3600.0) - 1.0) < 0.05              # 800000 draws, about 26700 alarms
    want = np.stack([raw[i - 5:i + 1].any(0) for i in range(5, len(raw))])     # an alarm now or in one of the last five steps
    assert (held[5:] == want).all()


@functools.lru_cache
def _world():
    from examples import _common as C
    from xnet import network as NW
    net, _, _ = NW.build("oakland")
    J, nh = X.to_jnp(net), jnp.asarray(net["nh"])
    beh = C.calibrated(p_aeb=0.5)
    return net, J, jax.jit(lambda s, react, rate: X.step(s, J, beh._replace(react_lead=react, aeb_false=rate), nh))


def _pair(react_lead, brake_s, steps=16, speed=11.0, gap=14.0, T=0.6):
    """Two cars in one lane of a long link. The leader carries AEB, which false-alarms for brake_s seconds; the follower has none.
    Per step: the follower's acceleration, both speeds, and whether the follower has crashed."""
    net, J, step = _world()
    link = int(np.argmax(np.where(net["link_v"] > 11.0, net["link_len"], 0.0)))
    st = X.reset(jax.random.PRNGKey(0), J, 64)
    i = jnp.arange(64)
    two = i < 2
    has = np.asarray(X.aeb_equipped(i, i * 0 + X.CAR, i < 0, 0.5))
    uid = i.at[0].set(int(np.argmax(has))).at[1].set(int(np.argmin(has)))
    st = st._replace(alive=two, trk=jnp.where(two, 2 * link, 0), s=jnp.where(i == 0, 40.0 + gap + 4.6, 40.0) * two, v=speed * two,
                     nxt=jnp.where(two, -1, 0), kind=i * 0 + X.CAR, v0f=jnp.ones(64), T=jnp.full(64, T), react=jnp.ones(64), uid=uid)
    out = []
    for k in range(steps):
        st = step(st, react_lead, 1e9 if k * X.DT < brake_s - 1e-6 else 0.0)
        out.append((float(st.acc[1]), float(st.v[0]), float(st.v[1]), float(st.wreck_t[1]) > 0))
    return np.array(out)


def test_a_follower_notices_after_the_reaction_time():
    calm, instant, late = _pair(1.0, 0.0), _pair(0.0, 2.0), _pair(1.0, 2.0)
    n = int(round(1.0 / X.DT))                                                 # react = 1 s
    np.testing.assert_allclose(late[:n, 0], calm[:n, 0], atol=0.02)            # until then: as behind a leader that does not brake
    assert (instant[1:n, 0] < calm[1:n, 0] - 0.5).all()
    assert late[n + 1, 0] < -4.0                                               # then hard braking
    assert late[:, 0].min() < instant[:, 0].min() - 2.0                        # the later start costs harder braking
    close_i, close_l = _pair(0.0, 2.0, gap=6.0, T=0.4), _pair(1.0, 2.0, gap=6.0, T=0.4)
    assert close_l[:, 3].any() and not close_i[:, 3].any()                     # a tailgater, 6 m behind at 40 km/h


def test_a_short_brake_tap_is_noticed_as_late_as_a_long_one():
    calm, tap = _pair(1.0, 0.0), _pair(1.0, 0.2)
    n = int(round(1.0 / X.DT))
    np.testing.assert_allclose(tap[:n, 0], calm[:n, 0], atol=0.02)
    assert tap[n + 1, 0] < calm[n + 1, 0] - 0.1 and not tap[:, 3].any()


def test_analyse_and_break_even():
    def row(struck, strikes, alarms):
        return {"with": {"veh_m": 1e6, "rear_struck": struck, "strikes": strikes, "alarms": alarms}}
    rows = {"raw_false": row(5, 40, 10000), "mem_false": row(45, 0, 10000), "mem_false_instant": row(2, 0, 10000)}
    assert set(rows) == set(A.ARMS)
    an = A.analyse(rows)
    assert an["H1_met"] and abs(an["H1_struck_mem_false_vs_raw_false"]["RR"] - 9.0) < 1e-9
    b = an["break_even"]                                                       # 40 strikes per 1000 km, 4 extra crashes per 1000 alarms
    assert abs(b["alarms_per_1000km"] - 10000.0) < 1e-6 and b["lo"] < 10000.0 < b["hi"]
