"""Behaviour.aeb_miss / aeb_miss_s / aeb_hold_s (missed pedestrians in emergency braking) and avlab.aebmiss."""
import jax.numpy as jnp
import numpy as np
import pytest

from avlab import aebmiss as A
from tests.test_foggap import _eq, _run
from xnet import sim as X

UID, LEG = jnp.arange(4000), jnp.arange(4000) % 97


def _sees(p, spell, hold=0.0, steps=60):
    return np.stack([np.asarray(X.aeb_sees(UID, LEG, jnp.float32(100.0 + X.DT * i), p, spell, hold)) for i in range(steps)])


def test_default_off_is_identical():
    b = X.Behaviour()
    assert b.aeb_miss == b.aeb_miss_s == b.aeb_hold_s == 0.0
    base = _run()
    assert _eq(base, _run(aeb_miss=0.5, aeb_miss_s=0.2, aeb_hold_s=1.0))                       # no AEB: never read
    night = _run(sight_ped=15.0, p_aeb=1.0)
    assert _eq(night, _run(sight_ped=15.0, p_aeb=1.0, aeb_miss_s=0.2, aeb_hold_s=1.0))         # no misses: the other two are never read
    assert _eq(night, _run(sight_ped=15.0, p_aeb=1.0, aeb_miss=-1.0, aeb_hold_s=1.0))          # compiled in, but it never misses


def test_missing_everything_is_the_blind_system():
    assert _eq(_run(sight_ped=15.0, p_aeb=1.0, aeb_miss=1.0), _run(sight_ped=15.0, p_aeb=1.0, aeb_ped=0.0))


@pytest.mark.parametrize("spell", [0.0, 0.2, 1.0])
def test_share_of_missed_frames_does_not_depend_on_the_spell(spell):
    assert abs(1.0 - _sees(0.3, spell).mean() - 0.3) < 0.03


def test_length_of_a_spell():
    once, one_s, flick = (_sees(0.5, s) for s in (0.0, 1.0, 0.2))
    change = [(x[1:] != x[:-1]).mean() for x in (once, one_s, flick)]
    assert change[0] == 0.0                                    # one draw for good
    assert abs(change[1] - 0.1) < 0.01                         # a new draw every 5 steps, half of them differ
    assert abs(change[2] - 0.5) < 0.02                         # a new draw every step


def test_memory():
    raw, held = _sees(0.5, 0.2), _sees(0.5, 0.2, 1.0)
    want = np.stack([raw[i - 5:i + 1].any(0) for i in range(5, len(raw))])     # seen now or in one of the last five steps
    assert (held[5:] == want).mean() > 0.999                   # float32 time may put a frame on the other side of a spell edge
    assert abs((~held).mean() - 0.5 ** 6) < 0.005
    assert (_sees(0.5, 0.0) == _sees(0.5, 0.0, 1.0)).all()     # memory cannot help when the pedestrian is never detected


def test_analyse():
    k = {"none": 200, "perfect": 0, "persistent": 140, "second": 120, "flicker": 100, "second_mem": 50, "flicker_mem": 10}
    an = A.analyse({a: {"strikes": n, "rear": 1, "veh_km": 1000.0} for a, n in k.items()})
    assert set(k) == set(A.ARMS) and an["H1_met"] and abs(an["H1_flicker_mem_vs_flicker"]["RR"] - 0.1) < 1e-12
    assert an["S1_persistent_vs_flicker"]["holm_reject"] and an["S2_second_mem_vs_second"]["holm_reject"]
