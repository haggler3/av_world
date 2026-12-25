"""Behaviour.p_aeb (automatic emergency braking in human-driven cars) and avlab.aeb."""
import jax.numpy as jnp
import numpy as np

from avlab import aeb as A
from tests.test_foggap import _eq, _run
from xnet import sim as X


def test_default_off_is_identical():
    assert X.Behaviour().p_aeb == 0.0
    base = _run()
    assert _eq(base, _run(p_aeb=0.0, aeb_ped=0.0))             # off: aeb_ped is never read
    assert _eq(base, _run(p_aeb=-1.0))                         # compiled in, but nobody carries it: the same run


def test_on_at_night_changes_the_run_only_when_it_sees_pedestrians():
    night = _run(sight_ped=15.0)
    assert not _eq(night, _run(sight_ped=15.0, p_aeb=1.0))


def test_who_is_equipped():
    uid = jnp.arange(20000)
    kind = uid % 4
    half, all_ = (np.asarray(X.aeb_equipped(uid, kind, uid % 8 == 0, p)) for p in (0.5, 1.0))
    can = np.isin(np.asarray(kind), (X.CAR, X.VAN)) & (np.arange(20000) % 8 != 0)
    assert (all_ == can).all()                                 # human cars and vans only
    assert not (half & ~all_).any()                            # nested in the share
    assert abs(half[can].mean() - 0.5) < 0.02


def _row(k, km, w=(5, 50.0), o=(5, 50.0), rear=0):
    s = {g: {"strikes": x[0], "veh_m": 1000 * x[1], "rear_struck": 0} for g, x in (("with", w), ("without", o))}
    return {"strikes": k, "veh_km": km, "rear": rear, "crashes": k + rear, "split": s}


def test_analyse():
    an = A.analyse({"none": _row(300, 1000.0), "blind": _row(300, 1000.0), "seeing": _row(150, 1000.0, (10, 500.0), (140, 500.0))})
    assert an["H1_met"] and abs(an["H1_seeing_vs_blind"]["RR"] - 0.5) < 1e-12
    assert not an["S1_blind_vs_none"]["holm_reject"] and an["S2_with_vs_without_in_seeing"]["holm_reject"]
