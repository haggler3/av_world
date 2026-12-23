import jax
import numpy as np

from avlab import falsify as F
from avlab import reflex as RF
from avlab import shieldstack as S

TH = jax.random.uniform(jax.random.PRNGKey(5), (4096, 7))


def test_shield_off_is_unchanged():
    # counts recorded before the shield argument existed (same 4096 scenarios, key 5)
    o = F._sim(RF.Reflex(delay_s=2.0, range_m=0.0))(TH)
    assert (int(o["fail"].sum()), int(o["hit"].sum())) == (462, 792)
    assert abs(float(np.asarray(o["min_gap"]).sum()) - 20205.6875) < 1.0
    o = F._sim(RF.Reflex(delay_s=1.0, range_m=10.0))(TH)
    assert (int(o["fail"].sum()), int(o["hit"].sum())) == (4, 5)


def test_shield_removes_failures_and_adds_none():
    m = RF.Reflex(delay_s=2.0, range_m=0.0)
    a, b = F._sim(m)(TH)["fail"], F._sim(m, "cbf")(TH)["fail"]
    assert int(np.asarray(b).sum()) == 0 < int(np.asarray(a).sum())


def test_mcnemar_and_bounds():
    a = np.array([1, 1, 1, 1, 0, 0], bool); b = np.array([0, 0, 0, 0, 0, 1], bool)
    x, y, p = S.mcnemar(a, b)
    assert (x, y) == (4, 1) and abs(p - 0.375) < 1e-9
    assert abs(S.upper_zero(100) - (1 - 0.05 ** 0.01)) < 1e-12
    lo, hi = S.clopper(0, 1000)
    assert lo == 0.0 and 0.0029 < hi < 0.0038
