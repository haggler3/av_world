import jax
import numpy as np

from avlab import falsify as F
from avlab import latfine as L


def test_step_patches_and_restores():
    from avlab import latency as LT
    with L.step(0.05):
        assert F.DT == LT.DT == 0.05
    assert F.DT == LT.DT == 0.2


def test_nested_counts_and_wilson():
    a = np.array([1, 1, 0, 0, 1], bool)
    b = np.array([1, 0, 1, 0, 0], bool)
    assert L.nested(a, b) == (1, 2, 1)
    lo, hi = L.wilson(5, 100)
    assert lo < 0.05 < hi


def test_nest_tests_holm_and_empty():
    pairs = [dict(large_only=1, n_large=1000), dict(large_only=0, n_large=0), dict(large_only=300, n_large=1000)]
    ps, rej = L.nest_tests(pairs)
    assert rej == [True, False, False] and ps[1] == 1.0


def test_finer_step_runs_and_changes_delay_rounding():
    key = jax.random.PRNGKey(0)
    f = L.grid(0.05, (0.6, 1.5), (0.0, 10.0), 1024, key)
    assert f.shape == (2, 2, 1024)
    assert f[0, 1].sum() >= f[1, 1].sum()
    assert F.DT == 0.2
