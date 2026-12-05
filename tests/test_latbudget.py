import numpy as np

from avlab import latbudget as L


def test_onset_interpolates_and_edges():
    d = [0.5, 1.0, 2.0]
    assert abs(L.onset([0.0, 0.002, 0.01], d, 1e-3) - 0.75) < 1e-9
    assert L.onset([0.5, 0.6, 0.7], d, 1e-3) == 0.5
    assert np.isnan(L.onset([0.0, 0.0, 0.0], d, 1e-3))


def test_boot_onset_brackets_point():
    rng = np.random.default_rng(0)
    d = [0.5, 1.0, 2.0]
    fail = np.stack([rng.random(20000) < p for p in (0.0, 0.01, 0.05)])
    pt, lo, hi, nn = L.boot_onset(fail, d, B=100)
    assert lo <= pt <= hi and 0.5 < pt < 1.0


def test_holm_and_grid_paired():
    assert L.holm([0.001, 0.04, 0.9]) == [True, False, False]
    assert L.holm([0.03, 0.04]) == [False, False]
    f = L.grid((0.5, 1.0), (0.0, 10.0), 2048, __import__("jax").random.PRNGKey(0))
    assert f.shape == (2, 2, 2048)
    assert f[0, 1].sum() >= f[1, 1].sum()          # the reflex does not add failures at 1.0 s
