import numpy as np
from avlab import failmap as M


def test_wilson_contains_p():
    lo, hi = M.wilson(5, 1000)
    assert lo < 0.005 < hi and 0 <= lo and hi <= 1


def test_kmeans_two_blobs():
    rng = np.random.default_rng(0)
    x = np.concatenate([rng.normal(0.2, 0.02, (50, 3)), rng.normal(0.8, 0.02, (50, 3))])
    lab, c = M.kmeans(x, 2)
    assert len(set(lab[:50])) == 1 and len(set(lab[50:])) == 1 and lab[0] != lab[-1]
    assert M.pick_k(x, 4) == 2


def test_coverage():
    modes = [dict(centre=[0.1] * 7), dict(centre=[0.9] * 7)]
    assert M.coverage(np.full((3, 7), 0.12), modes) == 0.5
    assert M.coverage(np.zeros((0, 7)), modes) == 0.0


def test_mode_search_shapes():
    import jax
    th, sc, f = M.mode_search(jax.random.PRNGKey(0), n0=64, rounds=1, n=64)
    assert th.shape == (128, 7) and f.shape == (128,) and th.min() >= 0 and th.max() <= 1
