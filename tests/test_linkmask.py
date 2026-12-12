import numpy as np

from avlab import linkmask as LM
from avlab.fogspeed import interaction_test, region_counts


def _net():
    return {"link_len": np.array([10.0, 20.0, 30.0, 40.0, 50.0, 60.0]),
            "link_v": np.array([40, 40, 40, 40, 60, 60]) / 3.6}


def test_pool_and_sample():
    net = _net()
    fast = LM.pool(net, 45, 1e9)
    assert fast.tolist() == [False] * 4 + [True, True]
    slow = LM.pool(net, 0, 45)
    m = LM.sample(net, slow, 50.0, seed=3)
    assert not (m & fast).any() and net["link_len"][m].sum() <= 50.0 + 1e-9 and m.any()
    assert LM.sample(net, slow, 50.0, seed=3).tolist() == m.tolist()  # deterministic


def test_matched_excludes_ref_and_respects_length():
    net = _net()
    ref = np.array([0, 0, 0, 0, 1, 0], bool)
    m = LM.matched(net, ref, np.ones(6, bool), seed=0, k=1.0)
    assert not (m & ref).any() and net["link_len"][m].sum() <= 50.0 + 1e-9
    d = LM.describe(net, ref)
    assert d["links"] == 1 and d["length_m"] == 50.0 and d["limits_kmh"] == [60.0]


def test_region_counts():
    res = {"copies": 2, "events": {"link": [0, 4, 4, 5], "copy": [0, 1, 2, 3]},
           "expo_link_h": {"clear": [1.0] * 6, "bank": [2.0] * 6}}
    rc = region_counts(res, {"fast": np.array([0, 0, 0, 0, 1, 1], bool)})
    assert rc["fast"]["clear"] == (1, 2.0) and rc["fast"]["bank"] == (2, 4.0)


def test_interaction_null_and_effect():
    # equal rate ratios in both regions: RRR near 1, p large
    rrr, lo, hi, p = interaction_test(20, 1.0, 20, 1.0, 40, 2.0, 40, 2.0)
    assert lo < 1 < hi and p > 0.5 and abs(rrr - 1) < 0.05
    # strong effect only in region 1
    rrr, lo, hi, p = interaction_test(60, 1.0, 10, 1.0, 20, 1.0, 20, 1.0)
    assert rrr > 3 and lo > 1 and p < 0.001
    # exposure odds are removed: doubling bank exposure in region 1 with doubled count is no interaction
    rrr, _, _, p = interaction_test(40, 2.0, 20, 1.0, 20, 1.0, 20, 1.0)
    assert abs(rrr - 1) < 0.05 and p > 0.5


def test_set_limit_numpy_and_jnp_copy():
    import jax.numpy as jnp
    import pytest
    net = _net()
    m = LM.pool(net, 45, 1e9)
    out = LM.set_limit(net, m, 40.0)
    assert np.allclose(out["link_v"] * 3.6, 40.0) and np.allclose(net["link_v"][m] * 3.6, 60.0)  # original untouched
    J = {"link_v": jnp.asarray(net["link_v"], jnp.float32), "link_len": jnp.asarray(net["link_len"])}
    J2 = LM.set_limit(J, ~m, 56.0)
    v = np.asarray(J2["link_v"]) * 3.6
    assert np.allclose(v[~m], 56.0, atol=1e-4) and np.allclose(v[m], 60.0, atol=1e-4) and J2["link_v"].dtype == jnp.float32
    with pytest.raises(ValueError):
        LM.set_limit(net, np.ones(3, bool), 50.0)


def test_speedcause_analyse_directions():
    from avlab.speedcause import analyse
    base = {"slow": {"clear": (12, 1600.0), "bank": (15, 1600.0)}, "fast": {"clear": (13, 600.0), "bank": (106, 640.0)},
            "rest": {"clear": (15, 5000.0), "bank": (20, 5000.0)}}
    up = dict(base) | {"slow": {"clear": (20, 1600.0), "bank": (90, 1600.0)}}
    down = dict(base) | {"fast": {"clear": (10, 600.0), "bank": (14, 600.0)}}
    an = analyse(up, down, base)
    assert an["H1_raised_slow_links"]["success"] and an["H1_raised_slow_links"]["rr"] > 4
    assert an["S1_raised_vs_base_slow"]["rr"] > 1 and an["S2_lowered_vs_base_fast"]["rr"] < 1
    assert an["S2_lowered_vs_base_fast"]["holm_reject"]
