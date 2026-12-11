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
