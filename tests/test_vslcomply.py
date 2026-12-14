"""avlab.vslcomply: the rate ratios against a null other than 1 and the Holm step."""
from avlab import vslcomply as VC


def test_ratio_null_half():
    c = {"a": (50, 1.0), "b": (100, 1.0)}
    r = VC.ratio(c, "a", "b", null=0.5)
    assert abs(r["rr"] - 0.5) < 1e-12 and r["p"] > 0.9 and r["lo"] < 0.5 < r["hi"]
    assert VC.ratio(c, "a", "b")["p"] < 1e-3  # against RR = 1 it is far off


def test_analyse():
    fast = {"bank": (80, 1.0), "c100": (2, 1.0), "c75": (20, 1.0), "c50": (60, 1.0)}
    an = VC.analyse({"fast": fast, "slow": fast, "city": fast})
    assert an["H1_c50_vs_c100_fast"]["success"] and an["S1_c75_vs_c100_fast"]["holm_reject"]
    assert abs(an["S2_c50_vs_bank_fast_null_half"]["rr"] - 0.75) < 1e-12
    assert an["S2_c50_vs_bank_fast_null_half"]["holm_reject"]
    fast["c50"] = (40, 1.0)
    assert not VC.analyse({"fast": fast, "slow": fast, "city": fast})["S2_c50_vs_bank_fast_null_half"]["holm_reject"]
