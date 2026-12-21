"""Behaviour.sight_ped (night: pedestrians seen late) and avlab.night."""
from avlab import night as N
from tests.test_foggap import _eq, _run
from xnet import sim as X


def test_default_off_and_on():
    assert X.Behaviour().sight_ped == 0.0
    base = _run()
    assert _eq(base, _run(sight_ped=0.0))
    assert _eq(base, _run(sight_ped=1e6))                 # sees every crosswalk: the same run
    assert not _eq(base, _run(sight_ped=15.0))            # on: some drivers keep going towards a busy crosswalk


def test_split_and_analyse():
    d = {"pedestrian": 10, "av_pedestrian": 2, "veh_m": 3000.0, "av_veh_m": 1000.0}
    s = N.split(d)
    assert s == {"ped_h": 8, "ped_av": 2, "km_h": 2.0, "km_av": 1.0}

    def row(ph, kh, pa, ka):
        return {"ped_h": ph, "km_h": kh, "ped_av": pa, "km_av": ka}
    rows = {"night mixed": row(50, 1000.0, 1, 1000.0), "night human": row(200, 2000.0, 0, 0.0), "day mixed": row(5, 1000.0, 0, 1000.0)}
    an = N.analyse(rows)
    assert abs(an["H1_spillover"]["RR"] - 0.5) < 1e-12 and an["H1_met"]
    assert an["S1_night_vs_day_human"]["holm_reject"] and an["S2_av_vs_human_night"]["holm_reject"]
