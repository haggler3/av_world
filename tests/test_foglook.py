"""Behaviour.gap_wait (look twice in fog) and avlab.foglook."""
from avlab import foglook as L
from tests.test_foggap import _eq, _run
from xnet import sim as X


def test_default_off_and_inert_without_sight_gap():
    assert X.Behaviour().gap_wait == 0.0
    assert _eq(_run(), _run(gap_wait=3.0))                                  # no fog: never read
    assert _eq(_run(sight=30.0), _run(sight=30.0, gap_wait=3.0))            # fog without sight_gap: never read
    on = _run(sight=30.0, sight_gap=1.0)
    assert _eq(on, _run(sight=30.0, sight_gap=1.0, gap_wait=0.0))
    assert not _eq(on, _run(sight=30.0, sight_gap=1.0, gap_wait=3.0))      # on: yielders wait at the line


def test_hidden_arrival():
    assert abs(L.hidden_arrival(30.0, 36.0) - 3.0) < 1e-12                 # 30 m at 10 m/s


def test_analyse():
    def row(j, c, km, v):
        return {"junction": j, "crashes": c, "veh_km": km, "veh_h": km / v, "speed_kmh": v}
    rows = {"fog+gap": row(100, 300, 1000.0, 20.0), "look 3 s": row(50, 200, 1000.0, 16.0), "look 6 s": row(40, 150, 1000.0, 12.0)}
    an = L.analyse(rows)
    assert an["H1_met"] and abs(an["H1_junction_look_vs_none"]["RR"] - 0.5) < 1e-12
    assert an["H1_junction_look_vs_none"]["exposure"] == "veh_km"
    assert abs(an["speed_cost_pct"]["look 3 s"] - 20.0) < 1e-9
    assert an["S1_all_look_vs_none"]["holm_reject"] and not an["S2_junction_6s_vs_3s"]["holm_reject"]
