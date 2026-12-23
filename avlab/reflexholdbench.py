"""Reflex track hold (avlab.reflexhold) + 2.0 s delayed view, envelope off. Pre-registration:
results/daily/2026-11-29/predictions.md

    python -m avlab.reflexholdbench --quick          # 2 copies, 40 s (smoke test)
    python -m avlab.reflexholdbench --cell h10       # one cell -> results/reflexhold/h10.json
    python -m avlab.reflexholdbench                  # tests over the saved cells -> results/reflexhold/reflexhold.json
"""
import argparse
import json
import os

OUT = "results/reflexhold"
BURST = dict(p_miss=0.15, burst_s=1.0)
CELLS = {"h10": dict(BURST, hold_s=1.0), "h04": dict(BURST, hold_s=0.4)}
COPIES = {"h10": 32, "h04": 16}
REF = {"fb": "results/reflexfault/fb.json", "rf10": "results/reflex/rf10.json", "comp2.0": "results/latency/comp2.0.json"}
H1 = ("h10", "fb")
SEC = {"S1": ("h10", "rf10"), "S2": ("h04", "fb")}


def load():
    cells = {c: json.load(open(f"{OUT}/{c}.json")) for c in CELLS if os.path.exists(f"{OUT}/{c}.json")}
    cells.update({c: json.load(open(p)) for c, p in REF.items()})
    return cells


def analyse(cells):
    from avlab.reflexfaultbench import analyse as A
    import avlab.reflexfaultbench as RFB
    old = RFB.CELLS, RFB.H1, RFB.SEC
    RFB.CELLS, RFB.H1, RFB.SEC = {**CELLS, **{c: None for c in REF}}, H1, SEC
    try:
        res = A(cells)
    finally:
        RFB.CELLS, RFB.H1, RFB.SEC = old
    for c, r in res["cells"].items():
        r["model"] = CELLS.get(c)
        r["copies"] = cells[c]["copies"]
        r["hard_per_h"] = r["av_hard"] / r["av_hours"]
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--cell")
    a = ap.parse_args()
    from avlab import reflexhold as RH
    if a.quick:
        for c in CELLS:
            r = RH.run(RH.Hold(**CELLS[c]), E=2, warm_s=40, seconds=40)
            print(c, "AV crashes", sum(r["av_crash"]), "AV-hours %.2f" % (sum(r["av_veh_s"]) / 3600))
        return
    os.makedirs(OUT, exist_ok=True)
    if a.cell:
        r = RH.run(RH.Hold(**CELLS[a.cell]), E=COPIES[a.cell])
        r["cell"] = a.cell
        json.dump(r, open(f"{OUT}/{a.cell}.json", "w"))
        print(a.cell, "AV crashes", sum(r["av_crash"]), "AV-hours %.1f" % (sum(r["av_veh_s"]) / 3600), flush=True)
        return
    res = analyse(load())
    json.dump(res, open(f"{OUT}/reflexhold.json", "w"), indent=1)
    for c, r in res["cells"].items():
        print(f"{c:8s} {r['av_hours']:7.1f} h {r['av_crash']:5.0f} crashes {r['rate_per_h']:.3f}/h  "
              f"{r['av_speed_kmh']:.2f} km/h  hard {r['hard_per_h']:.1f}/h")
    for n, t in res["tests"].items():
        print(n, t)


if __name__ == "__main__":
    main()
