"""Figure and GIF for `avlab.night` (night: pedestrians seen late, `Behaviour.sight_ped`).

    python -m avlab.night_plot          # docs/img/night.png from results/night/night.json
    python -m avlab.night_plot --gif    # also docs/img/night.gif: the same moment by day (left) and at night (right)
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from avlab.fogbank_plot import BG, FG, MUTED, _style  # noqa: E402
from avlab.foglook_plot import poisson_ci  # noqa: E402

COL = {"day mixed": "#e69f00", "night human": "#cc79a7", "night mixed": "#56b4e9", "AV": "#009e73"}  # Okabe-Ito


def figure(path="results/night/night.json", out="docs/img/night.png"):
    d = json.load(open(path))
    rows, tests = d["rows"], d["tests"]
    bars = [("day mixed", "human drivers\nday, half AV", rows["day mixed"]["ped_h"], rows["day mixed"]["km_h"]),
            ("night human", "human drivers\nnight, no AV", rows["night human"]["ped_h"], rows["night human"]["km_h"]),
            ("night mixed", "human drivers\nnight, half AV", rows["night mixed"]["ped_h"], rows["night mixed"]["km_h"]),
            ("AV", "AVs\nnight, half AV", rows["night mixed"]["ped_av"], rows["night mixed"]["km_av"])]
    fig, ax = plt.subplots(figsize=(8.6, 5.0), facecolor=BG)
    fig.subplots_adjust(0.1, 0.14, 0.98, 0.74)
    _style(ax)
    top = 0.0
    for i, (key, lab, k, km) in enumerate(bars):
        x = km / 1000
        lo, hi = poisson_ci(k, x)
        ax.bar(i, k / x, color=COL[key], width=0.62)
        ax.plot([i, i], [lo, hi], color=FG, lw=1.4)
        ax.text(i, hi * 1.02 + 0.02, f"{k / x:.2f}\n(k = {k})", ha="center", va="bottom", color=FG, fontsize=9)
        top = max(top, hi)
    ax.set_xticks(range(len(bars)), [b[1] for b in bars], color=MUTED, fontsize=9)
    ax.set_ylabel("pedestrian strikes per 1000 vehicle-km", color=MUTED)
    ax.set_ylim(0, top * 1.3)
    h1, s1, s2 = tests["H1_spillover"], tests["S1_night_vs_day_human"], tests["S2_av_vs_human_night"]
    fig.text(0.01, 0.94, "Night: drivers see cars by their lights, pedestrians only within 30 m", color=FG, fontsize=13,
             weight="bold")
    fig.text(0.01, 0.80, f"H1 spillover, human strikes per human km, half-AV vs no-AV night city: RR {h1['RR']:.2f} "
             f"(95% {h1['lo']:.2f} to {h1['hi']:.2f}), p {h1['p']:.2g}\n"
             f"night vs day (human, half AV): RR {s1['RR']:.1f} ({s1['lo']:.1f} to {s1['hi']:.1f});  "
             f"AV vs human at night: RR {s2['RR']:.2f} ({s2['lo']:.2f} to {s2['hi']:.2f})\n"
             f"Oakland, {rows['day mixed']['copies']} copies x {d['seconds']:.0f} s per arm, seed {d['seed']}; "
             "whiskers: 95% Poisson intervals", color=MUTED, fontsize=8.5)
    fig.savefig(out, dpi=110, facecolor=BG)
    plt.close(fig)
    print("wrote", out)


def gif(out="docs/img/night.gif", seed=21):
    from avlab import foggap_plot as FP
    arms = {"day mixed": dict(), "night human": dict(sight_ped=30.0)}
    FP.gif(out=out, seed=seed, arms=arms, colors=COL, sight=30.0, keys=("pedestrian",), what="pedestrian strikes",
           event="a pedestrian strike", titles=("day: the crosswalk is seen", "night: pedestrians seen within 30 m"),
           heading="Night: the same moment, day and night")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gif", action="store_true")
    ap.add_argument("--gif-only", action="store_true")
    a = ap.parse_args()
    if not a.gif_only:
        figure()
    if a.gif or a.gif_only:
        gif()


if __name__ == "__main__":
    main()
