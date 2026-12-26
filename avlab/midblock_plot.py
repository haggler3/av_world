"""Figure and GIF for `avlab.midblock` (pedestrians who cross between the junctions, `Behaviour.mid_rate`).

    python -m avlab.midblock_plot          # docs/img/midblock.png from results/midblock/midblock.json
    python -m avlab.midblock_plot --gif    # also docs/img/midblock.gif: one strike between junctions, replayed with emergency braking
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from avlab.fogbank_plot import BG, FG, MUTED, _style  # noqa: E402

COL = {"base": "#8b949e", "limit": "#56b4e9", "aeb": "#009e73", "night": "#e69f00"}  # Okabe-Ito
NAME = {"base": "day,\nposted limits", "limit": "30 km/h\neverywhere", "aeb": "half the cars\nhave AEB", "night": "night,\n30 m sight"}


def figure(out="docs/img/midblock.png"):
    from avlab.foglook_plot import poisson_ci
    d = json.load(open("results/midblock/midblock.json"))
    rows, t = d["rows"], d["tests"]
    fig = plt.figure(figsize=(11.5, 5.4), facecolor=BG)
    axs = [fig.add_axes([0.07, 0.15, 0.40, 0.58]), fig.add_axes([0.57, 0.15, 0.41, 0.58])]
    tops = [0.0, 0.0]
    for i, a in enumerate(COL):
        r = rows[a]
        n, k = r["crossings"] / 1000, r["strikes"]
        lo, hi = poisson_ci(k, n)
        axs[0].bar(i, k / n, color=COL[a], width=0.62)
        axs[0].plot([i, i], [lo, hi], color=FG, lw=1.4)
        axs[0].text(i, hi + 0.06, f"{k / n:.2f}\n(k = {k})", ha="center", va="bottom", color=FG, fontsize=9)
        axs[1].bar(i, r["strike_kmh"], color=COL[a], width=0.62)
        axs[1].text(i, r["strike_kmh"] + 0.6, f"{r['strike_kmh']:.0f}", ha="center", va="bottom", color=FG, fontsize=9)
        tops = [max(tops[0], hi), max(tops[1], r["strike_kmh"])]
    for ax, top, lab, ti in zip(axs, tops, ("strikes per 1000 crossings", "mean speed at impact [km/h]"),
                                ("how often a crossing ends in a strike", "how fast the car still is when it strikes")):
        _style(ax)
        ax.set_axisbelow(True)
        ax.set_ylabel(lab, color=MUTED)
        ax.set_title(ti, color=FG, fontsize=10.5, loc="left")
        ax.set_ylim(0, top * 1.25)
        ax.set_xticks(range(4), [NAME[a] for a in COL], color=MUTED, fontsize=9)
    h, s = t["H1_limit_vs_base"], t["S1_aeb_vs_base"]
    fig.text(0.01, 0.94, "Crossing between the junctions: a lower limit and emergency braking", color=FG, fontsize=14, weight="bold")
    fig.text(0.01, 0.855, f"H1, 30 km/h vs posted limits: RR {h['RR']:.2f} (95% {h['lo']:.2f} to {h['hi']:.2f}), p {h['p']:.2g};  AEB vs none: "
             f"RR {s['RR']:.2f} ({s['lo']:.2f} to {s['hi']:.2f}), p {s['p']:.2g}\nOakland, {rows['base']['copies']} copies x {d['seconds']:.0f} s per arm, "
             f"seed {d['seed']}; whiskers: 95% Poisson", color=MUTED, fontsize=8.8)
    fig.savefig(out, dpi=110, facecolor=BG)
    plt.close(fig)
    print("wrote", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gif", action="store_true")
    a = ap.parse_args()
    figure()
    if a.gif:
        from avlab.aeb_plot import gif
        from avlab.midblock import RATE
        gif("docs/img/midblock.gif", title="A pedestrian crosses between two junctions: the same seven seconds without and with AEB",
            sub="Oakland by day; both replays start from the same saved state and random key", base=dict(mid_rate=RATE), hit_key="mid_hit")


if __name__ == "__main__":
    main()
