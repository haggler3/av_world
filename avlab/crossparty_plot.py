"""Figure and GIF for `avlab.crossparty` (the other party of junction crashes, half-AV Oakland, human sight 20 m at gaps).

    python -m avlab.crossparty_plot          # docs/img/crossparty.png from results/crossparty/crossparty.json
    python -m avlab.crossparty_plot --gif    # also docs/img/crossparty.gif: a zoomed replay of a human-AV junction crash
"""
import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from avlab.fogbank_plot import BG, FG, MUTED, _style

COL = {"human + human": "#999999", "human + AV": "#e69f00", "AV + AV": "#009e73"}  # Okabe-Ito
H_COL, A_COL = "#999999", "#56b4e9"


def figure(path="results/crossparty/crossparty.json", out="docs/img/crossparty.png"):
    from avlab.foglook_plot import poisson_ci
    d = json.load(open(path))
    r, t = d["run"], d["tests"]
    n = np.asarray(r["junction_pairs"])
    h1, s1 = t["H1_partner_rate_AV_vs_human"], t["S1_involvement_AV_vs_human"]
    fig, axs = plt.subplots(1, 2, figsize=(10.0, 5.0), facecolor=BG)
    fig.subplots_adjust(0.07, 0.22, 0.98, 0.76, wspace=0.35)
    fig.text(0.01, 0.94, "Who crashes into whom at junctions: half-AV city, fogged human drivers", color=FG, fontsize=13, weight="bold")
    fig.text(0.01, 0.835, f"AVs as the other party of a human's junction crash, per hour vs humans: RR {h1['RR']:.2f} "
             f"(95% {h1['lo']:.2f} to {h1['hi']:.2f}; copy bootstrap {h1['boot_lo']:.2f} to {h1['boot_hi']:.2f}), p {h1['p']:.2g}\n"
             f"Oakland, {r['copies']} copies x {r['seconds']:.0f} s, p_av {r['p_av']}, human sight {r['sight']:.0f} m incl. junction gaps "
             f"(AVs see normally), seed {r['seed']}; whiskers: exact 95% Poisson intervals", color=MUTED, fontsize=8.5)
    ax = axs[0]
    _style(ax)
    labels = list(COL)
    ax.bar(range(3), n, color=[COL[k] for k in labels], width=0.65)
    for i, v in enumerate(n):
        ax.text(i, v + max(n) * 0.02, str(int(v)), ha="center", va="bottom", color=FG, fontsize=10)
    ax.set_xticks(range(3), [k.replace(" + ", " +\n") for k in labels], color=FG, fontsize=9)
    ax.set_ylabel("junction crashes (pairs)", color=FG)
    ax.set_ylim(0, max(n) * 1.18 + 1)
    ax.set_title("pairs", color=FG, fontsize=10, loc="left")
    ax = axs[1]
    _style(ax)
    groups = [("other party of a human", n[1], 2 * n[0], h1), ("involved at all", r["involve"][1], r["involve"][0], s1)]
    tops = []
    for j, (name, k_av, k_h, tst) in enumerate(groups):
        for i, (k, x, col, lab) in enumerate([(k_h, r["human_h"], H_COL, "human"), (k_av, r["av_h"], A_COL, "AV")]):
            rate = 1000 * k / x
            lo, hi = (1000 * c for c in poisson_ci(int(k), x))
            tops.append(hi)
            xpos = j * 2.6 + i
            ax.bar(xpos, rate, color=col, width=0.8)
            ax.errorbar(xpos, rate, yerr=[[rate - lo], [hi - rate]], color=FG, capsize=3, lw=1)
            ax.text(xpos, hi * 1.03 + 0.1, f"{lab}\n{rate:.1f}", ha="center", va="bottom", color=FG, fontsize=8.5)
        ax.text(j * 2.6 + 0.5, -0.06, f"{name}\nRR {tst['RR']:.2f} ({tst['lo']:.2f} to {tst['hi']:.2f})", ha="center", va="top",
                color=MUTED, fontsize=8.5, transform=ax.get_xaxis_transform())
    ax.set_xticks([])
    ax.set_ylim(0, max(tops) * 1.35)
    ax.set_xlim(-0.7, 4.3)
    ax.set_ylabel("per 1000 vehicle-hours of that type", color=FG)
    ax.set_title("rates per vehicle-hour", color=FG, fontsize=10, loc="left")
    fig.savefig(out, dpi=110, facecolor=BG)
    plt.close(fig)
    print("wrote", out)


def gif(out="docs/img/crossparty.gif", seeds=range(40, 70), budget=300.0):
    """Hunt for a junction crash between a human-driven car and an AV and write a zoomed 10 fps replay."""
    from avlab import blackbox as BB
    from examples import _common as C
    from xnet import network as NW
    from xnet import render as R
    net, geo, info = NW.build("oakland")
    beh = C.calibrated(sight=20.0, sight_gap=1.0, p_av=0.5)
    for seed in seeds:
        frames, e = BB.hunt(net, beh, seed=seed, budget=budget, types=("angle", "left-turn"))
        if frames is None:
            continue
        rep = BB.investigate(net, geo, frames, beh)
        kinds = sorted(v["kind"] == "AV" for v in rep["vehicles"])
        if kinds != [False, True]:
            print("seed", seed, "junction crash, kinds", [v["kind"] for v in rep["vehicles"]])
            continue
        k = rep["frame"]
        R.animate(net, geo, info, frames[max(0, k - 50):k + 25], out, zoom=(tuple(rep["centre_xy"]), 40.0),
                  title="Fog 20 m at junction gaps: a human-driven car and an AV collide", fps=10)
        print("seed", seed, rep["summary"])
        return rep
    print("no mixed junction crash found")
    return None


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
