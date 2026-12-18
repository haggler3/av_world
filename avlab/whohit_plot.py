"""Figure and GIF for `avlab.whohit` (who hits whom in rear-end crashes, half-AV Oakland, human sight 25 m).

    python -m avlab.whohit_plot          # docs/img/whohit.png from results/whohit/whohit.json
    python -m avlab.whohit_plot --gif    # also docs/img/whohit.gif: a zoomed replay of a human-strikes-AV rear-end
"""
import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from avlab.fogbank_plot import BG, FG, MUTED, _style

PAIR_COL = {"human->human": "#999999", "human->AV": "#e69f00", "AV->human": "#56b4e9", "AV->AV": "#009e73"}  # Okabe-Ito


def figure(path="results/whohit/whohit.json", out="docs/img/whohit.png"):
    from avlab.foglook_plot import poisson_ci
    d = json.load(open(path))
    r, t = d["run"], d["tests"]
    n = np.asarray(r["pairs"])
    h1, s1, s2 = t["H1_share_human_strikes_AV"], t["S1_struck_rate_AV_vs_human"], t["S2_striker_rate_AV_vs_human"]
    fig, axs = plt.subplots(1, 2, figsize=(10.0, 5.0), facecolor=BG)
    fig.subplots_adjust(0.07, 0.22, 0.98, 0.76, wspace=0.35)
    fig.text(0.01, 0.94, "Who hits whom: rear-end crashes in a half-AV city with fogged human drivers", color=FG, fontsize=13,
             weight="bold")
    fig.text(0.01, 0.835, f"mixed pairs where a human struck an AV: {h1['share']:.2f} (95% {h1['lo']:.2f} to {h1['hi']:.2f}), "
             f"p {h1['p']:.2g}, n {h1['n']}\nOakland, {r['copies']} copies x {r['seconds']:.0f} s, p_av {r['p_av']}, human sight "
             f"25 m (AVs see normally), seed {r['seed']}; whiskers: exact 95% Poisson intervals", color=MUTED, fontsize=8.5)
    ax = axs[0]
    _style(ax)
    labels = list(PAIR_COL)
    vals = [n[0, 0], n[0, 1], n[1, 0], n[1, 1]]
    ax.bar(range(4), vals, color=[PAIR_COL[k] for k in labels], width=0.65)
    for i, v in enumerate(vals):
        ax.text(i, v + max(vals) * 0.02, str(v), ha="center", va="bottom", color=FG, fontsize=10)
    ax.set_xticks(range(4), [k.replace("->", " hits\n") for k in labels], color=FG, fontsize=9)
    ax.set_ylabel("rear-end crashes (striker hits struck)", color=FG)
    ax.set_ylim(0, max(vals) * 1.18 + 1)
    ax.set_title("pairs", color=FG, fontsize=10, loc="left")
    ax = axs[1]
    _style(ax)
    groups = [("struck", n[:, 1].sum(), n[:, 0].sum(), s1), ("striker", n[1, :].sum(), n[0, :].sum(), s2)]
    for j, (name, k_av, k_h, tst) in enumerate(groups):
        for i, (k, x, col, lab) in enumerate([(k_h, r["human_h"], "#999999", "human"), (k_av, r["av_h"], "#56b4e9", "AV")]):
            rate = 1000 * k / x
            lo, hi = (1000 * c for c in poisson_ci(k, x))
            xpos = j * 2.6 + i
            ax.bar(xpos, rate, color=col, width=0.8)
            ax.errorbar(xpos, rate, yerr=[[rate - lo], [hi - rate]], color=FG, capsize=3, lw=1)
            ax.text(xpos, hi * 1.03 + 0.1, f"{lab}\n{rate:.1f}", ha="center", va="bottom", color=FG, fontsize=8.5)
        ax.text(j * 2.6 + 0.5, -0.06, f"{name}\nRR {tst['RR']:.2f} ({tst['lo']:.2f} to {tst['hi']:.2f})", ha="center", va="top",
                color=MUTED, fontsize=8.5, transform=ax.get_xaxis_transform())
    ax.set_xticks([])
    top = max(1000 * poisson_ci(k, x)[1] for k, x in [(n[:, 1].sum(), r["av_h"]), (n[:, 0].sum(), r["human_h"]),
                                                       (n[1, :].sum(), r["av_h"]), (n[0, :].sum(), r["human_h"])])
    ax.set_ylim(0, top * 1.35)
    ax.set_xlim(-0.7, 4.3)
    ax.set_ylabel("per 1000 vehicle-hours of that type", color=FG)
    ax.set_title("rates: being rear-ended and rear-ending", color=FG, fontsize=10, loc="left")
    fig.savefig(out, dpi=110, facecolor=BG)
    plt.close(fig)
    print("wrote", out)


def gif(out="docs/img/whohit.gif", seeds=range(30, 60), budget=300.0):
    """Hunt for a rear-end crash in which a human-driven car strikes an AV and write a zoomed 10 fps replay."""
    from avlab import blackbox as BB
    from examples import _common as C
    from xnet import network as NW
    from xnet import render as R
    net, geo, info = NW.build("oakland")
    beh = C.calibrated(sight=25.0, p_av=0.5)
    for seed in seeds:
        frames, e = BB.hunt(net, beh, seed=seed, budget=budget, types=("rear-end",))
        if frames is None:
            continue
        rep = BB.investigate(net, geo, frames, beh)
        k = rep["frame"]
        prev = frames[k - 1]
        i = int(rep["vehicles"][0]["slot"])
        ahead = np.nonzero(np.asarray(prev.alive) & (np.asarray(prev.trk) == prev.trk[i]) & (np.asarray(prev.s) > prev.s[i]))[0]
        if len(ahead) == 0:
            continue
        j = ahead[np.argmin(np.asarray(prev.s)[ahead])]
        if bool(prev.av[i]) or not bool(prev.av[j]):
            print("seed", seed, "rear-end, striker AV", bool(prev.av[i]), "leader AV", bool(prev.av[j]))
            continue
        R.animate(net, geo, info, frames[max(0, k - 50):k + 25], out, zoom=(tuple(rep["centre_xy"]), 40.0),
                  title="Fog 25 m for human drivers: a rear-end in a half-AV city", fps=10)
        print("seed", seed, rep["summary"])
        return rep
    print("no mixed rear-end found")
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
