"""Figure and GIF for `avlab.whojunc` (who meets whom in junction crashes, 70 % AV Oakland, fogged human gap judgement).

    python -m avlab.whojunc_plot          # docs/img/whojunc.png from results/whojunc/whojunc.json
    python -m avlab.whojunc_plot --gif    # also docs/img/whojunc.gif: a zoomed replay of an AV / human junction crash
"""
import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from avlab.fogbank_plot import BG, FG, MUTED, _style

COL = {"human + human": "#999999", "human + AV": "#e69f00", "AV + AV": "#56b4e9"}  # Okabe-Ito


def expected_counts(n_hh, n_ha, n_aa):
    """Exact conditional expected (HH, HA, AA) pair counts under random mixing, given n and the AV end count."""
    from avlab import whojunc as WJ
    n, nA = n_hh + n_ha + n_aa, 2 * n_aa + n_ha
    hs = np.arange(nA % 2, min(nA, 2 * n - nA) + 1, 2)
    lp = np.array([WJ._logp(n, int(h), nA) for h in hs])
    pr = np.exp(lp - lp.max())
    pr /= pr.sum()
    e_ha = float((pr * hs).sum())
    e_aa = float((pr * (nA - hs) / 2).sum())
    return n - e_ha - e_aa, e_ha, e_aa


def figure(path="results/whojunc/whojunc.json", out="docs/img/whojunc.png"):
    from avlab.foglook_plot import poisson_ci
    d = json.load(open(path))
    r, t = d["run"], d["tests"]
    obs = r["junction_types"]
    exp = expected_counts(*obs)
    h1, s2 = t["H1_mixing"], t["S2_junction_involvement_AV_vs_human"]
    fig, axs = plt.subplots(1, 2, figsize=(10.0, 5.0), facecolor=BG, gridspec_kw={"width_ratios": [1.5, 1]})
    fig.subplots_adjust(0.07, 0.13, 0.98, 0.76, wspace=0.32)
    fig.text(0.01, 0.94, "Who meets whom: junction crashes in a 70% AV city with fogged human drivers", color=FG, fontsize=13,
             weight="bold")
    fig.text(0.01, 0.835, f"AV + AV pairs: {obs[2]} observed vs {h1['exp_aa']:.1f} expected if crash partners mixed at random "
             f"(M {h1['M']:.2f}, exact p {h1['p']:.2g}, {h1['n']} pairs)\nOakland, {r['copies']} copies x 600 s, seeds "
             f"{', '.join(map(str, r['seeds']))}; humans judge gaps within 30 m, AVs see normally; whiskers: exact 95% Poisson",
             color=MUTED, fontsize=8.5)
    ax = axs[0]
    _style(ax)
    for i, (lab, o, e) in enumerate(zip(COL, obs, exp)):
        ax.bar(i - 0.18, o, width=0.34, color=COL[lab])
        ax.bar(i + 0.18, e, width=0.34, color="none", edgecolor=COL[lab], hatch="//", lw=1.2)
        ax.text(i - 0.18, o + max(obs) * 0.02, f"{o}", ha="center", va="bottom", color=FG, fontsize=10)
        ax.text(i + 0.18, e + max(obs) * 0.02, f"{e:.1f}", ha="center", va="bottom", color=MUTED, fontsize=9)
    ax.set_xticks(range(3), list(COL), color=FG, fontsize=9.5)
    ax.set_ylim(0, max(max(obs), max(exp)) * 1.2 + 1)
    ax.set_ylabel("junction crash pairs", color=FG)
    ax.set_title("solid: observed   hatched: random mixing", color=FG, fontsize=10, loc="left")
    ax = axs[1]
    _style(ax)
    k_av, k_h = s2["k"]
    for i, (k, x, col, lab) in enumerate([(k_h, r["human_h"], "#999999", "human"), (k_av, r["av_h"], "#56b4e9", "AV")]):
        rate = 1000 * k / x
        lo, hi = (1000 * c for c in poisson_ci(k, x))
        ax.bar(i, rate, color=col, width=0.7)
        ax.errorbar(i, rate, yerr=[[rate - lo], [hi - rate]], color=FG, capsize=3, lw=1)
        ax.text(i, hi * 1.03 + 0.05, f"{lab}\n{rate:.2f}", ha="center", va="bottom", color=FG, fontsize=9)
    ax.set_xticks([])
    ax.set_xlim(-0.7, 1.7)
    ax.set_ylim(0, 1000 * poisson_ci(k_h, r["human_h"])[1] * 1.4)
    ax.set_ylabel("vehicles in junction crashes\nper 1000 vehicle-hours", color=FG)
    ax.set_title("involvement rate", color=FG, fontsize=10, loc="left")
    ax.text(0.5, -0.06, f"AV / human {s2['RR']:.2f} ({s2['lo']:.2f} to {s2['hi']:.2f})", ha="center", va="top", color=MUTED,
            fontsize=8.5, transform=ax.transAxes)
    fig.savefig(out, dpi=110, facecolor=BG)
    plt.close(fig)
    print("wrote", out)


def gif(out="docs/img/whojunc.gif", seeds=range(40, 70), budget=300.0):
    """Hunt for a junction crash (angle or left-turn) between an AV and a human driver; write a zoomed 10 fps replay."""
    from avlab import blackbox as BB
    from examples import _common as C
    from xnet import network as NW
    from xnet import render as R
    from avlab.whojunc import KNOBS
    net, geo, info = NW.build("oakland")
    beh = C.calibrated(p_av=0.7, **KNOBS)
    for seed in seeds:
        frames, e = BB.hunt(net, beh, seed=seed, budget=budget, types=("angle", "left-turn"))
        if frames is None:
            continue
        rep = BB.investigate(net, geo, frames, beh)
        k = rep["frame"]
        st, prev = frames[k], frames[k - 1]
        new = np.nonzero((np.asarray(st.wreck_t) > 0) & (np.asarray(prev.wreck_t) <= 0))[0]
        avs = np.asarray(prev.av)[new]
        print("seed", seed, "junction crash, AV flags", avs.tolist())
        if not (avs.any() and (~avs.astype(bool)).any()):
            continue
        R.animate(net, geo, info, frames[max(0, k - 50):k + 25], out, zoom=(tuple(rep["centre_xy"]), 40.0),
                  title="Fogged human gap judgement: an AV / human junction crash", fps=10)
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
