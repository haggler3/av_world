"""Figure and GIF for `avlab.midhide` (parked cars that hide pedestrians between the junctions, `Behaviour.mid_hide`).

    python -m avlab.midhide_plot          # docs/img/midhide.png from results/midhide/midhide.json
    python -m avlab.midhide_plot --gif    # also docs/img/midhide.gif: one strike, replayed with emergency braking
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from avlab.fogbank_plot import BG, FG, MUTED, _style  # noqa: E402
from avlab.midhide import DOSE, clear_kerb  # noqa: E402

BLUE, ORANGE, RED, PED = "#56b4e9", "#e69f00", "#ff7b72", "#f778ba"


def figure(out="docs/img/midhide.png"):
    from avlab.foglook_plot import poisson_ci
    d = json.load(open("results/midhide/midhide.json"))
    rows, t = d["rows"], d["tests"]
    fig = plt.figure(figsize=(11.5, 5.8), facecolor=BG)
    ax = fig.add_axes([0.07, 0.17, 0.90, 0.58])
    _style(ax)
    ax.set_axisbelow(True)

    def rate(a):
        k, n = rows[a]["strikes"], rows[a]["crossings"] / 1000
        return k / n, *poisson_ci(k, n), k
    xs, pts, top = list(DOSE), [rate(f"d{v:.0f}") for v in DOSE], 0.0
    top0 = pts[0][2]
    for x, (m, lo, hi, k) in zip(xs, pts):
        ax.plot([x, x], [lo, hi], color=ORANGE, lw=1.6)
        ax.text(x + 0.6, m + top0 * 0.012, f"{m:.2f}  (k = {k})", color=ORANGE, fontsize=9.5, va="bottom")
        top = max(top, hi)
    ax.plot(xs, [p[0] for p in pts], color=ORANGE, lw=2.4, marker="o", ms=7)
    m, lo, hi, k = rate("open")
    ax.axhspan(lo, hi, color=MUTED, alpha=0.18, lw=0)
    ax.axhline(m, color=FG, lw=1.4, ls=":")
    ax.text(53.5, lo - top * 0.015, f"dotted: open kerb, nothing hidden, human drivers: {m:.2f}  (k = {k})", color=FG, fontsize=9.5, ha="right", va="top")
    m, lo, hi, k = rate("d15_aeb")
    ax.plot([15, 15], [lo, hi], color=BLUE, lw=1.6)
    ax.plot(15, m, color=BLUE, marker="s", ms=8)
    ax.text(15.8, m, f"parked cars, emergency braking in every car: {m:.2f}  (k = {k})", color=BLUE, fontsize=9.5, va="center")
    ax.text(10.6, pts[0][2] * 1.02, "parked cars, human drivers", color=ORANGE, fontsize=11, weight="bold", va="center")
    ax.set(xlim=(7, 54), ylim=(0, top * 1.08))
    ax.set_xticks(xs, [f"{x:.0f} m\n{clear_kerb(x):.1f} m" for x in xs], color=MUTED)
    ax.set_xlabel("how far the pedestrian can see an approaching car   (below: the length of kerb without parked cars that gives this view)", color=MUTED)
    ax.set_ylabel("strikes per 1000 crossings", color=MUTED)
    h, a, b = t["H1_d15_aeb_vs_open"], t["S1_d20_vs_open"], t["S2_d30_vs_d20"]
    fig.text(0.01, 0.94, "Pedestrians who step out from between parked cars", color=FG, fontsize=14, weight="bold")
    fig.text(0.01, 0.835, f"H1, parked cars (15 m) with emergency braking vs open kerb without: RR {h['RR']:.2f} (95% {h['lo']:.2f} to {h['hi']:.2f}), p {h['p']:.2g}.   "
             f"20 m vs open: {a['RR']:.2f} ({a['lo']:.2f} to {a['hi']:.2f}).   30 vs 20 m: {b['RR']:.2f} ({b['lo']:.2f} to {b['hi']:.2f})\n"
             f"Oakland by day, {rows['open']['copies']} copies x {d['seconds']:.0f} s per arm, seeds {', '.join(map(str, d['seeds']))}; whiskers and band: 95% Poisson",
             color=MUTED, fontsize=8.8)
    fig.savefig(out, dpi=110, facecolor=BG)
    plt.close(fig)
    print("wrote", out)


def gif(out="docs/img/midhide.gif", seed=113, r=22.0, hold=12, sight=15.0):
    """A strike on a street with parked cars (D = 15 m): go back 4 s, replay the same state and random keys with emergency braking."""
    from matplotlib.animation import FuncAnimation, PillowWriter
    from matplotlib.patches import Polygon
    from avlab.aeb_plot import fork
    from avlab.midblock import RATE
    from xnet import render as RD
    from xnet import sim as X
    net, geo, info, slot, fr = fork(seed=seed, before=4.0, after=3.0, base=dict(mid_rate=RATE, mid_hide=sight), share=1.0, hit_key="mid_hit",
                                    arms={"without": {}, "with": dict(p_aeb=1.0, aeb_ped=40.0)})
    raw = fr["without"]
    k_hit = next(k for k in range(len(raw)) if raw[k].wreck_t[slot] > 0)
    link = int(raw[k_hit - 1].trk[slot]) // 2
    k_on = next(k for k in range(k_hit) if raw[k].mid[1][link] > 0)
    x_ped = float(raw[k_on].mid[0][link])
    tr, mp, heads = RD.Tracks(net, geo), RD.Map(net, geo, info), RD.signal_heads(net, geo)
    px, py, th = (float(a[0]) for a in tr.pose(np.array([2 * link]), np.array([x_ped]), np.zeros(1)))
    ahead, right = np.array([np.cos(th), np.sin(th)]), np.array([np.sin(th), -np.cos(th)])
    edge = (net["link_lanes"][link] - 0.5) * X.MID["lane"]
    c = clear_kerb(sight)
    starts = [-c - 4.6 - 5.4 * i for i in range(4)] + [1.0 + 5.4 * i for i in range(4)]                 # rear ends of the parked cars, along the street
    starts = [u for u in starts if 0 < x_ped + u and x_ped + u + 4.6 < net["link_len"][link]]
    fig, axs = plt.subplots(1, 2, figsize=(10.4, 6.1), facecolor=BG)
    fig.subplots_adjust(0.01, 0.07, 0.99, 0.80, wspace=0.03)
    for ax in axs:
        ax.set_facecolor(RD.GROUND)
        mp.draw(ax, labels=False)
        ax.set(xlim=(px - r, px + r), ylim=(py - r, py + r), aspect="equal", xticks=[], yticks=[])
        for u in starts:
            q = [np.array([px, py]) + ahead * (u + a) + right * (edge + b) for a, b in ((0, 0.1), (4.6, 0.1), (4.6, 2.0), (0, 2.0))]
            ax.add_patch(Polygon(q, closed=True, facecolor="#6e7681", edgecolor="#b1bac4", lw=0.8, zorder=8))
    q = raw[k_on]
    gap = x_ped - float(q.s[slot]) if int(q.trk[slot]) // 2 == link and int(q.trk[slot]) < 2 * len(net["link_len"]) else float("nan")
    where = f"the car is {gap:.0f} m away at {3.6 * q.v[slot]:.0f} km/h" if gap == gap else f"the car comes at {3.6 * q.v[slot]:.0f} km/h"
    fig.text(0.01, 0.945, "The same seven seconds twice: stepping out between parked cars, without and with emergency braking", color=FG, fontsize=12.5, weight="bold")
    fig.text(0.01, 0.895, f"Oakland by day, same saved state and random keys. The pedestrian can see {sight:.0f} m. As they step out, {where}.", color=MUTED, fontsize=8.8)
    fig.text(0.01, 0.02, "blue ring: the car   red ring: it struck the pedestrian   pink dot: pedestrian   grey: parked cars (drawn for the picture; the model holds only "
             "the distance)", color=MUTED, fontsize=8.8)
    arts = []

    def draw(k):
        while arts:
            arts.pop().remove()
        for ax, n in zip(axs, ("without", "with")):
            s = fr[n][min(k, len(fr[n]) - 1)]
            arts.extend(RD.snapshot_artists(ax, net, geo, tr, s, True, heads))
            x, y, _ = tr.pose(s.trk[[slot]], s.s[[slot]], s.length[[slot]])
            struck = s.wreck_t[slot] > 0
            arts.append(ax.scatter(x, y, s=700, facecolors="none", edgecolors=RED if struck else BLUE, lw=2.2, zorder=11))
            ax.set_title(f"{n} emergency braking: {'strike' if struck else f'{3.6 * s.v[slot]:.0f} km/h'}", color=RED if struck else FG, fontsize=12, weight="bold")
        return []

    FuncAnimation(fig, draw, frames=len(raw) + hold).save(out, writer=PillowWriter(fps=10), dpi=70, savefig_kwargs={"facecolor": BG})
    plt.close(fig)
    print("wrote", out, "gap m", gap, "km/h", 3.6 * float(q.v[slot]), "struck", {n: float(f[-1].wreck_t[slot]) > 0 for n, f in fr.items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gif", action="store_true")
    a = ap.parse_args()
    figure()
    if a.gif:
        gif()


if __name__ == "__main__":
    main()
