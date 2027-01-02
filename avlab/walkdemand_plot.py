"""Figure and GIF for `avlab.walkdemand` (people cross where the shops are, `Behaviour.walk_plan`).

    python -m avlab.walkdemand_plot          # docs/img/walkdemand.png from results/walkdemand/{train,walkdemand}.json
    python -m avlab.walkdemand_plot --gif    # also docs/img/walkdemand.gif: crossings add up, even streets against shop streets
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402

from avlab.clearkerb_plot import _map  # noqa: E402
from avlab.fogbank_plot import BG, FG, MUTED, _style  # noqa: E402
from avlab.foglook_plot import poisson_ci  # noqa: E402
from avlab.walkdemand import OUT, load_shops  # noqa: E402

COL = {"parked": "#8b949e", "random": "#cc79a7", "walk": "#56b4e9", "flow": "#e69f00", "both": "#009e73"}  # Okabe-Ito
NAME = {"parked": "no street\ncleared", "random": "random\nstreets", "walk": "most\npeople", "flow": "most\ntraffic", "both": "people x\ntraffic"}


def _shops(ax, size=5):
    xy = load_shops()
    x, y = ax.get_xlim(), ax.get_ylim()
    xy = xy[(xy[:, 0] > x[0]) & (xy[:, 0] < x[1]) & (xy[:, 1] > y[0]) & (xy[:, 1] < y[1])]
    ax.scatter(xy[:, 0], xy[:, 1], s=size, color=FG, lw=0, zorder=5)


def figure(out="docs/img/walkdemand.png"):
    from xnet import network as NW
    tr, d = json.load(open(OUT + "train.json")), json.load(open(OUT + "walkdemand.json"))
    rows, t = d["rows"], d["tests"]
    _, geo, _ = NW.build("oakland")
    fig = plt.figure(figsize=(11.5, 5.6), facecolor=BG)
    a0, a1 = fig.add_axes([0.01, 0.03, 0.45, 0.70]), fig.add_axes([0.53, 0.14, 0.46, 0.60])
    flow, both = set(tr["plans"]["flow"]), set(tr["plans"]["both"])
    pts = [np.asarray(p) for p in geo.link_pts]
    _map(a0, geo)
    for ix, c in ((flow - both, COL["flow"]), (both - flow, COL["both"]), (flow & both, MUTED)):
        a0.add_collection(LineCollection([pts[i] for i in sorted(ix)], colors=c, linewidths=3.0, zorder=3))
    _shops(a0)
    a0.set_title(f"white dots: shops and places to eat   grey: cleared by both rules ({len(flow & both)} links)\n"
                 f"orange: only by traffic ({len(flow - both)})   green: only by people x traffic ({len(both - flow)})", color=MUTED, fontsize=9, loc="left")
    _style(a1)
    a1.set_axisbelow(True)
    top = 0.0
    for i, a in enumerate(COL):
        k, n = rows[a]["strikes"], rows[a]["crossings"] / 1000
        lo, hi = poisson_ci(k, n)
        a1.bar(i, k / n, color=COL[a], width=0.64)
        a1.plot([i, i], [lo, hi], color=FG, lw=1.4)
        a1.text(i, hi + 0.2, f"{k / n:.2f}\n(k = {k})", ha="center", va="bottom", color=FG, fontsize=9)
        top = max(top, hi)
    a1.set_xticks(range(len(COL)), [NAME[a] for a in COL], color=MUTED, fontsize=9)
    a1.set_ylabel("pedestrian strikes per 1000 crossings", color=MUTED)
    a1.set_ylim(0, top * 1.2)

    def txt(r):
        return f"RR {r['RR']:.2f} (95% {r['lo']:.2f} to {r['hi']:.2f}), p {r['p']:.2g}"
    fig.text(0.01, 0.94, "People cross near shops: which streets to clear of parked cars?", color=FG, fontsize=14, weight="bold")
    fig.text(0.01, 0.855, f"H1, people x traffic vs traffic alone: {txt(t['H1_both_vs_flow'])}.   Traffic vs random: {txt(t['S1_flow_vs_random'])}\n"
             f"Oakland by day, {100 * d['budget']:.0f} % of street length cleared, {min(r['copies'] for r in rows.values())} to {max(r['copies'] for r in rows.values())} "
             f"copies x {d['seconds']:.0f} s per arm, traffic from seed {d['train_seed']}, tested on seeds {d['seeds'][0]} to {d['seeds'][-1]}; whiskers: 95% Poisson",
             color=MUTED, fontsize=8.8)
    fig.savefig(out, dpi=110, facecolor=BG)
    plt.close(fig)
    print("wrote", out)


def gif(out="docs/img/walkdemand.gif", copies=8, seconds=480.0, seed=137, step=20.0):
    """The same city with people crossing evenly and near shops: each street brightens with the crossings on it so far."""
    from matplotlib.animation import FuncAnimation, PillowWriter
    from avlab import clearkerb as K
    from examples import _common as C
    from xnet import network as NW
    w = np.asarray(json.load(open(OUT + "train.json"))["walk"])[None]
    x = K.simulate([C.calibrated(mid_rate=K.RATE, mid_hide=K.SIGHT, walk_plan=p) for p in (0.0, 1.0) for _ in range(copies)], seed, seconds, 120.0,
                   chunk_s=step, series=True, walk=w)
    n = np.stack([x[:, :copies, :, 1].sum(1), x[:, copies:, :, 1].sum(1)]).cumsum(1)  # crossings [2, chunks, L]
    _, geo, _ = NW.build("oakland")
    pts, per100 = [np.asarray(p) for p in geo.link_pts], 100.0 / np.asarray(NW.build("oakland")[0]["link_len"], float)
    fig, axs = plt.subplots(1, 2, figsize=(10.4, 6.0), facecolor=BG)
    fig.subplots_adjust(0.01, 0.07, 0.99, 0.80, wspace=0.03)
    norm, arts = matplotlib.colors.Normalize(0, 12 * copies), []
    for ax, name, c in zip(axs, ("same rate on every street", "half of the attempts follow the shops"), (MUTED, "#f0e442")):
        _map(ax, geo)
        lc = LineCollection(pts, cmap="cividis", norm=norm, linewidths=3.0, zorder=3)
        ax.add_collection(lc)
        _shops(ax, 3)
        arts.append((lc, ax.set_title(name, color=c, fontsize=12, weight="bold"), name))
    fig.text(0.01, 0.945, "Where people cross between the junctions: everywhere alike, or near shops", color=FG, fontsize=12.5, weight="bold")
    fig.text(0.01, 0.895, f"{copies} copies of Oakland by day, overlaid (seed {seed}, not part of the test). Both sides have the same number of attempts to cross per hour.",
             color=MUTED, fontsize=8.8)
    fig.text(0.01, 0.02, f"street colour: crossings so far per 100 m, dark blue = 0, yellow = {12 * copies} or more   white dots: shops and places to eat", color=MUTED, fontsize=8.8)
    m = n.shape[1]

    def draw(i):
        j = min(i, m - 1)
        for (lc, ti, name), y in zip(arts, n[:, j]):
            lc.set_array(y * per100)
            lc.set_linewidths(np.where(y > 0, 3.0, 0.0))
            ti.set_text(f"{name}: {int(y.sum())} in {(j + 1) * step / 60:.1f} min")
        return []

    FuncAnimation(fig, draw, frames=m + 8).save(out, writer=PillowWriter(fps=10), dpi=65, savefig_kwargs={"facecolor": BG})
    plt.close(fig)
    print("wrote", out, n[:, -1].sum(1), "strikes", x[:, :copies, :, 0].sum(), x[:, copies:, :, 0].sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gif", action="store_true")
    a = ap.parse_args()
    figure()
    if a.gif:
        gif()


if __name__ == "__main__":
    main()
