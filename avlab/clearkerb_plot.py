"""Figure and GIF for `avlab.clearkerb` (which streets to clear of parked cars, `Behaviour.clear_plan`).

    python -m avlab.clearkerb_plot          # docs/img/clearkerb.png from results/clearkerb/{train,clearkerb}.json
    python -m avlab.clearkerb_plot --gif    # also docs/img/clearkerb.gif: strikes add up under a random plan and under the traffic plan
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402

from avlab.fogbank_plot import BG, FG, GRID, MUTED, _style  # noqa: E402
from avlab.foglook_plot import poisson_ci  # noqa: E402

COL = {"parked": "#8b949e", "random": "#cc79a7", "short": "#f0e442", "flow": "#e69f00", "record": "#56b4e9", "open": "#009e73"}  # Okabe-Ito
NAME = {"parked": "parked cars\neverywhere", "random": "random\nstreets", "short": "short crash\nrecord", "flow": "most\ntraffic",
        "record": "full crash\nrecord", "open": "every street\ncleared"}


def _map(ax, geo, ix=(), color=FG):
    """The street map with links ix in color; returns the middle of every link [L, 2]."""
    pts = [np.asarray(p) for p in geo.link_pts]
    ax.set_facecolor(BG)
    ax.add_collection(LineCollection(pts, colors=GRID, linewidths=0.9))
    ax.add_collection(LineCollection([pts[i] for i in ix], colors=color, linewidths=3.0, zorder=3))
    p = np.concatenate(pts)
    ax.set_xlim(p[:, 0].min() - 20, p[:, 0].max() + 20)
    ax.set_ylim(p[:, 1].min() - 20, p[:, 1].max() + 20)
    ax.set_aspect("equal")
    ax.set_axis_off()

    def middle(q):
        s = np.r_[0.0, np.cumsum(np.hypot(*np.diff(q[:, :2], axis=0).T))]
        return [np.interp(s[-1] / 2, s, q[:, j]) for j in (0, 1)]
    return np.array([middle(q) for q in pts])


def figure(out="docs/img/clearkerb.png"):
    from xnet import network as NW
    tr, d = json.load(open("results/clearkerb/train.json")), json.load(open("results/clearkerb/clearkerb.json"))
    rows, t = d["rows"], d["tests"]
    _, geo, _ = NW.build("oakland")
    fig = plt.figure(figsize=(11.5, 5.6), facecolor=BG)
    a0, a1 = fig.add_axes([0.01, 0.03, 0.43, 0.70]), fig.add_axes([0.50, 0.14, 0.49, 0.60])
    xy = _map(a0, geo, tr["plans"]["flow"], COL["flow"])
    s = np.asarray(rows["parked"]["strikes_per_link"])
    a0.scatter(xy[s > 0, 0], xy[s > 0, 1], s=8 + 9 * s[s > 0], facecolors="none", edgecolors=FG, lw=0.9, zorder=4)
    a0.set_title(f"orange: the {len(tr['plans']['flow'])} links cleared by traffic ({100 * d['share']:.0f} % of street length)\n"
                 "white rings: strikes in fresh copies with parked cars everywhere (area = count)", color=MUTED, fontsize=9, loc="left")
    _style(a1)
    a1.set_axisbelow(True)
    top = 0.0
    for i, a in enumerate(COL):
        k, n = rows[a]["strikes"], rows[a]["crossings"] / 1000
        lo, hi = poisson_ci(k, n)
        a1.bar(i, k / n, color=COL[a], width=0.64)
        a1.plot([i, i], [lo, hi], color=FG, lw=1.4)
        a1.text(i, hi + 0.2, f"{k / n:.1f}\n(k = {k})", ha="center", va="bottom", color=FG, fontsize=9)
        top = max(top, hi)
    a1.set_xticks(range(len(COL)), [NAME[a] for a in COL], color=MUTED, fontsize=9)
    a1.set_ylabel("pedestrian strikes per 1000 crossings", color=MUTED)
    a1.set_ylim(0, top * 1.2)
    h, b, c = t["H1_flow_vs_random"], t["S1_flow_vs_parked"], t["S2_flow_vs_short"]
    fig.text(0.01, 0.94, f"Clear {100 * d['share']:.0f} % of the kerb of parked cars: which streets?", color=FG, fontsize=14, weight="bold")
    fig.text(0.01, 0.855, f"H1, streets with the most traffic vs random streets: RR {h['RR']:.2f} (95% {h['lo']:.2f} to {h['hi']:.2f}), p {h['p']:.2g}.   "
             f"vs no clearing: {b['RR']:.2f} ({b['lo']:.2f} to {b['hi']:.2f}).   vs short record: {c['RR']:.2f} ({c['lo']:.2f} to {c['hi']:.2f})\n"
             f"Oakland by day, {rows['parked']['copies']} copies x {d['seconds']:.0f} s per arm, plans from seed {d['train_seed']}, tested on seeds "
             f"{', '.join(map(str, d['seeds']))}; whiskers: 95% Poisson", color=MUTED, fontsize=8.8)
    fig.savefig(out, dpi=110, facecolor=BG)
    plt.close(fig)
    print("wrote", out)


def gif(out="docs/img/clearkerb.gif", copies=12, seconds=480.0, seed=123, step=10.0):
    """Two cities from the same random keys, one cleared at random and one by traffic: strikes pile up on the map."""
    from matplotlib.animation import FuncAnimation, PillowWriter
    from avlab import clearkerb as K
    from examples import _common as C
    from xnet import network as NW
    tr = json.load(open("results/clearkerb/train.json"))
    arms = {"random": "random0", "flow": "flow"}
    clear = np.zeros((2, len(tr["link_len"])), bool)
    for i, p in enumerate(arms.values()):
        clear[i, tr["plans"][p]] = True
    hits = {a: K.simulate([C.calibrated(mid_rate=K.RATE, mid_hide=K.SIGHT, clear_plan=i + 1.0)] * copies, seed, seconds, 120.0, clear, chunk_s=step,
                          series=True)[..., 0].sum(1).cumsum(0) for i, a in enumerate(arms)}
    _, geo, _ = NW.build("oakland")
    fig, axs = plt.subplots(1, 2, figsize=(10.4, 6.0), facecolor=BG)
    fig.subplots_adjust(0.01, 0.07, 0.99, 0.80, wspace=0.03)
    arts = {}
    for ax, a in zip(axs, arms):
        xy = _map(ax, geo, tr["plans"][arms[a]], COL[a])
        name = "random streets cleared" if a == "random" else "busiest streets cleared"
        arts[a] = ax.scatter([], [], facecolors="none", edgecolors="#ff7b72", lw=1.5, zorder=5), ax.set_title(name, color=COL[a], fontsize=12, weight="bold"), name
    fig.text(0.01, 0.945, f"Pedestrians struck between the junctions in {seconds / 60:.0f} minutes, same length of street cleared of parked cars", color=FG, fontsize=12.5, weight="bold")
    fig.text(0.01, 0.895, f"{copies} copies of Oakland by day, overlaid; same random keys on both sides (seed {seed}, not part of the test). Beside parked cars a pedestrian sees 15 m.",
             color=MUTED, fontsize=8.8)
    fig.text(0.01, 0.02, "coloured streets: no parked cars   red ring: pedestrians struck so far on that street (area = count)", color=MUTED, fontsize=8.8)
    n = int(round(seconds / step))

    def draw(i):
        j = min(i, n - 1)
        for a, (sc, ti, name) in arts.items():
            c = hits[a][j]
            sc.set_offsets(xy[c > 0] if (c > 0).any() else np.zeros((0, 2)))
            sc.set_sizes(14.0 + 22.0 * c[c > 0])
            ti.set_text(f"{name}: {int(c.sum())} struck in {(j + 1) * step / 60:.1f} min")
        return []

    FuncAnimation(fig, draw, frames=n + 12).save(out, writer=PillowWriter(fps=10), dpi=70, savefig_kwargs={"facecolor": BG})
    plt.close(fig)
    print("wrote", out, {a: int(h[-1].sum()) for a, h in hits.items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gif", action="store_true")
    a = ap.parse_args()
    figure()
    if a.gif:
        gif()


if __name__ == "__main__":
    main()
