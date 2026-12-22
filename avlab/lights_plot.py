"""Figure and GIF for `avlab.lights` (which crosswalks to light, `Behaviour.lit_plan`).

    python -m avlab.lights_plot          # docs/img/lights.png from results/lights/{train,lights}.json
    python -m avlab.lights_plot --gif    # also docs/img/lights.gif: strikes add up in the dark and the lit test city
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

COL = {"dark": "#8b949e", "random": "#cc79a7", "traffic": "#56b4e9", "crash": "#e69f00"}  # Okabe-Ito
NAME = {"dark": "no lights", "random": "random", "traffic": "most cars x\npedestrians", "crash": "most past\nstrikes"}


def _map(ax, geo):
    ax.set_facecolor(BG)
    ax.add_collection(LineCollection([np.asarray(p) for p in geo.link_pts], colors=GRID, linewidths=0.9))
    p = np.concatenate([np.asarray(q) for q in geo.link_pts])
    ax.set_xlim(p[:, 0].min() - 20, p[:, 0].max() + 20)
    ax.set_ylim(p[:, 1].min() - 20, p[:, 1].max() + 20)
    ax.set_aspect("equal")
    ax.set_axis_off()


def figure(out="docs/img/lights.png"):
    from xnet import network as NW
    tr, d = json.load(open("results/lights/train.json")), json.load(open("results/lights/lights.json"))
    rows, tests = d["rows"], d["tests"]
    _, geo, _ = NW.build("oakland")
    xy = np.asarray(geo.leg_xy).mean(1)
    fig = plt.figure(figsize=(11.5, 5.4), facecolor=BG)
    a0, a1 = fig.add_axes([0.01, 0.04, 0.46, 0.72]), fig.add_axes([0.56, 0.13, 0.42, 0.62])
    _map(a0, geo)
    s, ix = np.asarray(rows["dark"]["strikes_per_leg"]), np.asarray(tr["plans"]["crash"])
    a0.scatter(xy[ix, 0], xy[ix, 1], s=46, color=COL["crash"], alpha=0.75, lw=0, zorder=3)
    on = s > 0
    a0.scatter(xy[on, 0], xy[on, 1], s=8 + 16 * s[on], facecolors="none", edgecolors=FG, lw=1.0, zorder=4)
    a0.set_title(f"orange: the {d['k']} crosswalks lit by the past-strikes plan\nwhite rings: strikes in the dark test copies (area = count)",
                 color=MUTED, fontsize=9, loc="left")
    _style(a1)
    a1.set_axisbelow(True)
    top = 0.0
    for i, a in enumerate(COL):
        k, x = rows[a]["strikes"], rows[a]["veh_km"] / 1000
        lo, hi = poisson_ci(k, x)
        a1.bar(i, k / x, color=COL[a], width=0.62)
        a1.plot([i, i], [lo, hi], color=FG, lw=1.4)
        a1.text(i, hi + 0.05, f"{k / x:.2f}\n(k = {k})", ha="center", va="bottom", color=FG, fontsize=9)
        top = max(top, hi)
    a1.set_xticks(range(4), [NAME[a] for a in COL], color=MUTED, fontsize=9.5)
    a1.set_ylabel("pedestrian strikes per 1000 vehicle-km", color=MUTED)
    a1.set_ylim(0, top * 1.25)
    h, t = tests["H1_crash_vs_random"], tests["S1_crash_vs_traffic"]
    fig.text(0.01, 0.94, f"Light {d['k']} of {d['legs']} crosswalks: which ones?", color=FG, fontsize=14, weight="bold")
    fig.text(0.01, 0.855, f"H1, past-strikes plan vs random plan: RR {h['RR']:.2f} (95% {h['lo']:.2f} to {h['hi']:.2f}), p {h['p']:.2g};  "
             f"vs most cars x pedestrians: RR {t['RR']:.2f} ({t['lo']:.2f} to {t['hi']:.2f})\n"
             f"Oakland at night, 30 m pedestrian sight, {rows['dark']['copies']} copies x {d['seconds']:.0f} s per plan, plans from seed "
             f"{tr['seed']}, tested on seed {d['seed']}; whiskers: 95% Poisson", color=MUTED, fontsize=8.8)
    fig.savefig(out, dpi=110, facecolor=BG)
    plt.close(fig)
    print("wrote", out)


def gif(out="docs/img/lights.gif", copies=24, seconds=480.0, seed=24, step=10.0):
    """Two cities from the same random keys, dark and lit by the past-strikes plan: strikes pile up on the map."""
    from matplotlib.animation import FuncAnimation, PillowWriter
    from avlab import lights as LT
    from xnet import network as NW
    tr = json.load(open("results/lights/train.json"))
    lit = np.zeros((1, tr["legs"]), bool)
    lit[0, tr["plans"]["crash"]] = True
    runs = {}
    for name, p in (("dark", 0), ("crash", 1)):
        net, rows, _, _ = LT.simulate([p] * copies, seed, seconds, 120.0, lit)
        ok = rows["role"] == 4
        runs[name] = (rows["t"][ok] - 120.0, LT.leg_of_track(net, rows["trk"][ok]))
    _, geo, _ = NW.build("oakland")
    xy = np.asarray(geo.leg_xy).mean(1)
    fig, axs = plt.subplots(1, 2, figsize=(10.4, 6.0), facecolor=BG)
    fig.subplots_adjust(0.01, 0.07, 0.99, 0.80, wspace=0.03)
    arts = {}
    for ax, name, ttl in zip(axs, runs, ("no lights", f"{tr['k']} lit crosswalks (past-strikes plan)")):
        _map(ax, geo)
        if name == "crash":
            ax.scatter(xy[lit[0], 0], xy[lit[0], 1], s=60, color=COL["crash"], alpha=0.6, lw=0)
        arts[name] = (ax.scatter([], [], facecolors="none", edgecolors="#ff7b72", lw=1.6, zorder=5),
                      ax.set_title(ttl, color=COL[name] if name == "crash" else FG, fontsize=11, weight="bold"), ttl)
    fig.text(0.01, 0.945, "Pedestrian strikes over 8 minutes at night, without and with lights", color=FG, fontsize=13, weight="bold")
    fig.text(0.01, 0.895, f"{copies} copies of Oakland overlaid; both cities start from the same random keys; drivers see pedestrians within 30 m "
             "unless the crosswalk is lit", color=MUTED, fontsize=8.5)
    fig.text(0.01, 0.02, "orange: lit crosswalk   red ring: pedestrian strikes so far (area = count)", color=MUTED, fontsize=8.5)
    n = int(seconds / step)

    def draw(i):
        t = min(i + 1, n) * step
        for name, (sc, ti, ttl) in arts.items():
            tt, leg = runs[name]
            c = np.bincount(leg[tt <= t], minlength=len(xy))
            sc.set_offsets(xy[c > 0] if (c > 0).any() else np.zeros((0, 2)))
            sc.set_sizes(20.0 + 40.0 * c[c > 0])
            ti.set_text(f"{ttl}: {int((tt <= t).sum())} strikes in {t / 60:.1f} min")
        return []

    FuncAnimation(fig, draw, frames=n + 12).save(out, writer=PillowWriter(fps=10), dpi=70, savefig_kwargs={"facecolor": BG})
    plt.close(fig)
    print("wrote", out, {k: len(v[0]) for k, v in runs.items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gif", action="store_true")
    a = ap.parse_args()
    figure()
    if a.gif:
        gif()


if __name__ == "__main__":
    main()
