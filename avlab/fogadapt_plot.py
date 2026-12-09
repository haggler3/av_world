"""Figure and GIF for `avlab.fogadapt`.

    python -m avlab.fogadapt_plot          # docs/img/fogadapt.png from results/fogadapt/fogadapt.json
    python -m avlab.fogadapt_plot --gif    # also docs/img/fogadapt.gif: one Oakland copy in 20 m fog, c = 0 vs c = 1, same seed
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402

BG, FG, MUTED, GRID = "#0d1117", "#e6edf3", "#8b949e", "#30363d"
# Okabe-Ito: clear, fog, half, full
COL = {"clear": "#56b4e9", "fog": "#e69f00", "half": "#cc79a7", "full": "#009e73"}
LAB = {"clear": "clear", "fog": "40 m fog\nc = 0", "half": "40 m fog\nc = 0.5", "full": "40 m fog\nc = 1"}


def _style(ax):
    ax.set_facecolor(BG)
    ax.tick_params(colors=MUTED)
    for s in ax.spines.values():
        s.set_color(GRID)
    ax.grid(color=GRID, lw=0.6, axis="y")


def figure(path="results/fogadapt/fogadapt.json", out="docs/img/fogadapt.png"):
    from examples._common import poisson_ci
    d = json.load(open(path))
    rows, an = d["rows"], d["analysis"]
    names = ["clear", "fog", "half", "full"]
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(12, 4.3), facecolor=BG, gridspec_kw=dict(width_ratios=[1.2, 1, 1]))
    fig.subplots_adjust(0.06, 0.14, 0.98, 0.72, wspace=0.34)
    for ax in (a1, a2, a3):
        _style(ax)
    x = np.arange(4)
    rate = np.array([1000 * rows[n]["crashes"] / rows[n]["veh_h"] for n in names])
    ci = np.array([poisson_ci(rows[n]["crashes"], rows[n]["veh_h"] / 1000) for n in names])
    for i, n in enumerate(names):
        a1.errorbar(x[i], rate[i], yerr=[[rate[i] - ci[i, 0]], [ci[i, 1] - rate[i]]], color=COL[n], marker="o", ms=8,
                    lw=2, capsize=4)
        a1.annotate(f"{rows[n]['crashes']} crashes", (x[i], ci[i, 1]), textcoords="offset points", xytext=(0, 5),
                    ha="center", color=FG, fontsize=8)
    a1.set_xticks(x, [LAB[n] for n in names], fontsize=8.5)
    a1.set_ylim(0, ci[:, 1].max() * 1.2)
    a1.set_xlim(-0.5, 3.5)
    a1.set_ylabel("crashes per 1000 vehicle-hours", color=MUTED)
    a1.set_title("crash rate (95 % interval)", color=FG, fontsize=11, loc="left")
    # crash types: pedestrian vs the rest
    ped = np.array([rows[n]["by_type"]["pedestrian"] for n in names])
    rest = np.array([rows[n]["crashes"] for n in names]) - ped
    a2.bar(x, ped, color=[COL[n] for n in names], width=0.6)
    a2.bar(x, rest, bottom=ped, color=[COL[n] for n in names], width=0.6, alpha=0.4, hatch="//", edgecolor=BG)
    for i in range(4):
        if ped[i] >= 5:
            a2.text(x[i], ped[i] / 2, f"{ped[i]}", ha="center", va="center", color=BG, fontsize=8, weight="bold")
        if rest[i] > 0:
            a2.text(x[i], ped[i] + rest[i] / 2, f"{rest[i]}", ha="center", va="center", color=FG, fontsize=8)
        if 0 < ped[i] < 5:
            a2.text(x[i] + 0.34, ped[i], f"{ped[i]}", ha="left", va="center", color=FG, fontsize=8)
    a2.set_xticks(x, [LAB[n] for n in names], fontsize=8.5)
    a2.set_ylabel("crashes (48 copies x 600 s)", color=MUTED)
    a2.set_title("solid: pedestrian, hatched: other", color=FG, fontsize=11, loc="left")
    sp = np.array([rows[n]["speed_kmh"] for n in names])
    a3.bar(x, sp, color=[COL[n] for n in names], width=0.6)
    for i in range(4):
        a3.text(x[i], sp[i] + 0.3, f"{sp[i]:.1f}", ha="center", color=FG, fontsize=8)
    a3.set_ylim(0, sp.max() * 1.2)
    a3.set_xticks(x, [LAB[n] for n in names], fontsize=8.5)
    a3.set_ylabel("mean speed, all vehicles [km/h]", color=MUTED)
    a3.set_title("speed cost", color=FG, fontsize=11, loc="left")
    h = an["H1_full_vs_fog"]
    fig.suptitle(f"Drivers who slow in fog: full adaptation vs none at 40 m sight, RR = {h['RR']:.2f} "
                 f"({h['lo']:.2f} to {h['hi']:.2f}), p = {h['p']:.2g}", color=FG, fontsize=12, x=0.06, ha="left", y=0.96)
    fig.text(0.06, 0.885, "Oakland, all-human calibrated drivers, seed 9. c = share of the way from the desired speed down to "
             "v_sd = b (sqrt(1 + 2 s / b) - 1),\nthe speed that stops within sight s after 1 s at comfortable braking b",
             color=MUTED, fontsize=8.5, va="top")
    fig.savefig(out, dpi=110, facecolor=BG)
    print("wrote", out)


def gif(out="docs/img/fogadapt.gif", sight=20.0, seconds=40.0, seed=4):
    from examples import _common as C
    from xnet import network as NW
    from xnet import render as R
    from xnet import sim as X
    net, geo, info = NW.build("oakland")
    frames = {}
    for c in (0.0, 1.0):
        sim = X.Sim(net, n_slots=1024, n_envs=1, beh=C.calibrated(sight=sight, fog_adapt=c), seed=seed)
        sim.run(120.0)
        frames[c] = sim.run(seconds, record=(0, 2))
    # zoom on the first wreck of the no-adaptation run that is not a wreck at the start of the clip
    s0, s1 = frames[0.0][0], frames[0.0][-1]
    new = np.nonzero(s1.alive & (s1.wreck_t > 0) & ~(s0.alive & (s0.wreck_t > 0)))[0]
    tracks = R.Tracks(net, geo)
    if len(new):
        k = new[0]
        x, y, _ = tracks.pose(s1.trk[[k]], s1.s[[k]], s1.length[[k]])
        centre = np.array([x[0], y[0]])
    else:
        centre = geo.node_xy[np.nonzero(net["node_signal"])[0][0]]
    r = 45.0
    mp, heads = R.Map(net, geo, info), R.signal_heads(net, geo)
    fig, axs = plt.subplots(1, 2, figsize=(10.4, 6.0), facecolor=BG)
    fig.subplots_adjust(0.01, 0.07, 0.99, 0.84, wspace=0.03)
    huds = []
    for ax, c in zip(axs, (0.0, 1.0)):
        ax.set_facecolor(R.GROUND)
        mp.draw(ax, detail=True, labels=False)
        ax.set_xlim(centre[0] - r, centre[0] + r)
        ax.set_ylim(centre[1] - r, centre[1] + r)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color(COL["fog" if c == 0 else "full"])
            sp.set_linewidth(2.5)
        ax.set_title("no speed adaptation (c = 0)" if c == 0 else "slow to stop within sight (c = 1)",
                     color=COL["fog" if c == 0 else "full"], fontsize=11, weight="bold")
        huds.append(ax.text(0.02, 0.02, "", transform=ax.transAxes, color=FG, fontsize=9,
                            bbox=dict(facecolor=BG, alpha=0.75, edgecolor="none")))
    fig.text(0.01, 0.955, f"Fog, {sight:.0f} m sight for human drivers: same city, same seed", color=FG, fontsize=13,
             weight="bold")
    fig.text(0.01, 0.905, "zoomed on the first new crash of the left run; counters are city-wide since the clip began; 4x real time",
             color=MUTED, fontsize=8.5)
    fig.text(0.01, 0.015, "pastel: cars   blue: AV   green: cyclist   pink dots: pedestrians   red outline: crash or breakdown",
             color=MUTED, fontsize=8)
    arts = []

    def draw(i):
        nonlocal arts
        for a_ in arts:
            a_.remove()
        arts = []
        for ax, hud, c in zip(axs, huds, (0.0, 1.0)):
            st = frames[c][i]
            arts += R.snapshot_artists(ax, net, geo, tracks, st, True, heads)
            d = dict(zip(X.METRICS, st.m - frames[c][0].m))
            nv = int(st.alive.sum())
            sp = 3.6 * float((st.v * st.alive).sum() / max(nv, 1))
            hud.set_text(f"t = {float(st.t - frames[c][0].t):4.1f} s   crashes {int(sum(d[k] for k in X.CRASH_NAMES))}   "
                         f"mean speed {sp:4.1f} km/h")
        return []

    FuncAnimation(fig, draw, frames=list(range(len(frames[0.0])))).save(
        out, writer=PillowWriter(fps=10), dpi=72, savefig_kwargs={"facecolor": BG})
    plt.close(fig)
    for c in frames:
        d = dict(zip(X.METRICS, np.asarray(frames[c][-1].m) - np.asarray(frames[c][0].m)))
        print(f"fog_adapt {c}: crashes in the clip {int(sum(d[k] for k in X.CRASH_NAMES))}")
    print("wrote", out)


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
