"""Figure and GIF for `avlab.foggap` (fog hides arriving cross traffic at junctions).

    python -m avlab.foggap_plot          # docs/img/foggap.png from results/foggap/foggap.json
    python -m avlab.foggap_plot --gif    # also docs/img/foggap.gif: the same moment with sight_gap off and on
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402

from avlab.fogbank_plot import BG, FG, GRID, MUTED, _style  # noqa: E402

COL = {"clear": "#56b4e9", "fog": "#e69f00", "fog+gap": "#cc79a7"}  # Okabe-Ito
LABEL = {"clear": "clear", "fog": "fog 30 m\n(gap check sees all)", "fog+gap": "fog 30 m\n(gap check limited)"}


def figure(path="results/foggap/foggap.json", out="docs/img/foggap.png"):
    from scipy import stats
    d = json.load(open(path))
    rows, tests = d["rows"], d["tests"]
    fig, axs = plt.subplots(1, 2, figsize=(10.0, 4.6), facecolor=BG)
    fig.subplots_adjust(0.08, 0.2, 0.98, 0.8, wspace=0.3)
    for ax, key, ttl in zip(axs, ("junction", "crashes"), ("junction crossing crashes (angle + left-turn)", "all crashes")):
        _style(ax)
        for i, arm in enumerate(rows):
            r = rows[arm]
            k, t = r[key], r["veh_h"] / 1000
            lo = stats.chi2.ppf(0.025, 2 * k) / 2 / t if k > 0 else 0.0
            hi = stats.chi2.ppf(0.975, 2 * k + 2) / 2 / t
            ax.bar(i, k / t, color=COL[arm], width=0.62)
            ax.plot([i, i], [lo, hi], color=FG, lw=1.4)
            ax.text(i, hi * 1.02 + 0.2, f"{k / t:.1f}\n(k = {k})", ha="center", va="bottom", color=FG, fontsize=9)
        ax.set_xticks(range(len(rows)), [LABEL[a] for a in rows], color=MUTED, fontsize=9)
        ax.set_ylabel("per 1000 vehicle-hours", color=MUTED)
        ax.set_title(ttl, color=FG, fontsize=10.5)
        ax.set_ylim(0, ax.get_ylim()[1] * 1.25)
    h1 = tests["H1_junction_gap_vs_fog"]
    fig.text(0.01, 0.94, "Fog at junctions: drivers who cannot see cross traffic beyond 30 m", color=FG, fontsize=13, weight="bold")
    fig.text(0.01, 0.875, f"junction crashes, limited vs full gap check: RR {h1['RR']:.2f} (95% {h1['lo']:.2f} to {h1['hi']:.2f}), "
             f"p {h1['p']:.2g}; Oakland, {rows['fog']['copies']} copies x {d['seconds']:.0f} s per arm; bars: 95% Poisson intervals",
             color=MUTED, fontsize=8.5)
    fig.savefig(out, dpi=110, facecolor=BG)
    plt.close(fig)
    print("wrote", out)


def gif(out="docs/img/foggap.gif", sight=30.0, seed=16, copies=8, chunk=20.0, budget=900.0, r=38.0, pre=12.0, seconds=18.0,
        arms=None, titles=None, colors=None, heading="Fog at a junction: the same moment, two gap checks", keys=None,
        what="junction crashes", event="a crossing crash"):
    """Hunt a junction crossing crash in fog with the limited gap check, then replay the same copy from `pre` s before the
    chunk's crash in two panels from one shared state: gap check sees all (left) and gap check limited to sight (right).
    `arms` (optional) is {left name: Behaviour overrides, right name: overrides}; the crash is hunted in the right arm and
    kept only if the left arm, from the same state, has none in that chunk."""
    import jax
    from examples import _common as C
    from xnet import network as NW
    from xnet import render as R
    from xnet import sim as X
    from avlab.foggap import JUNCTION
    JUNCTION = tuple(keys or JUNCTION)  # the crash types hunted and counted (default: angle + left-turn)
    net, geo, info = NW.build("oakland")
    idx = [X.METRICS.index(k) for k in JUNCTION]
    arms = arms or {"fog": dict(sight=sight), "fog+gap": dict(sight=sight, sight_gap=1.0)}
    names = tuple(arms)
    beh = {a: C.calibrated(**kw) for a, kw in arms.items()}
    col = colors or COL
    hunt = X.Sim(net, n_envs=copies, beh=beh[names[1]], seed=seed, reroute_s=0)
    hunt.run(90.0)
    found = None
    for _ in range(int(budget / chunk)):
        snap = hunt.st
        hunt.run(chunk)
        hit = np.nonzero(np.asarray(hunt.st.m)[:, idx].sum(1) > np.asarray(snap.m)[:, idx].sum(1))[0]
        if len(hit):  # keep a crash that does not happen with the full gap check (same state, same chunk)
            ref = X.Sim(net, n_envs=copies, beh=beh[names[0]], seed=seed, reroute_s=0)
            ref.st = snap
            ref.run(chunk)
            only = [e for e in hit if np.asarray(ref.st.m)[e, idx].sum() == np.asarray(snap.m)[e, idx].sum()]
            if only:
                found = (snap, int(only[0]))
                break
    assert found is not None, f"no {what[:-1]} found"
    snap, e = found
    frames = {}
    for arm in names:
        sim = X.Sim(net, n_envs=copies, beh=beh[arm], seed=seed, reroute_s=0)
        sim.st = snap
        frames[arm] = sim.run(chunk + 6.0, record=(e, 2))
    # the crash in the limited arm: first frame with a new junction crash; clip from `pre` s before it
    mj = np.array([f.m[idx].sum() for f in frames[names[1]]])
    i_c = int(np.argmax(mj > mj[0]))
    i0 = max(i_c - int(pre / 0.4), 0)
    n = min(int(seconds / 0.4), len(frames[names[0]]) - i0, len(frames[names[1]]) - i0)
    frames = {a: f[i0:i0 + n] for a, f in frames.items()}
    tracks = R.Tracks(net, geo)
    s0, s1 = frames[names[1]][0], frames[names[1]][-1]
    new = np.nonzero(s1.alive & (s1.wreck_t > 0) & ~(s0.alive & (s0.wreck_t > 0)))[0]
    x, y, _ = tracks.pose(s1.trk[new[:1]], s1.s[new[:1]], s1.length[new[:1]])
    centre = np.array([x[0], y[0]])
    mp, heads = R.Map(net, geo, info), R.signal_heads(net, geo)
    fig, axs = plt.subplots(1, 2, figsize=(10.4, 6.0), facecolor=BG)
    fig.subplots_adjust(0.01, 0.07, 0.99, 0.84, wspace=0.03)
    huds = []
    titles = titles or (f"fog {sight:.0f} m, gap check sees all cross traffic", f"fog {sight:.0f} m, gap check sees only {sight:.0f} m")
    for ax, arm, ptitle in zip(axs, names, titles):
        ax.set_facecolor(R.GROUND)
        mp.draw(ax, detail=True, labels=False)
        ax.add_patch(plt.Circle(centre, sight, fill=False, ls="--", lw=1.2, color=col[arm], zorder=6))
        ax.set_xlim(centre[0] - r, centre[0] + r)
        ax.set_ylim(centre[1] - r, centre[1] + r)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color(col[arm])
            sp.set_linewidth(2.5)
        ax.set_title(ptitle, color=col[arm], fontsize=11, weight="bold")
        huds.append(ax.text(0.02, 0.02, "", transform=ax.transAxes, color=FG, fontsize=9,
                            bbox=dict(facecolor=BG, alpha=0.75, edgecolor="none")))
    fig.text(0.01, 0.955, heading, color=FG, fontsize=13, weight="bold")
    fig.text(0.01, 0.905, f"one Oakland copy, both panels start from the same state {pre:.0f} s before {event} in the "
             "right panel; 4x real time", color=MUTED, fontsize=8.5)
    fig.text(0.01, 0.015, f"pastel: cars   green: cyclist   pink dots: pedestrians   red outline: crash   dashed circle: {sight:.0f} m "
             "around the crash point", color=MUTED, fontsize=8)
    arts = []

    def draw(i):
        nonlocal arts
        for a_ in arts:
            a_.remove()
        arts = []
        for ax, hud, arm in zip(axs, huds, names):
            st = frames[arm][i]
            arts += R.snapshot_artists(ax, net, geo, tracks, st, True, heads)
            d = dict(zip(X.METRICS, st.m - frames[arm][0].m))
            hud.set_text(f"t = {float(st.t - frames[arm][0].t):4.1f} s   {what} {int(sum(d[k] for k in JUNCTION))}")
        return []

    FuncAnimation(fig, draw, frames=list(range(n))).save(out, writer=PillowWriter(fps=10), dpi=64, savefig_kwargs={"facecolor": BG})
    plt.close(fig)
    for arm in frames:
        d = dict(zip(X.METRICS, np.asarray(frames[arm][-1].m) - np.asarray(frames[arm][0].m)))
        print(f"{arm}: {what} in the clip {int(sum(d[k] for k in JUNCTION))}")
    print("wrote", out, "copy", e)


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
