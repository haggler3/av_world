"""Figure and GIF for `avlab.fogbank`.

    python -m avlab.fogbank_plot          # docs/img/fogbank.png from results/fogbank/fogbank.json
    python -m avlab.fogbank_plot --gif    # also docs/img/fogbank.gif: clear vs fog bank, same seed, fogged streets shaded
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402

BG, FG, MUTED, GRID = "#0d1117", "#e6edf3", "#8b949e", "#30363d"
COL = {"clear": "#56b4e9", "bank": "#e69f00"}  # Okabe-Ito
FOG = "#c9d1d9"


def _style(ax):
    ax.set_facecolor(BG)
    ax.tick_params(colors=MUTED)
    for s in ax.spines.values():
        s.set_color(GRID)
    ax.grid(color=GRID, lw=0.6, axis="y")


def _fog_lines(geo, mask):
    return [np.asarray(geo.link_pts[i]) for i in np.nonzero(mask)[0]]


def figure(path="results/fogbank/fogbank.json", out="docs/img/fogbank.png"):
    from examples._common import poisson_ci
    from xnet import network as NW
    from xnet import sim as X
    d = json.load(open(path))
    c, an, su = d["counts"], d["analysis"], d["setup"]
    fig = plt.figure(figsize=(12, 4.8), facecolor=BG)
    a0 = fig.add_axes([0.01, 0.06, 0.30, 0.68])
    a1 = fig.add_axes([0.37, 0.12, 0.25, 0.60])
    a2 = fig.add_axes([0.78, 0.12, 0.20, 0.60])
    # map: fogged links and crash sites of the bank arm
    net, geo, _ = NW.build("oakland")
    mask = X.patch_links(net, su["share"], seed=su["mask_seed"])
    a0.set_facecolor(BG)
    a0.add_collection(LineCollection([np.asarray(p) for p in geo.link_pts], colors=GRID, linewidths=0.8))
    a0.add_collection(LineCollection(_fog_lines(geo, mask), colors=FOG, linewidths=2.2, alpha=0.8))
    fast = mask & (np.asarray(net["link_v"]) * 3.6 > 45)
    a0.add_collection(LineCollection(_fog_lines(geo, fast), colors=COL["bank"], linewidths=3.2))
    a0.autoscale()
    a0.text(0.0, -0.02, "orange: fogged links with a 56-64 km/h limit", color=COL["bank"], transform=a0.transAxes,
            fontsize=8.5, va="top")
    a0.set_aspect("equal")
    a0.axis("off")
    a0.set_title("fog bank (light grey): half the street length", color=FG, fontsize=10, loc="left")
    # rates by region and arm
    regs = [("F", "fogged streets"), ("C", "clear streets")]
    for j, (reg, lab) in enumerate(regs):
        for k, arm in enumerate(("clear", "bank")):
            kk, t = c[arm][reg]
            r = 1000 * kk / t
            lo, hi = poisson_ci(kk, t / 1000)
            x = j + (k - 0.5) * 0.32
            a1.errorbar(x, r, yerr=[[r - lo], [hi - r]], color=COL[arm], marker="o", ms=8, lw=2, capsize=4)
            a1.annotate(f"{kk}", (x, hi), textcoords="offset points", xytext=(0, 4), ha="center", color=FG, fontsize=8)
    a1.set_xticks([0, 1], [r[1] for r in regs])
    a1.set_xlim(-0.6, 1.6)
    _style(a1)
    a1.set_ylim(0, None)
    a1.set_ylabel("crashes per 1000 vehicle-hours", color=MUTED)
    a1.set_title("crash rate by street (95 % interval)", color=FG, fontsize=10, loc="left")
    a1.text(0.98, 0.97, "clear city", color=COL["clear"], transform=a1.transAxes, ha="right", va="top", fontsize=9)
    a1.text(0.98, 0.90, "fog bank", color=COL["bank"], transform=a1.transAxes, ha="right", va="top", fontsize=9)
    # rate ratios
    ex = d.get("exploratory_by_speed", {})
    rows = [(an["H1_fogged_links"], "fogged streets\n(H1)"), (an["S1_spill_clear_links"], "clear streets\n(spill-over)"),
            (an["S2_whole_city"], "whole city")]
    if ex:
        rows += [(ex["fast"], f"fogged, limit 56-64\n({ex['fast']['links']} links, post hoc)"),
                 (ex["slow"], f"fogged, limit 40\n({ex['slow']['links']} links, post hoc)")]
    keys = rows
    for i, (h, lab) in enumerate(rows):
        a2.errorbar(h["rr"], i, xerr=[[h["rr"] - h["lo"]], [h["hi"] - h["rr"]]], color=COL["bank"], marker="o", ms=7, lw=2, capsize=4)
        a2.text(h["hi"] * 1.08, i, f"{h['rr']:.2f}, p {h['p']:.2g}", va="center", color=FG, fontsize=8)
    a2.axvline(1, color=MUTED, lw=1, ls="--")
    a2.set_xscale("log")
    a2.set_yticks(range(len(rows)), [k[1] for k in rows], fontsize=8)
    a2.set_ylim(len(rows) - 0.4, -0.6)
    if ex:
        a2.axhline(2.5, color=GRID, lw=1)
    xs = [h["lo"] for h, _ in rows] + [h["hi"] for h, _ in rows]
    a2.set_xlim(min(xs) * 0.7, max(xs) * 4)
    _style(a2)
    a2.grid(color=GRID, lw=0.6, axis="x")
    a2.set_xlabel("rate ratio, fog bank / clear", color=MUTED)
    a2.set_title("rate ratio (95 % interval)", color=FG, fontsize=10, loc="left")
    h = an["H1_fogged_links"]
    fig.text(0.01, 0.95, f"Fog banks: 40 m sight on half of Oakland's streets raises crashes there {h['rr']:.2f}x "
             f"({h['lo']:.2f} to {h['hi']:.2f}), p = {h['p']:.2g}", color=FG, fontsize=12.5, weight="bold")
    fig.text(0.01, 0.895, f"{su['copies']} copies per arm, 600 s each, all-human calibrated drivers, seed {su['seed']}; "
             "crashes and vehicle-hours split by the street they happen on", color=MUTED, fontsize=8.5)
    fig.savefig(out, dpi=110, facecolor=BG)
    print("wrote", out)


def gif(out="docs/img/fogbank.gif", sight=40.0, seconds=30.0, seed=10, copy=102, t_crash=206.2, E=192, r=40.0, mask=None,
        title="Fog on half the streets: same city, same seed", fallback_link=448, limits=(), panels=None, extra=None, subtitle=None):
    """Replay copy `copy` of the 2026-12-10 run (its random key is split(PRNGKey(seed), E)[copy]) from 20 s before the
    crash at t_crash, once in the fog bank and once in a clear city with the same key. No rerouting, as in the run.
    limits: ((mask, kmh), ...) speed limit changes in both panels (avlab.linkmask.set_limit), as in fogbank.run.
    panels: optional ((name, behaviour overrides, title, colour), ...) for two panels (default: clear city, fog bank); the
    zoom follows the last panel. extra: optional dict added to the network (e.g. {"link_vsl": mask})."""
    import jax
    from examples import _common as C
    from xnet import network as NW
    from xnet import render as R
    from xnet import sim as X
    net, geo, info = NW.build("oakland")
    mask = X.patch_links(net, 0.5, seed=0) if mask is None else np.asarray(mask, bool)
    netf = dict(net) | {"link_fog": mask} | (extra or {})
    if panels is None:
        panels = (("clear", {}, "clear city", COL["clear"]),
                  ("bank", dict(sight=sight), f"fog bank: {sight:.0f} m sight on shaded streets", COL["bank"]))
    names = [p[0] for p in panels]
    if limits:
        from avlab import linkmask as LM
        for lm, kmh in limits:
            netf = LM.set_limit(netf, lm, kmh)
    frames = {}
    for arm, bkw, _, _ in panels:
        sim = X.Sim(netf, n_slots=1024, n_envs=1, beh=C.calibrated(**bkw), seed=seed,
                    reroute_s=0.0)
        key = jax.random.split(jax.random.PRNGKey(seed), E)[copy]
        sim.st = jax.vmap(X.reset, in_axes=(0, None, None))(key[None], sim.net, 1024)
        sim.run(round(t_crash - 20.0, 1))
        frames[arm] = sim.run(seconds, record=(0, 2))
    tracks = R.Tracks(net, geo)
    # zoom on the first new wreck of the bank run that lies on a fogged link (else on a fog edge junction)
    s0, s1 = frames[names[-1]][0], frames[names[-1]][-1]
    new = np.nonzero(s1.alive & (s1.wreck_t > 0) & ~(s0.alive & (s0.wreck_t > 0)))[0]
    L = len(net["link_len"])
    on_fog = [k for k in new if s1.trk[k] < 2 * L and mask[s1.trk[k] // 2]]
    if on_fog:
        k = on_fog[0]
        x, y, _ = tracks.pose(s1.trk[[k]], s1.s[[k]], s1.length[[k]])
        centre = np.array([x[0], y[0]])
    else:
        centre = np.asarray(geo.link_pts[fallback_link])[-1]  # the Fifth Avenue crossing where most fog-bank strikes happened
    mp, heads = R.Map(net, geo, info), R.signal_heads(net, geo)
    fig, axs = plt.subplots(1, 2, figsize=(10.4, 6.0), facecolor=BG)
    fig.subplots_adjust(0.01, 0.07, 0.99, 0.84, wspace=0.03)
    huds = []
    for ax, (arm, bkw, ptitle, pcol) in zip(axs, panels):
        ax.set_facecolor(R.GROUND)
        mp.draw(ax, detail=True, labels=False)
        if bkw.get("sight", 0.0) > 0:
            ax.add_collection(LineCollection(_fog_lines(geo, mask), colors=FOG, linewidths=16, alpha=0.28, zorder=1.5))
        ax.set_xlim(centre[0] - r, centre[0] + r)
        ax.set_ylim(centre[1] - r, centre[1] + r)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color(pcol)
            sp.set_linewidth(2.5)
        ax.set_title(ptitle, color=pcol, fontsize=11, weight="bold")
        huds.append(ax.text(0.02, 0.02, "", transform=ax.transAxes, color=FG, fontsize=9,
                            bbox=dict(facecolor=BG, alpha=0.75, edgecolor="none")))
    fig.text(0.01, 0.955, title, color=FG, fontsize=13, weight="bold")
    fig.text(0.01, 0.905, subtitle or f"copy {copy} of the {E // 2}-copy run replayed from 20 s before a crash on a fogged street; "
             "counters are city-wide since the clip began; 4x real time", color=MUTED, fontsize=8.5)
    fig.text(0.01, 0.015, "pastel: cars   green: cyclist   pink dots: pedestrians   red outline: crash   grey haze: fogged street",
             color=MUTED, fontsize=8)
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
            hud.set_text(f"t = {float(st.t - frames[arm][0].t):4.1f} s   crashes {int(sum(d[k] for k in X.CRASH_NAMES))}")
        return []

    FuncAnimation(fig, draw, frames=list(range(len(frames[names[-1]])))).save(
        out, writer=PillowWriter(fps=10), dpi=72, savefig_kwargs={"facecolor": BG})
    plt.close(fig)
    for arm in frames:
        d = dict(zip(X.METRICS, np.asarray(frames[arm][-1].m) - np.asarray(frames[arm][0].m)))
        print(f"{arm}: crashes in the clip {int(sum(d[k] for k in X.CRASH_NAMES))}; zoomed on fog crash: {bool(on_fog)}")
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
