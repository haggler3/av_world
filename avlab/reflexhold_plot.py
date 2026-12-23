"""GIF and figure for avlab.reflexhold (a track hold that bridges reflex-sensor outages).

    python -m avlab.reflexhold_plot          # docs/img/reflexhold_cutin.gif: the scripted cut-in, reflex blind 1.6 s
    python -m avlab.reflexhold_plot --bench  # docs/img/reflexhold.png from results/reflexhold/reflexhold.json

The lane is the one of avlab.reflexfault_plot: the AV follows a leader 40 m ahead at 12 m/s; at t = 3 s a car cuts in 7 m
ahead at 5 m/s; when it enters the 10 m reflex range the reflex reads it once (0.2 s) and then goes blind for 1.6 s. Three AVs run the same IDM policy behind the
same 2.0 s delayed view; they differ only in how long they coast the last reflex reading. The outage is scripted.
"""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from avlab import latencyattr_plot as LAP  # noqa: E402
from avlab import reflexfault_plot as RFP  # noqa: E402
from avlab.patchyice_plot import BG, FG, GRID, MUTED  # noqa: E402
from avlab.sensornoise_plot import _obs  # noqa: E402

DT, L = LAP.DT, LAP.L
BLIND_S = 1.6
MODELS = {"no hold": (0.0, "#E69F00"), "0.4 s hold": (0.4, "#CC79A7"), "1.0 s hold": (1.0, "#56B4E9")}
ONSETS = [0.0, 0.2, 0.4, 0.6, 0.8]


def scripted(hold_s, blind_s=BLIND_S, onset_s=DT, T_total=9.0):
    """onset_s: start of the outage after the cut-in first enters reflex range (0 = blind on entry, nothing to hold)."""
    import jax
    import jax.numpy as jnp
    from avlab import reflexhold as RH
    from avlab import teb as T
    pol = jax.jit(lambda o, m: T.idm_policy_masked(o, None, m)[0])
    on = RH.Hold(hold_s=hold_s)
    off = RH.Hold(hold_s=hold_s, p_miss=0.999, burst_s=1e6)      # a burst that does not end by itself
    per = jax.jit(RH.perceive, static_argnums=3)
    t0 = None                                                    # first reflex reading of the cut-in; blind after it
    x, v, lx, cx, hit, rows = 0.0, 12.0, 40.0 + L, None, None, []
    mem = RH.init_mem_for(on)(1)
    for k in range(int(T_total / DT)):
        t = k * DT
        lx += 12.0 * DT
        if t >= LAP.CUT_T and cx is None:
            cx = x + L + LAP.CUT_GAP + L
        if cx is not None:
            cx += LAP.CUT_V * DT
        lead, lv = (cx, LAP.CUT_V) if cx is not None else (lx, 12.0)
        gap = lead - x - L
        if t0 is None and cx is not None and 0 < gap <= 10.0:
            t0 = t
        blind = t0 is not None and t0 + onset_s - 1e-6 <= t < t0 + onset_s + blind_s - 1e-6
        if blind:
            mem = mem._replace(miss=jnp.ones(1, bool))
        o, mem = per(jnp.asarray(_obs(v, 13.0, gap, lv))[None], jax.random.PRNGKey(k), mem, off if blind else on)
        u = float(pol(o, jnp.ones(1, bool))[0, 0])
        a = 3 * u if u >= 0 else 8 * u
        if hit is None and gap <= 0:
            hit = (t, v - lv)
        if hit is not None:
            a, v = 0.0, lv
        held = bool(blind and int(mem.age[0]) < 10 ** 6)
        rows.append(dict(t=t, x=x, v=v, lead=lx, cut=cx, gap=gap, seen=50 * float(o[0, 9]), shown=bool(o[0, 8] > 0.5),
                         blind=blind and not held, reflex=(not blind) and 0 < gap <= 10.0, held=held, hit=hit))
        v = max(v + a * DT, 0.0) if hit is None else v
        x += v * DT
    return rows


def cutin_gif(path="docs/img/reflexhold_cutin.gif", fps=10):
    from matplotlib.animation import FuncAnimation, PillowWriter
    names = list(MODELS)
    d = {nm: scripted(MODELS[nm][0]) for nm in names}
    n = len(d[names[0]])
    frames = list(range(n)) + [n - 1] * 12
    fig = plt.figure(figsize=(7.2, 4.4), facecolor=BG)
    ax = fig.add_axes([0.03, 0.12, 0.94, 0.62])
    fig.text(0.03, 0.94, "Coasting the last reflex reading through a 1.6 s outage", color=FG, fontsize=12, weight="bold")
    fig.text(0.03, 0.775, f"2.0 s delayed view + 10 m reflex. At t = {LAP.CUT_T:.0f} s a car (red) cuts in {LAP.CUT_GAP:.0f} m"
             f" ahead at {LAP.CUT_V:.0f} m/s;\nthe reflex reads it once inside 10 m, then is blind {BLIND_S} s.\nDashed box = where the AV"
             " believes its leader is. Blue ring = reflex reading; green ring = coasted track; grey = blind. IDM, no envelope.",
             color=MUTED, fontsize=7.5)

    def draw(k):
        ax.cla(); ax.set_facecolor(BG); ax.set_yticks([]); ax.set_ylim(-0.9, 4.5)
        x0 = d[names[0]][k]["x"] - 8
        ax.set_xlim(x0, x0 + 62)
        ax.tick_params(colors=MUTED, labelsize=8)
        ax.set_xlabel("position (m)", color=MUTED, fontsize=8, labelpad=1)
        for row, nm in enumerate(reversed(names)):
            r, c, y = d[nm][k], MODELS[nm][1], row * 1.55
            ax.plot([x0, x0 + 62], [y - 0.45, y - 0.45], color=GRID, lw=0.8)
            ax.add_patch(plt.Rectangle((r["lead"] - L, y - 0.3), L, 0.6, color="#8b949e", alpha=0.7))
            if r["cut"] is not None:
                ax.add_patch(plt.Rectangle((r["cut"] - L, y - 0.3), L, 0.6, color="#D55E00"))
            ax.add_patch(plt.Rectangle((r["x"] - L, y - 0.3), L, 0.6, color=c))
            if r["hit"] is None and (r["reflex"] or r["blind"] or r["held"]):
                ec = "#009E73" if r["held"] else ("#8b949e" if r["blind"] else "#56B4E9")
                ax.add_patch(plt.Rectangle((r["x"], y - 0.36), 10.0, 0.72, fill=False, lw=1.0, ec=ec,
                                           ls=":" if r["blind"] else "-"))
            ax.text(x0 + 1, y + 0.42, nm, color=c, fontsize=8, weight="bold")
            if r["hit"] is None and r["shown"]:
                ax.add_patch(plt.Rectangle((r["x"] + r["seen"], y - 0.3), L, 0.6, fill=False, ec=c, ls="--", lw=1.2))
            if r["hit"] is not None:
                ax.text(x0 + 31, y + 0.42, f"CONTACT at {r['hit'][1] * 3.6:.0f} km/h", color="#D55E00", fontsize=8.5,
                        weight="bold", ha="center")
            ax.text(x0 + 61, y + 0.42, f"gap {max(r['gap'], 0):5.1f} m  v {r['v']:4.1f} m/s", color=FG, fontsize=7.5, ha="right")
        ax.text(x0 + 31, 4.15, f"t = {d[names[0]][k]['t']:4.1f} s", color=FG, fontsize=9, ha="center", weight="bold")
        for s in ax.spines.values():
            s.set_color(GRID)
    FuncAnimation(fig, lambda i: draw(frames[i]), frames=len(frames)).save(path, writer=PillowWriter(fps=fps), dpi=72,
                                                                           savefig_kwargs={"facecolor": BG})
    return {nm: d[nm][-1]["hit"] for nm in names}


def bench_fig(src="results/reflexhold/reflexhold.json", path="docs/img/reflexhold.png"):
    res = json.load(open(src))
    cells = res["cells"]
    order = [("comp2.0", "2.0 s delay\nno reflex", "#E69F00"), ("rf10", "+ perfect\n10 m reflex", "#56B4E9"),
             ("fb", "+ reflex, 15 %\nmisses in 1 s\nbursts", "#CC79A7"), ("h04", "+ 0.4 s\nhold", "#009E73"),
             ("h10", "+ 1.0 s\nhold\n(32 copies)", "#009E73")]
    order = [o for o in order if o[0] in cells]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(8.4, 4.0), facecolor=BG, gridspec_kw=dict(width_ratios=[1.5, 1]))
    for i, (c, lab, col) in enumerate(order):
        r = cells[c]
        y = max(r["rate_per_h"], 1e-3)
        ax.bar(i, y, width=0.6, color=col)
        ax.plot([i, i], [max(r["ci"][0], 1e-3), r["ci"][1]], color=FG, lw=1.2)
        ax.text(i, r["ci"][1] * 1.3, f"{r['av_crash']:.0f}", color=col, fontsize=8.5, ha="center")
    ax.set_yscale("log"); ax.set_ylim(3e-3, 3)
    ax.set_xticks(range(len(order))); ax.set_xticklabels([o[1] for o in order], color=MUTED, fontsize=7.2)
    ax.set_ylabel("AV crashes per AV-hour (95 %)", color=MUTED, fontsize=8.5)
    ax.text(-0.4, 2.5, "numbers = AV crashes", color=MUTED, fontsize=7.5, va="top")
    bx.axhline(0, color=GRID, lw=0.8)
    for nm, (h, col) in MODELS.items():
        gaps = [max(min(r["gap"] for r in scripted(h, onset_s=o)), -1.0) for o in ONSETS]
        bx.plot(ONSETS, gaps, "o-", color=col, ms=3.5)
        bx.text(ONSETS[-1] + 0.04, gaps[-1] + {"no hold": 0, "0.4 s hold": -0.5, "1.0 s hold": 0.5}[nm], nm, color=col,
                fontsize=7.5, va="center")
    bx.text(0.03, -0.6, "blind on entry:\nnothing to hold", color="#D55E00", fontsize=7, va="top")
    bx.set_xlim(-0.05, 1.25); bx.set_ylim(-2.4, 8.5)
    bx.set_xlabel("1.6 s outage starts this long after the\ncut-in enters reflex range (s)", color=MUTED, fontsize=8)
    bx.set_ylabel("smallest gap (m)", color=MUTED, fontsize=8)
    bx.set_title("scripted cut-in (GIF at 0.2 s)", color=MUTED, fontsize=8.5)
    for a in (ax, bx):
        a.set_facecolor(BG); a.tick_params(colors=MUTED, labelsize=8)
        for sp in a.spines.values():
            sp.set_color(GRID)
    t = res["tests"].get("H1", {})
    fig.text(0.02, 0.95, "A track hold for a reflex sensor that drops out in bursts", color=FG, fontsize=11, weight="bold")
    if t:
        fig.text(0.02, 0.895, f"Oakland, half AVs, IDM, envelope off, 2.0 s delayed view, 600 s.  H1 1.0 s hold / no hold:"
                 f" RR {t['rr']:.2f} ({t['lo']:.2f}-{t['hi']:.2f}), p {t['p']:.2g}", color=MUTED, fontsize=7.2)
    fig.subplots_adjust(left=0.08, right=0.97, top=0.83, bottom=0.19, wspace=0.3)
    fig.savefig(path, dpi=110, facecolor=BG)


if __name__ == "__main__":
    if "--bench" in sys.argv:
        bench_fig()
    else:
        print(cutin_gif())
