"""GIF and figure for avlab.falsify.

    python -m avlab.falsify_plot          # docs/img/falsify_replay.gif: the lowest-score scenario CEM found (seed 1), replayed
    python -m avlab.falsify_plot --fig    # docs/img/falsify.png from results/falsify/falsify.json

The replay shows three followers in the same scenario on three copies of the lane: the AV under test (2.0 s delayed view
+ 10 m reflex), the reference driver started from the AV's state at the first hazard, and a clean-sensor AV.
"""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from avlab.patchyice_plot import BG, FG, GRID, MUTED  # noqa: E402

SRC = "results/falsify/falsify.json"
AVC, REFC, CLEANC, LEADC, RNDC = "#E69F00", "#009E73", "#56B4E9", "#8b949e", "#CC79A7"


def replay(theta):
    """Positions over time for the three followers and the cars in front, in the AV's scenario."""
    import jax.numpy as jnp
    from avlab import falsify as F
    from avlab import reflex as RF
    th = jnp.asarray([theta], jnp.float32)
    av = F.simulate(th, RF.Reflex(), return_traj=True)
    cl = F.simulate(th, RF.Reflex(delay_s=0.0, range_m=0.0), return_traj=True)
    tr, tc = av["traj"], cl["traj"]
    p = {k: float(v[0]) for k, v in F.decode(th).items()}
    t = np.arange(tr["gap"].shape[0]) * F.DT
    return dict(t=t, p=p, gap=np.asarray(tr["gap"][:, 0]), ref=np.asarray(tr["ref_gap1"][:, 0]),
                ref2=np.asarray(tr["ref_gap2"][:, 0]), clean=np.asarray(tc["gap"][:, 0]),
                seen=np.asarray(tr["seen"][:, 0]), v=np.asarray(tr["v"][:, 0]), vc=np.asarray(tc["v"][:, 0]),
                hit=bool(av["hit"][0]), impact=float(av["impact"][0]), t_h1=float(av["t_h1"][0]))


def gif(path="docs/img/falsify_replay.gif", seed=1, fps=10):
    from matplotlib.animation import FuncAnimation, PillowWriter
    d = json.load(open(SRC))
    theta = d["rows"][seed]["cem_worst_theta"]
    r = replay(theta)
    p = r["p"]
    t_hit = next((r["t"][k] for k in range(len(r["t"])) if r["gap"][k] <= 0), None)
    fig = plt.figure(figsize=(6.4, 3.6), dpi=80, facecolor=BG)
    fig.text(0.03, 0.93, "A crash the search found: AV with a 2 s delayed view + 10 m reflex", color=FG, fontsize=10.5,
             weight="bold")
    fig.text(0.03, 0.865, f"start {p['v']:.1f} m/s, {p['th']:.1f} s gap; leader brakes {p['b']:.1f} m/s² at "
             f"{p['tb']:.1f} s. Gap to the car in front, per follower:", color=MUTED, fontsize=8.5)
    ax = fig.add_axes([0.03, 0.08, 0.94, 0.72], facecolor=BG)
    lanes = [("AV under test (2 s delay + reflex)", r["gap"], AVC), ("reference driver (0.75 s, 7.6 m/s²)", r["ref"], REFC),
             ("clean-sensor AV", r["clean"], CLEANC)]
    xmax = max(30.0, float(np.max([g[:5].max() for _, g, _ in lanes])) + 8)

    def draw(k):
        ax.clear()
        ax.set_facecolor(BG)
        ax.set_xlim(-6, xmax)
        ax.set_ylim(-0.6, 3.0)
        ax.axis("off")
        for i, (nm, g, c) in enumerate(lanes):
            y = 2.2 - i * 1.0
            ax.plot([-6, xmax], [y - 0.32, y - 0.32], color=GRID, lw=0.8)
            gk = g[k] if not (i == 1 and r["t"][k] < r["t_h1"]) else r["gap"][k]
            ax.add_patch(plt.Rectangle((-4.5, y - 0.18), 4.5, 0.36, color=c))
            ax.add_patch(plt.Rectangle((max(gk, 0.0), y - 0.18), 4.5, 0.36, color=LEADC))
            if i == 0:
                ax.add_patch(plt.Rectangle((r["seen"][k], y - 0.24), 4.5, 0.48, fill=False, ec=FG, ls="--", lw=0.9))
                ax.add_patch(plt.Rectangle((0, y - 0.22), 10, 0.44, color=AVC, alpha=0.12, lw=0))
            lab = f"{nm}: gap {gk:5.1f} m" + ("  CONTACT" if gk <= 0 else "")
            ax.text(-5.8, y + 0.3, lab, color=c if gk > 0 else "#D55E00", fontsize=8.5, weight="bold")
        ax.text(-5.8, -0.5, f"t = {r['t'][k]:4.1f} s   dashed box = where the delayed view shows the car; "
                "shaded = 10 m reflex", color=MUTED, fontsize=7.5)
        return []

    K = len(r["t"]) if t_hit is None else min(len(r["t"]), int(t_hit / 0.2) + 15)
    anim = FuncAnimation(fig, draw, frames=range(0, K), blit=False)
    anim.save(path, writer=PillowWriter(fps=fps))
    plt.close(fig)
    return path, r


def figure(path="docs/img/falsify.png"):
    from avlab import falsify as F
    d = json.load(open(SRC))
    rows, s = d["rows"], d["summary"]
    cf = np.array([r["cem_fail"] for r in rows]); rf = np.array([r["rnd_fail"] for r in rows])
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(9.6, 4.2), dpi=110, facecolor=BG, gridspec_kw=dict(width_ratios=[1, 1.15]))
    for a in (ax, bx):
        a.set_facecolor(BG)
        a.tick_params(colors=MUTED, labelsize=8)
        for sp in a.spines.values():
            sp.set_color(GRID)
    order = np.argsort(cf)
    y = np.arange(len(rows))
    ax.hlines(y, np.minimum(cf, rf)[order] + 0.5, np.maximum(cf, rf)[order] + 0.5, color=GRID, lw=1)
    ax.scatter(rf[order] + 0.5, y, s=16, color=RNDC, zorder=3)
    ax.scatter(cf[order] + 0.5, y, s=16, color=AVC, zorder=3)
    ax.set_xscale("log")
    ax.set_xlabel("avoidable failures found in 1024 simulations (+0.5)", color=MUTED, fontsize=8.5)
    ax.set_ylabel("seed (sorted by CEM count)", color=MUTED, fontsize=8.5)
    ax.set_yticks([])
    ax.text(rf[order][-1] + 0.5, y[-1] + 1.2, "random", color=RNDC, fontsize=9, weight="bold", ha="center")
    ax.text(cf[order][-1] + 0.5, y[-1] + 1.2, "CEM", color=AVC, fontsize=9, weight="bold", ha="center")
    ax.set_ylim(-1, len(rows) + 2.5)
    ax.set_title(f"H1 failed: medians CEM {s['cem_fail_median']:.0f} vs random {s['rnd_fail_median']:.0f}, "
                 f"Wilcoxon p {s['p_H1_wilcoxon']:.2f}", color=FG, fontsize=9.5, loc="left")
    # failures in (speed, leader braking) from both searches
    import jax
    th_r, _, f_r = F.random_search(jax.random.PRNGKey(2000), None, 128, 8)
    th_c, _, f_c, _ = F.cem(jax.random.PRNGKey(1001), None)
    lo, hi = np.asarray(F.LO), np.asarray(F.HI)
    for th, f, c, nm in ((th_c, f_c, AVC, "CEM, seed 1"), (th_r, f_r, RNDC, "random, seed 0")):
        ph = lo + th * (hi - lo)
        bx.scatter(ph[~f, 0], ph[~f, 2], s=3, color=c, alpha=0.12, lw=0)
        bx.scatter(ph[f, 0], ph[f, 2], s=18, color=c, edgecolor=FG if c == RNDC else "none", lw=0.5)
    bx.set_xlabel("start speed v [m/s]", color=MUTED, fontsize=8.5)
    bx.set_ylabel("leader braking b [m/s²]", color=MUTED, fontsize=8.5)
    bx.set_title("where failures lie (big dots); small dots = all samples", color=FG, fontsize=9.5, loc="left")
    bx.text(6.2, 7.5, "CEM, seed 1", color=AVC, fontsize=8.5, weight="bold")
    bx.text(6.2, 6.9, "random, seed 0 (white rim)", color=RNDC, fontsize=8.5, weight="bold")
    fig.tight_layout()
    fig.savefig(path, facecolor=BG)
    plt.close(fig)
    return path


if __name__ == "__main__":
    print(figure() if "--fig" in sys.argv else gif()[0])
