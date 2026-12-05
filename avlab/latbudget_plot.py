"""Figure and GIF for avlab.latbudget.

    python -m avlab.latbudget_plot          # docs/img/latbudget.png and docs/img/latbudget.gif
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from avlab.patchyice_plot import BG, FG, GRID, MUTED  # noqa: E402

SRC = "results/latbudget/latbudget.json"
C = {0.0: "#E69F00", 5.0: "#56B4E9", 10.0: "#009E73"}
REFC, LEADC, CLEANC = "#CC79A7", "#8b949e", "#56B4E9"


def figure(path="docs/img/latbudget.png"):
    d = json.load(open(SRC))
    de, rate, N = np.array(d["delays"]), np.array(d["rate"]) * 100, d["N"]
    fig, ax = plt.subplots(figsize=(7.4, 4.4), dpi=110, facecolor=BG)
    ax.set_facecolor(BG)
    ax.tick_params(colors=MUTED, labelsize=8)
    for sp in ax.spines.values():
        sp.set_color(GRID)
    for k in (3, 4, 5, 6, 8, 10):
        ax.axvline(0.2 * k, color=GRID, lw=0.6, zorder=0)
    ax.axvline(0.75, color=FG, lw=1, ls="--")
    ax.text(0.76, 12.5, "reference reaction\ntime 0.75 s", color=FG, fontsize=8, va="top")
    for i, r in enumerate(d["ranges"]):
        y = np.maximum(rate[i], 1.0 / N * 100 * 0.6)
        ax.plot(de, y, "o-", color=C[r], lw=1.8, ms=4)
        lab = "no reflex" if r == 0 else f"{r:g} m reflex"
        ax.text(de[-1] + 0.03, y[-1], lab, color=C[r], fontsize=9, weight="bold", va="center")
    ax.axhline(0.1, color=MUTED, lw=0.8, ls=":")
    ax.text(0.5, 0.115, "0.1 % level used for the onset", color=MUTED, fontsize=7.5)
    ax.set_yscale("log")
    ax.set_xlim(0.45, 2.45)
    ax.set_xlabel("perception delay [s] (the simulator rounds it to whole 0.2 s steps; grey lines)", color=MUTED, fontsize=8.5)
    ax.set_ylabel("avoidable-failure rate [% of scenarios]", color=MUTED, fontsize=8.5)
    o = d["onset"]["0.0"]
    ax.set_title(f"H1 failed: no-reflex onset {o['point']:.2f} s ({o['lo']:.2f} to {o['hi']:.2f}), bar was 0.60 to 0.90 s",
                 color=FG, fontsize=9.5, loc="left")
    fig.tight_layout()
    fig.savefig(path, facecolor=BG)
    plt.close(fig)
    return path


def pick(delay=1.0, n=8192):
    import jax
    import jax.numpy as jnp
    from avlab import falsify as F, reflex as RF
    th = jax.random.uniform(jax.random.PRNGKey(5), (n, 7))
    r = F.simulate(th, RF.Reflex(delay_s=delay, range_m=0.0))
    r2 = F.simulate(th, RF.Reflex(delay_s=delay, range_m=10.0))
    ok = np.asarray(r["fail"] & ~r2["hit"])
    imp = np.where(ok, np.asarray(r["impact"]), -1)
    return np.asarray(th[int(imp.argmax())])


def gif(path="docs/img/latbudget.gif", delay=1.0, fps=10):
    from matplotlib.animation import FuncAnimation, PillowWriter
    from avlab import falsify as F, reflex as RF
    import jax.numpy as jnp
    th = jnp.asarray([pick(delay)], jnp.float32)
    runs = [("1.0 s delay, no reflex", RF.Reflex(delay_s=delay, range_m=0.0), "#E69F00"),
            ("1.0 s delay + 10 m reflex", RF.Reflex(delay_s=delay, range_m=10.0), "#009E73"),
            ("clean sensors (no delay)", RF.Reflex(delay_s=0.0, range_m=0.0), CLEANC)]
    tr = [F.simulate(th, m, return_traj=True) for _, m, _ in runs]
    p = {k: float(v[0]) for k, v in F.decode(th).items()}
    gaps = [np.asarray(t["traj"]["gap"][:, 0]) for t in tr]
    hit = [bool(t["hit"][0]) for t in tr]
    t0 = np.arange(len(gaps[0])) * F.DT
    k_end = next((k for k in range(len(t0)) if gaps[0][k] <= 0), len(t0) - 1)
    K = min(len(t0), k_end + 12)
    fig = plt.figure(figsize=(6.4, 3.4), dpi=80, facecolor=BG)
    fig.text(0.03, 0.92, "Same scenario, three sensor stacks: a 1.0 s old view crashes", color=FG, fontsize=10.5, weight="bold")
    fig.text(0.03, 0.855, f"start {p['v']:.1f} m/s, {p['th']:.1f} s gap; leader brakes {p['b']:.1f} m/s² at {p['tb']:.1f} s. "
             "Gap to the car in front:", color=MUTED, fontsize=8.5)
    ax = fig.add_axes([0.03, 0.06, 0.94, 0.72], facecolor=BG)
    xmax = max(30.0, float(max(g[:3].max() for g in gaps)) + 8)

    def draw(k):
        ax.clear(); ax.set_facecolor(BG); ax.set_xlim(-6, xmax); ax.set_ylim(-0.6, 3.0); ax.axis("off")
        for i, ((nm, _, c), g) in enumerate(zip(runs, gaps)):
            y = 2.2 - i * 1.0
            gk = g[min(k, len(g) - 1)]
            ax.plot([-6, xmax], [y - 0.32, y - 0.32], color=GRID, lw=0.8)
            ax.add_patch(plt.Rectangle((-4.5, y - 0.18), 4.5, 0.36, color=c))
            ax.add_patch(plt.Rectangle((max(gk, 0.0), y - 0.18), 4.5, 0.36, color=LEADC))
            crashed = hit[i] and bool((g[:k + 1] <= 0).any())
            ax.text(-5.8, y + 0.3, f"{nm}: gap {gk:5.1f} m" + ("  CONTACT" if crashed else ""),
                    color="#D55E00" if crashed else c, fontsize=8.5, weight="bold")
        ax.text(-5.8, -0.5, f"t = {t0[k]:4.1f} s", color=MUTED, fontsize=8)
        return []

    anim = FuncAnimation(fig, draw, frames=range(0, K), blit=False)
    anim.save(path, writer=PillowWriter(fps=fps))
    plt.close(fig)
    return path, hit


if __name__ == "__main__":
    print(figure())
    print(gif())
