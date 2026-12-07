"""Figure and GIF for `avlab.shieldstack` (dark theme)."""
import json

from avlab import falsify as F  # noqa: F401  (sets the PRNG implementation first)

import jax
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

BG, FG, C1, C2 = "#0d1117", "#e6edf3", "#e69f00", "#56b4e9"


def style(ax):
    ax.set_facecolor(BG)
    for s in ax.spines.values():
        s.set_color("#30363d")
    ax.tick_params(colors=FG)
    ax.xaxis.label.set_color(FG); ax.yaxis.label.set_color(FG); ax.title.set_color(FG)


def figure(path="docs/img/shieldstack.png", src="results/shieldstack/shieldstack.json"):
    r = json.load(open(src)); N = r["N"]
    fig, axs = plt.subplots(1, 2, figsize=(9, 4), facecolor=BG, sharey=True)
    for ax, rng in zip(axs, (0.0, 10.0)):
        style(ax)
        ds = r["delays"]
        off = [max(r["cells"][f"d{d}_r{rng}"]["fail_off"], 0.5) / N * 100 for d in ds]
        on = [max(r["cells"][f"d{d}_r{rng}"]["fail_on"], 0.5) / N * 100 for d in ds]
        ax.plot(ds, off, "o-", color=C1, lw=2); ax.plot(ds, on, "s-", color=C2, lw=2)
        ax.text(ds[1], off[1] * 1.5, "no shield", color=C1, ha="center", fontsize=10)
        ax.text(ds[1], on[1] * 2.2, "barrier shield", color=C2, ha="center", fontsize=10)
        ax.set_yscale("log"); ax.set_ylim(1e-4, 100); ax.set_xticks(ds)
        ax.set_xlabel("perception delay (s)"); ax.set_title(f"reflex range {rng:g} m")
    axs[0].set_ylabel("avoidable failures (% of 131,072 scenarios)")
    fig.text(0.5, 0.01, "zero failures are drawn at 0.5 events", color="#8b949e", ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(path, dpi=140, facecolor=BG); plt.close(fig)


def gif(path="docs/img/shieldstack.gif"):
    import jax.numpy as jnp
    from avlab import reflex as RF
    m = RF.Reflex(delay_s=2.0, range_m=0.0)
    th = jax.random.uniform(jax.random.PRNGKey(3), (4096, 7))
    a = F.simulate(th, m, True); b = F.simulate(th, m, True, shield="cbf")
    i = int(np.argmin(np.where(np.asarray(a["fail"]), np.asarray(a["min_gap"]), 1e9)))
    dt = F.DT; K = a["traj"]["gap"].shape[0]
    p = F.decode(th[i:i + 1]); sc = {k: float(v[0]) for k, v in p.items()}
    gaps = [np.asarray(x["traj"]["gap"][:, i]) for x in (a, b)]
    spd = [np.asarray(x["traj"]["v"][:, i]) for x in (a, b)]
    fig, ax = plt.subplots(figsize=(6.4, 3.6), facecolor=BG); style(ax)
    t = np.arange(K) * dt
    ax.set_xlim(0, t[-1]); ax.set_ylim(min(-3, min(g.min() for g in gaps) - 1), max(g.max() for g in gaps) + 3)
    ax.axhline(0, color="#f85149", lw=1); ax.text(0.2, 0.6, "contact", color="#f85149", fontsize=9)
    ax.set_xlabel("time (s)"); ax.set_ylabel("gap to the car ahead (m)")
    ax.set_title(f"2.0 s perception delay, v {sc['v']:.0f} m/s, leader brakes {sc['b']:.1f} m/s²", fontsize=10)
    l1, = ax.plot([], [], color=C1, lw=2); l2, = ax.plot([], [], color=C2, lw=2)
    t1 = ax.text(0, 0, "no shield", color=C1, fontsize=10, ha="right"); t2 = ax.text(0, 0, "barrier shield", color=C2, fontsize=10, ha="right")
    fig.tight_layout()

    def upd(k):
        k = min(k * 2, K - 1)
        l1.set_data(t[:k + 1], gaps[0][:k + 1]); l2.set_data(t[:k + 1], gaps[1][:k + 1])
        t1.set_position((t[k] - 0.1, gaps[0][k] - 2.8)); t2.set_position((t[k] - 0.1, gaps[1][k] + 1.0))
        return l1, l2
    FuncAnimation(fig, upd, frames=K // 2 + 6, blit=False).save(path, writer=PillowWriter(fps=10), dpi=90,
                                                               savefig_kwargs=dict(facecolor=BG))
    return dict(min_gap_off=float(gaps[0].min()), min_gap_on=float(gaps[1].min()), scenario=sc)


if __name__ == "__main__":
    figure(); print(gif())
