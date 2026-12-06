"""Figure and GIF for avlab.latfine.

    python -m avlab.latfine_plot      # docs/img/latfine.png and docs/img/latfine.gif
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from avlab.patchyice_plot import BG, FG, GRID, MUTED  # noqa: E402

SRC = "results/latfine/latfine.json"
C = {"0.2": "#E69F00", "0.1": "#56B4E9", "0.05": "#009E73"}


def _ax(ax):
    ax.set_facecolor(BG)
    ax.tick_params(colors=MUTED, labelsize=8)
    for sp in ax.spines.values():
        sp.set_color(GRID)


def figure(path="docs/img/latfine.png"):
    d = json.load(open(SRC))
    de, N = np.array(d["delays"]), d["N"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.6, 4.4), dpi=110, facecolor=BG)
    _ax(a); _ax(b)
    for dt in d["dts"]:
        k = str(dt)
        y = np.maximum(np.array(d["rate"][k]) * 100, 0.4 / N * 100)
        a.plot(de, y, "o-", color=C[k], lw=1.8, ms=4)
        o = d["onset"][k]
        a.text(1.05, {0.2: 0.012, 0.1: 0.0045, 0.05: 0.0017}[dt], f"step {dt:g} s: onset {o[0]:.2f} s ({o[1]:.2f}-{o[2]:.2f})", color=C[k],
               fontsize=8.5, weight="bold", va="center")
    a.axhline(0.1, color=MUTED, lw=0.8, ls=":")
    a.axvline(0.75, color=FG, lw=1, ls="--")
    a.text(0.76, 0.02, "reference\nreaction 0.75 s", color=FG, fontsize=8, va="bottom")
    a.set_yscale("log"); a.set_xlim(0.25, 2.0)
    a.set_xlabel("perception delay [s], no reflex", color=MUTED, fontsize=8.5)
    a.set_ylabel("avoidable-failure rate [% of scenarios]", color=MUTED, fontsize=8.5)
    a.set_title("Failure rate at three control steps (dotted: 0.1 % level)", color=FG, fontsize=9.5, loc="left")
    ds = d["dose"]
    rg = np.array(ds["ranges"])
    for k in ("0.2", "0.05"):
        y = np.maximum(np.array(ds["rate"][k]) * 100, 0.4 / N * 100)
        b.plot(rg, y, "o-", color=C[k], lw=1.8, ms=4)
        b.text(11.5, {"0.2": 4.0, "0.05": 2.2}[k], f"step {k} s", color=C[k], fontsize=9, weight="bold", va="center")
    b.axhline(0.1, color=MUTED, lw=0.8, ls=":")
    b.set_yscale("log"); b.set_xlim(-0.5, rg[-1] + 0.5)
    b.set_xlabel("reflex range [m]", color=MUTED, fontsize=8.5)
    b.set_title(f"Failure rate vs reflex range at a {ds['delay']:g} s delay", color=FG, fontsize=9.5, loc="left")
    fig.tight_layout()
    fig.savefig(path, facecolor=BG)
    plt.close(fig)
    return path


def gif(path="docs/img/latfine.gif", delay=0.6, fps=10):
    """One scenario, same 0.6 s delay, run at step 0.2 s and 0.05 s: gap to the car in front over time."""
    import jax
    import jax.numpy as jnp
    from matplotlib.animation import FuncAnimation, PillowWriter
    from avlab import falsify as F, reflex as RF
    from avlab.latfine import step
    m = RF.Reflex(delay_s=delay, range_m=0.0)
    th = jax.random.uniform(jax.random.PRNGKey(7), (16384, 7))
    with step(0.2):
        r0 = F.simulate(th, m)
    with step(0.05):
        r1 = F.simulate(th, m)
    diff = np.asarray(r0["fail"] & ~r1["hit"])                 # fails on the coarse step, clean on the fine one
    both = np.asarray(r0["fail"] & r1["hit"])
    pool = diff if diff.any() else both
    i = int(np.argmax(np.where(pool, np.asarray(r0["impact"]), -1)))
    t1 = jnp.asarray(th[i:i + 1])
    runs = []
    for dt, c in ((0.2, C["0.2"]), (0.05, C["0.05"])):
        with step(dt):
            tr = F.simulate(t1, m, return_traj=True)
        runs.append((dt, c, np.asarray(tr["traj"]["gap"][:, 0]), np.asarray(tr["traj"]["v"][:, 0])))
    p = {k: float(v[0]) for k, v in F.decode(t1).items()}
    T = 12.0
    fig = plt.figure(figsize=(6.4, 3.6), dpi=80, facecolor=BG)
    kind = "fails on the 0.2 s step, clean on the 0.05 s step" if diff.any() else "fails at both steps"
    fig.text(0.03, 0.93, "Same scenario, same 0.6 s delay, two control steps", color=FG, fontsize=11, weight="bold")
    mins = " vs ".join(f"{r[2].min():+.2f} m" for r in runs)
    fig.text(0.03, 0.87, f"{kind}; a marginal case (min gap {mins}). Gap ahead [m]", color=MUTED, fontsize=8.5)
    ax = fig.add_axes([0.10, 0.14, 0.84, 0.66])
    nmax = max(len(r[2]) for r in runs)

    def draw(f):
        ax.clear(); _ax(ax)
        ax.axhline(0, color="#D55E00", lw=1)
        ax.set_xlim(0, T); ax.set_ylim(-1, max(float(r[2][:int(T / r[0])].max()) for r in runs) * 1.1)
        ax.set_xlabel("time [s]", color=MUTED, fontsize=8)
        for dt, c, g, v in runs:
            n = len(g)
            k = min(int(f * 0.2 / dt) + 1, n)
            t = np.arange(n) * dt
            gg = np.where(np.cumsum(g <= 0) > 1, np.nan, g)
            ax.plot(t[:k], gg[:k], color=c, lw=4.5 if dt == 0.2 else 1.8, zorder=2 if dt == 0.2 else 3)
            hit = bool((g[:k] <= 0).any())
            ax.text(T * 0.55, ax.get_ylim()[1] * (0.9 if dt == 0.2 else 0.78),
                    f"step {dt:g} s" + ("  CONTACT" if hit else ""), color="#D55E00" if hit else c, fontsize=9, weight="bold")
        return []

    anim = FuncAnimation(fig, draw, frames=range(0, int(T / 0.2) + 6), blit=False)
    anim.save(path, writer=PillowWriter(fps=fps))
    plt.close(fig)
    return path, bool(diff.any()), p


if __name__ == "__main__":
    print(figure())
    print(gif())
