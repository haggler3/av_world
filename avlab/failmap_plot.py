"""Figures for avlab.failmap: failure rate by fifth of each parameter, yield per arm, and a GIF of one seed's 1024 simulations."""
import json
import os

os.environ.setdefault("JAX_DEFAULT_PRNG_IMPL", "unsafe_rbg")
from PIL import Image  # noqa: E402
import jax  # noqa: E402
import matplotlib  # noqa: E402
import numpy as np  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from avlab import failmap as M  # noqa: E402
from avlab import falsify as F  # noqa: E402

BG, FG, GRID = "#0d1117", "#e6edf3", "#30363d"
C = dict(rnd="#8b949e", cem="#e69f00", guided="#56b4e9", fail="#d55e00")
LAB = dict(v="speed", th="time gap", b="leader brake", tb="brake onset", cg="cut-in gap", cdv="cut-in dv", tc="cut-in time")


def style(ax):
    ax.set_facecolor(BG)
    for s in ax.spines.values():
        s.set_color(GRID)
    ax.tick_params(colors=FG, labelsize=8)
    ax.xaxis.label.set_color(FG); ax.yaxis.label.set_color(FG); ax.title.set_color(FG)


def figure(path="docs/img/failmap.png"):
    d = json.load(open("results/failmap/failmap.json"))
    m, rows = d["map"], d["rows"]
    fig = plt.figure(figsize=(11, 4.6), facecolor=BG)
    ax = fig.add_axes([0.06, 0.14, 0.50, 0.70])
    style(ax)
    for i, nm in enumerate(F.NAMES):
        y = np.array(m["rate_by_fifth"][nm]) * 100
        hot = y.max() > 0.9
        ax.plot(range(1, 6), y, "-o", color=C["fail"] if hot else GRID, lw=2 if hot else 1.2, ms=4)
        ax.text(5.08, y[-1] + (0.035 if nm == 'cg' else -0.035 if nm == 'tc' else 0), LAB[nm], color=C["fail"] if hot else "#8b949e", fontsize=8, va="center")
    ax.set_xlim(0.8, 6.3); ax.set_xticks(range(1, 6)); ax.set_xticklabels(["lowest", "", "mid", "", "highest"])
    ax.set_xlabel("fifth of the parameter's range"); ax.set_ylabel("avoidable failures, % of scenarios")
    ax.set_title(f"Where failures are: {m['failures']} of {m['N']:,} uniform scenarios", fontsize=10, loc="left", color=FG)
    ax.grid(color=GRID, lw=0.5)
    ax2 = fig.add_axes([0.66, 0.14, 0.31, 0.70]); style(ax2)
    for j, (k, nm) in enumerate((("rnd", "random"), ("cem", "restart CEM"), ("guided", "cluster-guided"))):
        v = np.array([r[k] for r in rows])
        ax2.boxplot(v, positions=[j], widths=0.5, patch_artist=True, showfliers=False,
                    boxprops=dict(facecolor=C[k], color=C[k]), medianprops=dict(color=BG, lw=2),
                    whiskerprops=dict(color=C[k]), capprops=dict(color=C[k]))
        ax2.text(j, np.median(v) * 1.35 + 2, f"{int(np.median(v))}", color=FG, ha="center", fontsize=9)
    ax2.set_yscale("log"); ax2.set_xticks(range(3)); ax2.set_xticklabels(["random", "restart\nCEM", "cluster-\nguided"])
    ax2.set_ylabel("failures per 1024 simulations (log)"); ax2.set_title("30 seeds, same budget", fontsize=10, loc="left", color=FG)
    ax2.grid(color=GRID, lw=0.5, axis="y")
    fig.savefig(path, dpi=130, facecolor=BG); plt.close(fig)


def gif(path="docs/img/failmap.gif", seed=0):
    from avlab import reflex as RF
    sim = F._sim(RF.Reflex())
    runs = {"random": F.random_search(jax.random.PRNGKey(2000 + seed)),
            "restart CEM": F.cem2(jax.random.PRNGKey(1000 + seed), None, 64, 4, 4, True),
            "cluster-guided": M.mode_search(jax.random.PRNGKey(3000 + seed))}
    iv, ib = F.NAMES.index("v"), F.NAMES.index("b")
    ph = lambda th, i: F.LO[i] + th[:, i] * (F.HI[i] - F.LO[i])
    frames = []
    for step in range(1, 17):
        fig, axs = plt.subplots(1, 3, figsize=(9.6, 3.6), facecolor=BG, sharey=True)
        fig.suptitle(f"One seed, 1024 simulations: AV speed vs leader braking (simulations so far: {step * 64})", color=FG, fontsize=10)
        for ax, (nm, (th, sc, f)) in zip(axs, runs.items()):
            style(ax); n = step * 64
            t, ff = th[:n], f[:n]
            ax.scatter(ph(t[~ff], iv), ph(t[~ff], ib), s=5, color="#6e7681", alpha=0.5)
            ax.scatter(ph(t[ff], iv), ph(t[ff], ib), s=9, color=C["fail"])
            ax.set_xlim(6, 15); ax.set_ylim(0, 8); ax.set_xlabel("AV and leader speed [m/s]")
            ax.set_title(f"{nm}: {int(ff.sum())} failures", fontsize=9, loc="left", color=FG)
            ax.grid(color=GRID, lw=0.4)
        axs[0].set_ylabel("leader braking [m/s2]")
        fig.text(0.01, 0.01, "orange: avoidable failure of the AV   grey: no failure", color="#8b949e", fontsize=8)
        fig.tight_layout(rect=(0, 0.04, 1, 0.94))
        fig.canvas.draw(); frames.append(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()); plt.close(fig)
    frames += [frames[-1]] * 8
    ims = [Image.fromarray(x).convert('P', palette=Image.ADAPTIVE, colors=64) for x in frames]
    ims[0].save(path, save_all=True, append_images=ims[1:], duration=100, loop=0, optimize=True)
    print(path, os.path.getsize(path) // 1024, "KB")


if __name__ == "__main__":
    figure(); gif()
