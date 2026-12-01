"""Figure and GIF for the 2026-12-01 restart search (reads results/falsify/falsify_restarts.json; GIF reruns one seed)."""
import json
import os

os.environ.setdefault("JAX_DEFAULT_PRNG_IMPL", "unsafe_rbg")
import jax
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

BG, FG = "#0d1117", "#e6edf3"
COL = {"plain": "#E69F00", "smooth": "#56B4E9", "restart": "#009E73", "random": "#CC79A7"}


def figure(path="docs/img/falsify_restarts.png"):
    rows = json.load(open("results/falsify/falsify_restarts.json"))["rows"]
    fig, ax = plt.subplots(figsize=(8, 4.2), facecolor=BG)
    ax.set_facecolor(BG)
    rng = np.random.default_rng(0)
    for i, m in enumerate(COL):
        y = np.array([r[m]["distinct"] for r in rows])
        ax.scatter(i + rng.uniform(-.15, .15, len(y)), y, s=14, color=COL[m], alpha=.8)
        ax.hlines(np.median(y), i - .3, i + .3, color=FG, lw=2)
        ax.text(i, -4.2, f"{m}\nmedian {np.median(y):.0f}\n{(np.array([r[m]['fail'] for r in rows]) > 0).sum()}/40 seeds", ha="center", va="top", color=COL[m], fontsize=9)
    ax.set_yscale("symlog", linthresh=5); ax.set_ylim(-0.5, 400)
    ax.set_xticks([]); ax.set_ylabel("distinct avoidable failures per search", color=FG)
    ax.set_title("Same budget (1024 runs): plain CEM often finds none, or hundreds in one spot", color=FG, fontsize=10)
    ax.tick_params(colors=FG)
    for s in ax.spines.values(): s.set_color("#30363d")
    fig.subplots_adjust(bottom=.3)
    fig.savefig(path, dpi=130, facecolor=BG); plt.close(fig)


def gif(path="docs/img/falsify_restarts.gif", seed=2):
    from avlab import falsify as F
    key = jax.random.PRNGKey(5000 + seed)
    runs = {"plain CEM": F.cem_restarts(key, None, 128, 1, 8, score="old"), "restart CEM": F.cem_restarts(key, None, 128, 4, 2, score="smooth")}
    frames = []
    for g in range(1, 9):
        fig, axs = plt.subplots(1, 2, figsize=(7, 3.6), facecolor=BG)
        for ax, (name, (th, sc, f, *_)) in zip(axs, runs.items()):
            k = g * 128
            ax.set_facecolor(BG)
            ax.scatter(th[:k, 1], th[:k, 2], s=5, color="#8b949e", alpha=.5)
            fm = f[:k]
            ax.scatter(th[:k][fm, 1], th[:k][fm, 2], s=14, color="#D55E00")
            ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.tick_params(colors=FG, labelsize=7)
            ax.set_title(f"{name}: {int(fm.sum())} failures", color=FG, fontsize=9)
            ax.set_xlabel("time gap (unit cube)", color=FG, fontsize=8); ax.set_ylabel("leader braking", color=FG, fontsize=8)
            for s in ax.spines.values(): s.set_color("#30363d")
        fig.suptitle(f"Search progress, generation {g}/8 (orange = AV hits, reference avoids)", color=FG, fontsize=9)
        fig.canvas.draw()
        frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3]).convert("P", palette=Image.ADAPTIVE))
        plt.close(fig)
    frames[0].save(path, save_all=True, append_images=frames[1:] + [frames[-1]] * 3, duration=100 if False else 500, loop=0)


if __name__ == "__main__":
    figure(); gif()
