"""Figure for the 2026-12-02 falsification comparison: failures per seed, random vs CEM variants (results/falsify/falsify2.json)."""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BG, FG = "#0d1117", "#e6edf3"
COL = {"random": "#9aa4b2", "smooth score only": "#e69f00", "restarts only": "#56b4e9", "restarts + smooth": "#009e73"}


def figure(src="results/falsify/falsify2.json", path="docs/img/falsify2.png"):
    d = json.load(open(src)); rows = d["rows"]
    series = {"random": "rnd", "smooth score only": "smooth", "restarts only": "restarts", "restarts + smooth": "full"}
    fig, ax = plt.subplots(figsize=(8, 4.6), facecolor=BG)
    ax.set_facecolor(BG)
    rng = np.random.default_rng(0)
    for i, (name, k) in enumerate(series.items()):
        v = np.array([r[k] for r in rows])
        ax.scatter(i + rng.uniform(-.18, .18, len(v)), v, s=22, color=COL[name], alpha=.85)
        ax.hlines(np.median(v), i - .3, i + .3, color=FG, lw=2)
        ax.text(i, -4.2, name, color=COL[name], ha="center", va="top", fontsize=9)
        ax.text(i, np.median(v) + 0.7, f"median {np.median(v):.0f}", color=FG, ha="center", fontsize=9)
    ax.set_yscale("symlog", linthresh=10)
    ax.set_ylim(-1, 400); ax.set_xticks([]); ax.set_xlim(-.6, 3.6)
    ax.set_ylabel("avoidable crashes found per 1024 runs", color=FG)
    ax.set_title("Falsification: 30 seeds, same budget (restarts help, smooth score inert)", color=FG, fontsize=11)
    ax.tick_params(colors=FG); [s.set_color("#30363d") for s in ax.spines.values()]
    fig.subplots_adjust(bottom=.17)
    fig.savefig(path, dpi=140, facecolor=BG); plt.close(fig)


if __name__ == "__main__":
    figure()
