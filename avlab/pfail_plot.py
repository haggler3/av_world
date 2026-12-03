"""Figure and GIF for avlab.pfail: relative error of three estimators of P(fail), 60 replications of 1024 simulations."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

BG, FG = "#0d1117", "#e6edf3"
COL = {"Monte Carlo": "#56b4e9", "CE importance (as pre-registered)": "#e69f00", "CE importance (tuned)": "#cc79a7"}


def _data():
    d = json.load(open("results/falsify/pfail.json"))
    pt = d["truth"]["p"]
    rows = d["rows"]
    return d, {"Monte Carlo": np.array([r["mc_p"] for r in rows]) / pt - 1,
               "CE importance (as pre-registered)": np.array([r["is_p"] for r in rows]) / pt - 1,
               "CE importance (tuned)": np.array([r["tuned_p"] for r in rows]) / pt - 1}


def _draw(ax, data, upto, title):
    ax.set_facecolor(BG)
    for i, (k, v) in enumerate(data.items()):
        rng = np.random.default_rng(i)
        x = i + rng.uniform(-0.18, 0.18, len(v))
        ax.scatter(x[:upto], v[:upto], s=22, color=COL[k], alpha=0.85, lw=0)
        if upto > 1:
            sd = v[:upto].std(ddof=1)
            ax.text(i, 5.6, f"sd {sd:.2f}", color=COL[k], ha="center", fontsize=10)
        ax.text(i, -1.35, k.replace(" (", "\n("), color=COL[k], ha="center", va="top", fontsize=9)
    ax.axhline(0, color=FG, lw=1, alpha=0.6)
    ax.text(2.45, 0.1, "truth", color=FG, fontsize=9, ha="right", va="bottom")
    ax.set_ylim(-1.1, 6.2); ax.set_xlim(-0.6, 2.6); ax.set_xticks([])
    ax.set_ylabel("estimate / truth - 1", color=FG)
    ax.set_title(title, color=FG, fontsize=11)
    ax.tick_params(colors=FG)
    for s in ax.spines.values():
        s.set_color("#30363d")


def main():
    d, data = _data()
    fig, ax = plt.subplots(figsize=(7, 4.6), facecolor=BG)
    _draw(ax, data, 60, f"P(fail) from 1024 simulations, 60 repeats (truth 0.0039): importance sampling is noisier")
    fig.subplots_adjust(bottom=0.2)
    fig.savefig("docs/img/pfail.png", dpi=130, facecolor=BG)
    frames = []
    for u in list(range(2, 61, 2)) + [60] * 5:
        fig, ax = plt.subplots(figsize=(6, 4), facecolor=BG)
        _draw(ax, data, u, f"Estimating P(fail): repeat {u} of 60")
        fig.subplots_adjust(bottom=0.2)
        fig.canvas.draw()
        frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())).convert("P", palette=Image.ADAPTIVE, colors=64))
        plt.close(fig)
    frames[0].save("docs/img/pfail.gif", save_all=True, append_images=frames[1:], duration=100, loop=0, optimize=True)


if __name__ == "__main__":
    main()
