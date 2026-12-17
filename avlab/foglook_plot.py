"""Figure and GIF for `avlab.foglook` (look twice in fog: `Behaviour.gap_wait`).

    python -m avlab.foglook_plot          # docs/img/foglook.png from results/foglook/foglook.json
    python -m avlab.foglook_plot --gif    # also docs/img/foglook.gif: the same moment, look 3 s (left) and no look (right)
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from avlab.fogbank_plot import BG, FG, MUTED, _style  # noqa: E402

COL = {"fog+gap": "#cc79a7", "look 3 s": "#56b4e9", "look 6 s": "#009e73"}  # Okabe-Ito
LABEL = {"fog+gap": "no look", "look 3 s": "look 3 s", "look 6 s": "look 6 s"}


def poisson_ci(k, x):
    """Exact 95 % interval of a Poisson rate k / x."""
    from scipy import stats
    lo = stats.chi2.ppf(0.025, 2 * k) / 2 / x if k > 0 else 0.0
    return lo, stats.chi2.ppf(0.975, 2 * k + 2) / 2 / x


def figure(path="results/foglook/foglook.json", out="docs/img/foglook.png"):
    d = json.load(open(path))
    rows, tests = d["rows"], d["tests"]
    fig, axs = plt.subplots(1, 2, figsize=(10.0, 4.6), facecolor=BG)
    fig.subplots_adjust(0.08, 0.11, 0.98, 0.76, wspace=0.3)
    ax = axs[0]
    _style(ax)
    for i, arm in enumerate(rows):
        r = rows[arm]
        k, x = r["junction"], r["veh_km"] / 1000
        lo, hi = poisson_ci(k, x)
        ax.bar(i, k / x, color=COL[arm], width=0.62)
        ax.plot([i, i], [lo, hi], color=FG, lw=1.4)
        ax.text(i, hi * 1.02, f"{k / x:.1f}\n(k = {k})", ha="center", va="bottom", color=FG, fontsize=9)
    ax.set_xticks(range(len(rows)), [LABEL[a] for a in rows], color=MUTED, fontsize=9.5)
    ax.set_ylabel("junction crashes per 1000 vehicle-km", color=MUTED)
    ax.set_title("junction crossing crashes (angle + left-turn)", color=FG, fontsize=10.5)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.3)
    ax = axs[1]
    _style(ax)
    for arm, r in rows.items():
        x, y = r["speed_kmh"], 1000 * r["crashes"] / r["veh_km"]
        lo, hi = poisson_ci(r["crashes"], r["veh_km"] / 1000)
        ax.plot([x, x], [lo, hi], color=COL[arm], lw=1.4)
        ax.plot(x, y, "o", color=COL[arm], ms=9)
        ax.annotate(f"{LABEL[arm]}\n{y:.1f} per 1000 km\n{x:.1f} km/h", (x, lo), xytext=(0, -8), textcoords="offset points",
                    color=COL[arm], fontsize=9, ha="center", va="top")
    xs = [r["speed_kmh"] for r in rows.values()]
    ax.set_xlim(min(xs) - 1.5, max(xs) + 1.5)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.1)
    ax.set_xlabel("mean city speed (km/h)", color=MUTED)
    ax.set_ylabel("all crashes per 1000 vehicle-km", color=MUTED)
    ax.set_title("the price: every crash type vs city speed", color=FG, fontsize=10.5)
    h1 = tests["H1_junction_look_vs_none"]
    base = next(iter(rows.values()))
    fig.text(0.01, 0.94, "Look twice in fog: waiting at the line before accepting a gap", color=FG, fontsize=13, weight="bold")
    fig.text(0.01, 0.845, f"fog 30 m, gap check limited to sight; junction crashes per km, look 3 s vs no look: RR {h1['RR']:.2f} "
             f"(95% {h1['lo']:.2f} to {h1['hi']:.2f}), p {h1['p']:.2g}\nOakland, {base['copies']} copies x {d['seconds']:.0f} s "
             "per arm, seed 17; bars and whiskers: 95% Poisson intervals", color=MUTED, fontsize=8.5)
    fig.savefig(out, dpi=110, facecolor=BG)
    plt.close(fig)
    print("wrote", out)


def gif(out="docs/img/foglook.gif", seed=17):
    from avlab import foggap_plot as FP
    arms = {"look 3 s": dict(sight=30.0, sight_gap=1.0, gap_wait=3.0), "fog+gap": dict(sight=30.0, sight_gap=1.0)}
    FP.gif(out=out, seed=seed, arms=arms, colors=COL,
           titles=("fog 30 m, yielders look twice (3 s)", "fog 30 m, yielders go at once"),
           heading="Look twice in fog: the same moment, two yield rules")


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
