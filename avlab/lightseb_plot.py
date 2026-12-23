"""Figures and GIF for `avlab.lightseb` and `avlab.severity`, from their saved results (no simulation).

    python -m avlab.lightseb_plot        # docs/img/lightseb.png, docs/img/severity.png, docs/img/lightseb.gif
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from avlab import lights as LT  # noqa: E402
from avlab import lightseb as EB  # noqa: E402
from avlab import severity as SV  # noqa: E402
from avlab.fogbank_plot import BG, FG, MUTED, _style  # noqa: E402
from avlab.foglook_plot import poisson_ci  # noqa: E402
from avlab.lights_plot import _map  # noqa: E402

COL = {"raw": "#cc79a7", "eb": "#e69f00", "spf": "#56b4e9"}  # Okabe-Ito
NAME = {"raw": "past strikes", "eb": "empirical Bayes", "spf": "map and traffic only"}
ARM = {"posted": ("#cc79a7", "posted limits"), "cap40": ("#e69f00", "40 km/h cap"), "cap30": ("#56b4e9", "30 km/h cap")}


def _load():
    from av_world import easy
    d = json.load(open(EB.OUT))
    net, geo, _ = easy._build(d["area"])
    x = np.asarray(d["history"]["expo"])
    return d, geo, EB.unpack(d), x, EB.predict(d["spf"], EB.classes(net), x)


def fig_eb(d, out="docs/img/lightseb.png"):
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.5, 5.0), facecolor=BG, width_ratios=[1, 1.35])
    fig.subplots_adjust(0.065, 0.13, 0.985, 0.76, wspace=0.2)
    top = 0
    for i, n in enumerate(COL):
        r = d["rows"][n]
        k, km = r["strikes"], r["veh_km"] / 1000
        lo, hi = poisson_ci(k, km)
        a.bar(i, k / km, color=COL[n], width=0.6)
        a.plot([i, i], [lo, hi], color=FG, lw=1.4)
        a.text(i, hi + 0.05, f"{k / km:.2f}\n(k = {k})", ha="center", color=FG, fontsize=9)
        top = max(top, hi)
    _style(a)
    a.set_axisbelow(True)
    a.set_xticks(range(3), ["past\nstrikes", "empirical\nBayes", "map and\ntraffic only"], color=MUTED)
    a.set_ylim(0, top * 1.25)
    a.set_ylabel("pedestrian strikes per 1000 vehicle-km", color=MUTED)
    a.set_title("fresh simulated nights, lights on", color=FG, fontsize=10, loc="left")
    _style(b)
    c = d["curve"]
    s = np.array([r["strikes"] for r in c])
    for n, dy in (("raw", -0.05), ("eb", 0.035), ("spf", -0.045)):
        v = np.array([r[n] for r in c]) * 100
        b.fill_between(s, v[:, 1], v[:, 2], color=COL[n], alpha=0.15, lw=0)
        b.plot(s, v[:, 0], color=COL[n], marker="o", ms=4, lw=2)
        b.text(s[-1] * 1.08, v[-1, 0] + (3 if n == "eb" else -3 if n == "raw" else 0), NAME[n], color=COL[n], fontsize=9.5, va="center")
    b.set_xscale("log")
    b.set_xticks(s, [f"{q:.0f}" for q in s])
    b.minorticks_off()
    b.set_xlim(s[0] * 0.85, s[-1] * 3.2)
    b.set_ylim(0, 100)
    b.set_xlabel("strikes on record when the lights are placed", color=MUTED)
    b.set_ylabel("later strikes on lit crosswalks [%]", color=MUTED)
    b.set_title("dark city: what a longer record buys (band: 95 % of random records)", color=FG, fontsize=10, loc="left")
    h, r1 = d["tests"]["H1_eb_vs_raw"], d["replication"]["eb_vs_spf"]
    fig.text(0.012, 0.935, f"Boston, {d['k']} lights for {d['legs']} crosswalks, placed after about {s[0]:.0f} strikes", color=FG, fontsize=14, weight="bold")
    fig.text(0.012, 0.865, f"H1, empirical Bayes / past strikes: RR {h['RR']:.2f} (95% {h['lo']:.2f} to {h['hi']:.2f}), p {h['p']:.2g}. "
             f"{d['rows']['eb']['copies']} records, one plan each; whiskers: 95% Poisson.\n"
             f"Empirical Bayes / map and traffic, rerun on a fresh seed: RR {r1['RR']:.2f} ({r1['lo']:.2f} to {r1['hi']:.2f}), p {r1['p']:.2g}.", color=MUTED, fontsize=9, va="center")
    fig.savefig(out, dpi=110, facecolor=BG)
    plt.close(fig)


def fig_severity(out="docs/img/severity.png"):
    d = json.load(open(SV.OUT))
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.5, 5.0), facecolor=BG, width_ratios=[1.5, 1])
    fig.subplots_adjust(0.065, 0.13, 0.985, 0.76, wspace=0.2)
    _style(a)
    v = np.linspace(0, 80, 200)
    a.plot(v, 100 * SV.p_fatal(v), color=FG, lw=1.6)
    a.text(47, 45, "risk of death", color=FG, fontsize=9.5, ha="right")
    rng = np.random.default_rng(0)
    for i, n in enumerate(ARM):
        x = np.asarray(d["rows"][n]["impact_kmh"])
        y0 = 109 - 13 * i
        a.scatter(x, y0 + rng.uniform(-2.2, 2.2, len(x)), s=9, color=ARM[n][0], alpha=0.75, lw=0)
        a.text(1, y0 + 5.2, f"{ARM[n][1]}: {len(x)} strikes", color=ARM[n][0], fontsize=9, va="center")
    a.set_xlim(0, 80)
    a.set_ylim(0, 119)
    a.set_yticks(range(0, 101, 20))
    a.set_xlabel("impact speed [km/h]  (dots: one strike each)", color=MUTED)
    a.set_ylabel("risk of death [%]", color=MUTED)
    _style(b)
    b.set_axisbelow(True)
    base = {}
    for j, (key, lab) in enumerate((("strikes", "strikes"), ("deaths", "expected\ndeaths"))):
        for i, n in enumerate(ARM):
            r = d["rows"][n]
            q = 1000 * sum(r[key]) / sum(r["veh_km"])
            base.setdefault(key, q)
            y = 100 * q / base[key]
            b.bar(j + 0.28 * (i - 1), y, width=0.26, color=ARM[n][0])
            b.text(j + 0.28 * (i - 1), y + 2, f"{sum(r[key]):.0f}" if key == "strikes" else f"{sum(r[key]):.1f}", color=FG, ha="center", fontsize=9)
    b.set_xticks([0, 1], ["strikes", "expected deaths"], color=MUTED)
    b.set_ylim(0, 115)
    b.set_ylabel("per vehicle-km, posted limits = 100", color=MUTED)
    b.set_title("bar labels: totals per arm", color=MUTED, fontsize=9, loc="left")
    h = d["tests"]["H2_deaths_cap40_vs_posted"]
    fig.text(0.012, 0.935, "Which strikes kill? Oakland at night under three speed limits", color=FG, fontsize=14, weight="bold")
    fig.text(0.012, 0.865, f"H2, expected deaths per km, 40 km/h cap (16 of 622 links change) / posted: RR {h['RR']:.3f} (95% {h['lo']:.3f} to {h['hi']:.3f}), "
             f"p {h['p']:.2g}.\nMean speed: " + ", ".join(f"{ARM[n][1]} {d['rows'][n]['speed_kmh']:.1f} km/h" for n in ARM) + ".", color=MUTED, fontsize=9, va="center")
    fig.savefig(out, dpi=110, facecolor=BG)
    plt.close(fig)


def gif(d, geo, y, x, mu, out="docs/img/lightseb.gif", records=24, seed=3):
    """The record grows by one simulated 10-minute night at a time; both plans are redrawn after each. Scored on the
    strikes of the records not used."""
    from matplotlib.animation import FuncAnimation, PillowWriter
    order = np.random.default_rng(seed).permutation(len(y))
    rest = y[order[records:]].sum(0)
    xy = np.asarray(geo.leg_xy).mean(1)
    fig, axs = plt.subplots(1, 2, figsize=(9.6, 5.6), facecolor=BG)
    fig.subplots_adjust(0.01, 0.07, 0.99, 0.80, wspace=0.03)
    arts = []
    for ax, n in zip(axs, ("raw", "eb")):
        _map(ax, geo)
        ax.scatter(xy[rest > 0, 0], xy[rest > 0, 1], s=10 + 14 * rest[rest > 0], facecolors="none", edgecolors="#8b949e", lw=0.7, zorder=3)
        arts.append((n, ax.scatter([], [], s=34, color=COL[n], alpha=0.8, lw=0, zorder=2),
                     ax.scatter([], [], marker="x", color="#ff7b72", s=26, lw=1.4, zorder=5), ax.set_title("", color=COL[n], fontsize=11, weight="bold")))
    fig.text(0.01, 0.945, f"Where to put {d['k']} lights in Boston as the strike record grows", color=FG, fontsize=13, weight="bold")
    sub = fig.text(0.01, 0.895, "", color=MUTED, fontsize=9)
    fig.text(0.01, 0.02, f"filled dot: lit crosswalk   red cross: strike on record   grey ring: strikes in {len(y) - records} other nights (area = count)", color=MUTED, fontsize=8.5)

    def draw(f):
        r = min(f // 3, records)
        h = y[order[:r]].sum(0)
        sub.set_text(f"record: {r} ten-minute nights, {h.sum()} strikes")
        for n, dots, cross, ti in arts:
            m = LT.top(h if n == "raw" else EB.eb(h, mu, d["spf"]["alpha"]), x, d["k"])
            dots.set_offsets(xy[m])
            cross.set_offsets(xy[h > 0] if h.any() else np.zeros((0, 2)))
            ti.set_text(f"{NAME[n]}: lights cover {100 * rest[m].sum() / rest.sum():.0f} % of other nights' strikes")
        return []
    FuncAnimation(fig, draw, frames=3 * records + 15).save(out, writer=PillowWriter(fps=10), dpi=70, savefig_kwargs={"facecolor": BG})
    plt.close(fig)


def main():
    d, geo, y, x, mu = _load()
    fig_eb(d)
    fig_severity()
    gif(d, geo, y, x, mu)


if __name__ == "__main__":
    main()
