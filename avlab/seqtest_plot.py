"""Figure and GIF for `avlab.seqtest`, from results/seqtest/seqtest.json (no simulation).

    python -m avlab.seqtest_plot        # docs/img/seqtest.png, docs/img/seqtest.gif
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from avlab import crashlog as CL  # noqa: E402
from avlab import seqtest as SQ  # noqa: E402
from avlab.fogbank_plot import BG, FG, MUTED, _style  # noqa: E402
from avlab.lights_plot import _map  # noqa: E402

A, B, PEEK = "#e69f00", "#56b4e9", "#cc79a7"  # Okabe-Ito
LAB_A, LAB_B = "40 km/h limit, half obey", "posted limits"


def _e_axis(ax, minutes):
    _style(ax)
    ax.set_yscale("log")
    ax.axhline(20, color=FG, lw=1, ls="--")
    ax.set_xlim(0, minutes)
    ax.set_xlabel("simulated minutes", color=MUTED)
    ax.set_ylabel("e-value against no difference", color=MUTED)


def figure(d, out="docs/img/seqtest.png"):
    t, m = d["tests"], d["look_s"] / 60
    path = t["path"]
    x = m * np.arange(1, len(path) + 1)
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(13.5, 5.0), facecolor=BG)
    fig.subplots_adjust(0.055, 0.13, 0.985, 0.74, wspace=0.27)
    _e_axis(a, x[-1])
    e = np.array([r["e"] for r in path])
    a.plot(np.r_[0, x], np.r_[1, e], color=A, marker="o", ms=4, lw=2)
    a.set_ylim(min(0.2, e.min() / 2), max(200, e.max() * 4))
    a.text(x[-1] * 0.02, 23, "20: decided at the 5 % level", color=FG, fontsize=9, va="bottom")
    at = t["S1"]["stopped_at_look"]
    if at:
        a.scatter([x[at - 1]], [e[at - 1]], s=130, facecolors="none", edgecolors=FG, lw=1.3, zorder=5)
        a.text(x[at - 1], e[at - 1] * 1.45, f"stop here, minute {x[at - 1]:.0f}", color=A, fontsize=9.5, ha="center", va="bottom")
    a.set_title("evidence after each minute", color=FG, fontsize=10, loc="left")
    _style(b)
    lo, hi = np.array([r["lo"] for r in path]), np.array([min(r["hi"], 9) for r in path])
    b.fill_between(x, np.maximum(lo, 0.05), hi, color=A, alpha=0.22, lw=0)
    b.plot(x, [r["ratio"] for r in path], color=A, marker="o", ms=4, lw=2)
    b.axhline(1, color=FG, lw=1, ls="--")
    b.set_yscale("log")
    b.set_ylim(0.2, 4)
    b.set_yticks([0.25, 0.5, 1, 2, 4], ["0.25", "0.5", "1", "2", "4"])
    b.minorticks_off()
    b.set_xlim(0, x[-1])
    b.text(x[-1] * 0.98, 1.06, "no difference", color=FG, fontsize=9, ha="right", va="bottom")
    b.set_xlabel("simulated minutes", color=MUTED)
    b.set_ylabel("strike rate, limit / posted", color=MUTED)
    b.set_title("rate ratio, band valid at every look at once", color=FG, fontsize=10, loc="left")
    _style(c)
    null = [r for r in d["poisson"] if r["ratio"] == 1.0 and r["k_b"] == 1000]
    n = [r["looks"] for r in null]
    for key, col, lab, dy in (("peeking", PEEK, "stop at the first p < 0.05", 2.2), ("sequential", A, "sequential test", 1.1)):
        y = [100 * r[key] for r in null]
        c.plot(n, y, color=col, marker="o", ms=4, lw=2)
        c.text(n[-1], y[-1] + dy, lab, color=col, fontsize=9.5, ha="right")
    c.axhline(5, color=FG, lw=1, ls="--")
    c.text(n[-1], 5.6, "5 %", color=FG, fontsize=9, ha="right")
    c.set_xscale("log")
    c.set_xticks(n, [str(q) for q in n])
    c.minorticks_off()
    c.set_ylim(-1.5, 1.18 * 100 * max(r["peeking"] for r in null))
    c.set_xlabel("number of looks at the data", color=MUTED)
    c.set_ylabel("false alarms [%]", color=MUTED)
    c.set_title("two equal cities (Poisson simulation)", color=FG, fontsize=10, loc="left")
    h, s = t["H1"], t["S1"]
    when = f"decided after {s['stopped_at_look'] * m:.0f} of {x[-1]:.0f} minutes" if s["stopped_at_look"] else f"undecided after {x[-1]:.0f} minutes"
    fig.text(0.012, 0.93, "Stop the simulation when the crash counts have decided", color=FG, fontsize=14, weight="bold")
    fig.text(0.012, 0.855, f"Oakland at night, pedestrian strikes per km, {LAB_A} / {LAB_B}, {d['copies']} copies each. Sequential test: {when}.\n"
             f"H1, fixed test at {x[-1]:.0f} minutes: RR {h['RR']:.2f} (95% {h['lo']:.2f} to {h['hi']:.2f}), p {h['p']:.2g}, {h['k'][0]:.0f} against {h['k'][1]:.0f} strikes.",
             color=MUTED, fontsize=9, va="center")
    fig.savefig(out, dpi=110, facecolor=BG)
    plt.close(fig)


def gif(d, out="docs/img/seqtest.gif", step_s=10.0):
    """Strikes pile up on the two maps; the e-value moves after every simulated minute."""
    from matplotlib.animation import FuncAnimation, PillowWriter
    from av_world import easy
    net, geo, _ = easy._build(d["area"])
    s = {k: np.asarray(v) for k, v in d["strikes"].items()}
    x, y = CL.positions(net, geo, s)
    tt, arm_b = s["t"] - d["warm_s"], s["copy"] >= d["copies"]
    path, look = d["tests"]["path"], d["look_s"]
    e, T = np.array([r["e"] for r in path]), len(path) * look
    fig = plt.figure(figsize=(8.6, 6.4), facecolor=BG)
    ax = [fig.add_axes([0.01, 0.37, 0.48, 0.46]), fig.add_axes([0.51, 0.37, 0.48, 0.46])]
    arts = []
    for q, col, lab, w in zip(ax, (A, B), (LAB_A, LAB_B), (~arm_b, arm_b)):
        _map(q, geo)
        arts.append((q.scatter([], [], s=16, color=col, alpha=0.75, lw=0, zorder=3), w, lab, q.set_title("", color=col, fontsize=11, weight="bold")))
    c = fig.add_axes([0.10, 0.09, 0.87, 0.24])
    _e_axis(c, T / 60)
    c.set_ylabel("e-value", color=MUTED)
    c.set_ylim(min(0.2, e.min() / 2), max(200, e.max() * 4))
    c.text(0.1, 23, "20: decided", color=FG, fontsize=9, va="bottom")
    line, = c.plot([], [], color=A, marker="o", ms=4, lw=2)
    fig.text(0.012, 0.95, "Two versions of a night city, checked after every simulated minute", color=FG, fontsize=13, weight="bold")
    sub = fig.text(0.012, 0.905, "", color=MUTED, fontsize=10)
    n = int(T / step_s)

    def draw(f):
        now = min(f, n) * step_s
        i = int(now // look)
        for dots, w, lab, ti in arts:
            on = w & (tt <= now)
            dots.set_offsets(np.c_[x[on], y[on]] if on.any() else np.zeros((0, 2)))
            ti.set_text(f"{lab}: {on.sum()} strikes")
        line.set_data(look / 60 * np.arange(i + 1), np.r_[1, e[:i]])
        r = path[i - 1] if i else None
        hit = next((j + 1 for j in range(i) if path[j]["verdict"] != "undecided"), None)
        v = f"decided at minute {hit * look / 60:.0f}, run continued for comparison" if hit else "undecided"
        hi = "no bound" if r and np.isinf(r["hi"]) else f"{r['hi']:.2f}" if r else ""
        sub.set_text(f"{now / 60:4.1f} min   " + (f"rate ratio {r['ratio']:.2f} ({r['lo']:.2f} to {hi})   {v}" if r else "first look at 1 minute"))
        return []
    FuncAnimation(fig, draw, frames=n + 25).save(out, writer=PillowWriter(fps=10), dpi=75, savefig_kwargs={"facecolor": BG})
    plt.close(fig)


def main():
    d = json.load(open(SQ.OUT))
    figure(d)
    gif(d)


if __name__ == "__main__":
    main()
