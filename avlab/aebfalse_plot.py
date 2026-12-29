"""Figure and GIF for `avlab.aebfalse` (false alarms in emergency braking and the driver behind).

    python -m avlab.aebfalse_plot          # docs/img/aebfalse.png from results/aebfalse/aebfalse.json
    python -m avlab.aebfalse_plot --gif    # also docs/img/aebfalse.gif: one rear-end crash after a false alarm, replayed without the memory
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from avlab.fogbank_plot import BG, FG, MUTED, _style  # noqa: E402

GREY, ORANGE, BLUE = "#8b949e", "#e69f00", "#56b4e9"  # Okabe-Ito
ROWS = [("mem_false_instant", "1 s memory, the driver\nbehind reacts at once", GREY), ("raw_false", "no memory, the driver\nbehind needs 0.7 to 1.5 s", BLUE),
        ("mem_false", "1 s memory, the driver\nbehind needs 0.7 to 1.5 s", ORANGE)]


def figure(out="docs/img/aebfalse.png"):
    from avlab.foglook_plot import poisson_ci
    d = json.load(open("results/aebfalse/aebfalse.json"))
    rows, t = d["rows"], d["tests"]
    fig = plt.figure(figsize=(11.5, 5.2), facecolor=BG)
    a0, a1 = fig.add_axes([0.155, 0.13, 0.33, 0.58]), fig.add_axes([0.57, 0.13, 0.41, 0.58])
    for ax in (a0, a1):
        _style(ax)
        ax.set_axisbelow(True)
    top = 0.0
    for y, (a, name, col) in enumerate(ROWS):
        w = rows[a]["with"]
        k, n = w["rear_struck"], w["alarms"] / 10000
        lo, hi = poisson_ci(k, n)
        a0.barh(y, k / n, color=col, height=0.6)
        a0.plot([lo, hi], [y, y], color=FG, lw=1.4)
        a0.text(hi + 0.08, y, f"{k / n:.1f}\n(k = {k:.0f})", color=FG, fontsize=9, va="center")
        top = max(top, hi)
    a0.set_yticks(range(3), [r[1] for r in ROWS], color=FG, fontsize=9)
    a0.set_xlim(0, top * 1.3)
    a0.grid(False)
    a0.set_xlabel("cars with AEB struck from behind, per 10,000 false alarms", color=MUTED)
    a0.set_title("how often a false alarm ends in a crash", color=FG, fontsize=10.5, loc="left")
    b = t["break_even"]                                     # right: cost and benefit of the memory against the false-alarm rate
    x = np.geomspace(1, 1e5, 200)
    a1.plot(x, b["extra_rear_per_1000_alarms"] * x / 1000, color=ORANGE, lw=2.4)
    a1.axhline(b["strikes_prevented_per_1000km"], color=BLUE, lw=2.4)
    if np.isfinite(b["alarms_per_1000km"]):
        a1.axvspan(b["lo"], min(b["hi"], 1e5), color=FG, alpha=0.10, lw=0)
        a1.plot([b["alarms_per_1000km"]], [b["strikes_prevented_per_1000km"]], "o", color=FG, ms=7)
        a1.text(b["alarms_per_1000km"] * 0.62, b["strikes_prevented_per_1000km"] * 2.0, f"break-even at {b['alarms_per_1000km']:,.0f}\n(band: 95% interval)", color=FG,
                fontsize=9, ha="right", va="bottom")
    a1.text(1.3, b["strikes_prevented_per_1000km"] * 0.8, "pedestrian strikes the memory prevents", color=BLUE, fontsize=9, va="top")
    x0 = 30.0
    a1.text(x0 * 1.5, b["extra_rear_per_1000_alarms"] * x0 / 1000 * 0.8, "rear-end crashes it adds", color=ORANGE, fontsize=9, va="top")
    a1.set(xscale="log", yscale="log", xlim=(1, 1e5), ylim=(1e-3, 60))
    a1.set_xlabel("false alarms per 1000 km", color=MUTED)
    a1.set_ylabel("events per 1000 km", color=MUTED)
    a1.set_title("the memory's cost and benefit, if crashes scale with alarms", color=FG, fontsize=10.5, loc="left")
    h, s = t["H1_struck_mem_false_vs_raw_false"], t["S1_struck_mem_false_vs_instant"]
    fig.text(0.01, 0.94, "Emergency braking that sees ghosts: the driver behind decides what it costs", color=FG, fontsize=14, weight="bold")
    fig.text(0.01, 0.835, f"H1, 1 s memory vs none: crashes per km RR {h['RR']:.2f} (95% {h['lo']:.2f} to {h['hi']:.2f}), p {h['p']:.2g};  a reaction time vs none: k = {s['k'][0]} against {s['k'][1]}\n"
             f"Oakland at night, half of the cars and vans have AEB, {d['rate_per_hour']:.0f} false alarms per hour of driving (far above real systems), "
             f"{rows['mem_false']['copies']} copies x {d['seconds']:.0f} s per arm; whiskers: 95% Poisson", color=MUTED, fontsize=8.8)
    fig.savefig(out, dpi=110, facecolor=BG)
    plt.close(fig)
    print("wrote", out)


def gif(out="docs/img/aebfalse.gif", seed=93, r=30.0, hold=10):
    """A crash in the mem_false city: go back 3 s, replay the same state and random keys with and without the memory."""
    from matplotlib.animation import FuncAnimation, PillowWriter
    from avlab.aeb import SHARE
    from avlab.aeb_plot import fork
    from avlab.aebfalse import overrides
    from xnet import render as RD
    from xnet import sim as X

    def hit(s, d):  # the driver who runs into a car with AEB that is braking hard on a link (both at speed)
        la = d["lead"]
        return d["rear"] & (la >= 0) & X.aeb_equipped(s.uid, s.kind, s.av, SHARE)[la] & (s.v > 5.0) & (s.trk[la] == s.trk) & (s.hard[0][la] > 0)
    net, geo, info, slot, fr = fork(seed=seed, copies=16, max_s=600.0, before=3.0, after=4.0, base={}, hit_fn=hit,
                                    arms={"without": overrides("mem_false"), "with": overrides("raw_false")})
    first = fr["without"][0]
    k_hit = next(k for k in range(len(fr["without"])) if fr["without"][k].wreck_t[slot] > 0)
    q = fr["without"][k_hit]
    p = fr["without"][k_hit - 1]                             # the car right ahead just before the crash
    ahead = (p.trk == p.trk[slot]) & p.alive & (p.s > p.s[slot])
    lead = int(np.argmin(np.where(ahead, p.s, np.inf)))
    tr, mp, heads = RD.Tracks(net, geo), RD.Map(net, geo, info), RD.signal_heads(net, geo)
    cx, cy, _ = tr.pose(q.trk[[slot]], q.s[[slot]], q.length[[slot]])
    fig = plt.figure(figsize=(10.4, 7.6), facecolor=BG)
    fig.text(0.01, 0.955, "The same seven seconds twice: emergency braking stops for a pedestrian who is not there", color=FG, fontsize=13, weight="bold")
    fig.text(0.01, 0.92, "Oakland at night, same saved state and random keys. Orange ring: the car with the false alarm. Blue ring: the driver behind, who needs "
             f"{first.react[slot]:.1f} s to notice.", color=MUTED, fontsize=8.8)
    arts, axs, lines = [], [], []
    title = {"without": "1 s memory", "with": "no memory"}
    t = np.arange(len(fr["without"])) * X.DT
    for i, n in enumerate(("without", "with")):
        ax = fig.add_axes([0.01 + 0.495 * i, 0.30, 0.485, 0.565])
        ax.set_facecolor(RD.GROUND)
        mp.draw(ax, labels=False)
        ax.set(xlim=(cx[0] - r, cx[0] + r), ylim=(cy[0] - r * 0.86, cy[0] + r * 0.86), aspect="equal", xticks=[], yticks=[])
        b = fig.add_axes([0.06 + 0.495 * i, 0.075, 0.43, 0.17])
        _style(b)
        for c, col, name in ((lead, ORANGE, "car with the false alarm"), (slot, BLUE, "driver behind")):
            v = np.array([3.6 * f.v[c] for f in fr[n]])
            b.plot(t, v, color=col, lw=0.8, alpha=0.35)
            lines.append((b.plot([], [], color=col, lw=2.4)[0], v))
        top = 3.6 * max(f.v[c] for g in fr.values() for f in g for c in (lead, slot)) + 6
        b.set(xlim=(0, t[-1]), ylim=(0, top))
        b.set_xlabel("time [s]", color=MUTED, fontsize=9)
        b.set_ylabel("km/h", color=MUTED, fontsize=9)
        axs.append((ax, n))

    def draw(k):
        k = min(k, len(t) - 1)
        while arts:
            arts.pop().remove()
        for ax, n in axs:
            s = fr[n][k]
            arts.extend(RD.snapshot_artists(ax, net, geo, tr, s, True, heads))
            crash = s.wreck_t[slot] > 0
            for c, col in ((lead, ORANGE), (slot, "#ff7b72" if crash else BLUE)):
                x, y, _ = tr.pose(s.trk[[c]], s.s[[c]], s.length[[c]])
                arts.append(ax.scatter(x, y, s=560, facecolors="none", edgecolors=col, lw=2.2, zorder=11))
            ax.set_title(f"{title[n]}: {'rear-end crash' if crash else 'no crash'}", color="#ff7b72" if crash else FG, fontsize=12, weight="bold")
        for ln, v in lines:
            ln.set_data(t[:k + 1], v[:k + 1])
        return []

    FuncAnimation(fig, draw, frames=len(t) + hold).save(out, writer=PillowWriter(fps=10), dpi=70, savefig_kwargs={"facecolor": BG})
    plt.close(fig)
    print("wrote", out, "slots", slot, lead, "hit at", k_hit * X.DT, "headway T", float(first.T[slot]), "react", float(first.react[slot]),
          {n: (float(f[-1].wreck_t[slot]), float(f[-1].wreck_t[lead]), 3.6 * min(float(s.v[lead]) for s in f)) for n, f in fr.items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gif", action="store_true")
    a = ap.parse_args()
    figure()
    if a.gif:
        gif()


if __name__ == "__main__":
    main()
