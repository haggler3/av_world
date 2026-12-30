"""Figure and GIF for `avlab.aebconfirm` (emergency braking that waits for 2 detections in 3 steps).

    python -m avlab.aebconfirm_plot          # docs/img/aebconfirm.png from results/aebconfirm/aebconfirm.json
    python -m avlab.aebconfirm_plot --gif    # also docs/img/aebconfirm.gif: one strike by the raw system, replayed with confirmation
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from avlab.fogbank_plot import BG, FG, MUTED, _style  # noqa: E402

ORANGE, BLUE, RED = "#e69f00", "#56b4e9", "#ff7b72"
ROWS = [("conf_mem_long", "2 of 3, then memory,\nfalse detections last 1 s"), ("mem_long", "1 s memory,\nfalse detections last 1 s"),
        ("conf_mem", "2 of 3, then memory"), ("mem", "1 s memory"), ("raw", "every detection,\nno memory")]


def figure(out="docs/img/aebconfirm.png"):
    from avlab.foglook_plot import poisson_ci
    d = json.load(open("results/aebconfirm/aebconfirm.json"))
    rows, t = d["rows"], d["tests"]
    fig = plt.figure(figsize=(11.5, 5.6), facecolor=BG)
    ax = fig.add_axes([0.19, 0.12, 0.78, 0.60])
    _style(ax)
    ax.set_axisbelow(True)
    top = 0.0
    for y, (a, _) in enumerate(ROWS):
        w = rows[a]["with"]
        km, s, r = w["veh_m"] / 1e6, w["strikes"], w["rear_struck"]              # km: thousands of km
        ax.barh(y, s / km, color=BLUE, height=0.58)
        ax.barh(y, r / km, left=s / km, color=ORANGE, height=0.58)
        lo, hi = poisson_ci(s + r, km)
        ax.plot([lo, hi], [y, y], color=FG, lw=1.4)
        ax.text(hi, y, f"   {(s + r) / km:.2f}  ({s:.0f} strikes + {r:.0f} struck)", color=FG, fontsize=9.5, va="center")
        top = max(top, hi)
    ax.set_yticks(range(len(ROWS)), [r[1] for r in ROWS], color=FG, fontsize=9.5)
    ax.set_xlim(0, top * 1.32)
    ax.grid(False)
    ax.set_xlabel("crashes per 1000 km driven by cars with emergency braking", color=MUTED)
    fig.text(0.19, 0.745, "pedestrian strikes", color=BLUE, fontsize=11, weight="bold")
    fig.text(0.335, 0.745, "struck from behind", color=ORANGE, fontsize=11, weight="bold")
    h = t["H1_both_conf_mem_vs_raw"]
    fig.text(0.01, 0.94, "Emergency braking that waits for a second detection", color=FG, fontsize=14, weight="bold")
    fig.text(0.01, 0.84, f"H1, 2 of 3 then memory vs every detection: both crash types per km, RR {h['RR']:.2f} (95% {h['lo']:.2f} to {h['hi']:.2f}), p {h['p']:.2g}\n"
             f"Oakland at night, half of the cars and vans have AEB that misses half of its frames, {d['rate_per_hour']:.0f} false detections per hour of driving "
             f"(far above real systems),\n{rows['raw']['copies']} copies x {d['seconds']:.0f} s per arm; whiskers: 95% Poisson for the sum", color=MUTED, fontsize=8.8,
             va="center")
    fig.savefig(out, dpi=110, facecolor=BG)
    plt.close(fig)
    print("wrote", out)


def gif(out="docs/img/aebconfirm.gif", seed=103, r=26.0, hold=10):
    """A strike by a car of the raw system: go back 4 s, replay the same state and random keys with raw and with conf_mem. The strip below
    shows the single detections (the same draws in both) and when the car brakes hard."""
    import jax.numpy as jnp
    from matplotlib.animation import FuncAnimation, PillowWriter
    from avlab.aeb_plot import fork
    from avlab.aebconfirm import MISS, SHARE, overrides
    from avlab.aeb import RANGE
    from xnet import render as RD
    from xnet import sim as X
    net, geo, info, slot, fr = fork(seed=seed, copies=16, max_s=600.0, before=4.0, after=3.0, base={}, share=SHARE,
                                    arms={"without": overrides("raw"), "with": overrides("conf_mem")})
    raw = fr["without"]
    k_hit = next(k for k in range(len(raw)) if raw[k].wreck_t[slot] > 0)
    tr, mp, heads = RD.Tracks(net, geo), RD.Map(net, geo, info), RD.signal_heads(net, geo)
    p, q = raw[k_hit - 1], raw[k_hit]
    leg = int(np.argmax(np.where(q.ped_t <= 0, p.ped_t, 0.0)))                   # the crossing that ended with the strike
    cx, cy, _ = tr.pose(q.trk[[slot]], q.s[[slot]], q.length[[slot]])
    t = np.arange(len(raw)) * X.DT
    seen, brake, speed = {}, {}, {}
    for n, f in fr.items():
        ok = []
        for s in f[:-1]:
            x, y, _ = tr.pose(s.trk[[slot]], s.s[[slot]], s.length[[slot]])
            there = s.ped_t[leg] > 0 and np.hypot(x[0] - cx[0], y[0] - cy[0]) < RANGE and s.wreck_t[slot] <= 0
            ok.append((1 if bool(X.aeb_sees(jnp.asarray(s.uid[[slot]]), jnp.asarray([leg]), jnp.asarray(s.t), MISS, 0.2)[0]) else 0) if there else -1)
        seen[n] = np.array(ok)
        brake[n] = np.array([s.acc[slot] < -X.AEB["a_on"] and s.wreck_t[slot] <= 0 for s in f[1:]])
        speed[n] = np.array([3.6 * s.v[slot] for s in f])
    fig = plt.figure(figsize=(10.4, 7.6), facecolor=BG)
    fig.text(0.01, 0.955, "The same seven seconds twice: a flickering sensor, with and without confirmation", color=FG, fontsize=13, weight="bold")
    fig.text(0.01, 0.92, "Oakland at night, same saved state, random keys and sensor draws. Blue ring: the car. Pink dot: pedestrian. Dots below: filled = detected in "
             "that step, hollow = missed.", color=MUTED, fontsize=8.8)
    arts, axs = [], []
    title = {"without": "acts on every detection, no memory", "with": "waits for 2 of 3, then a 1 s memory"}
    for i, n in enumerate(("without", "with")):
        ax = fig.add_axes([0.01 + 0.495 * i, 0.30, 0.485, 0.565])
        ax.set_facecolor(RD.GROUND)
        mp.draw(ax, labels=False)
        ax.set(xlim=(cx[0] - r, cx[0] + r), ylim=(cy[0] - r * 0.86, cy[0] + r * 0.86), aspect="equal", xticks=[], yticks=[])
        b = fig.add_axes([0.06 + 0.495 * i, 0.075, 0.43, 0.17])
        _style(b)
        top = max(v.max() for v in speed.values()) * 1.45
        b.set(xlim=(0, t[-1]), ylim=(0, top))
        b.set_xlabel("time [s]", color=MUTED, fontsize=9)
        b.set_ylabel("km/h", color=MUTED, fontsize=9)
        b.text(t[-1] * 0.985, top * 0.70, "orange: hard braking", color=ORANGE, fontsize=8.5, ha="right", va="top")
        axs.append((ax, b, n, top))

    def draw(k):
        k = min(k, len(t) - 1)
        while arts:
            arts.pop().remove()
        for ax, b, n, top in axs:
            s = fr[n][k]
            arts.extend(RD.snapshot_artists(ax, net, geo, tr, s, True, heads))
            crash = s.wreck_t[slot] > 0
            x, y, _ = tr.pose(s.trk[[slot]], s.s[[slot]], s.length[[slot]])
            arts.append(ax.scatter(x, y, s=700, facecolors="none", edgecolors=RED if crash else BLUE, lw=2.2, zorder=11))
            ax.set_title(f"{title[n]}: {'strike' if crash else f'{speed[n][k]:.0f} km/h'}", color=RED if crash else FG, fontsize=11.5, weight="bold")
            arts.extend(b.plot(t[:k + 1], speed[n][:k + 1], color=BLUE, lw=2.2))
            on = np.nonzero(brake[n][:k])[0]
            for j in on:
                arts.append(b.axvspan(t[j], t[j + 1], color=ORANGE, alpha=0.35, lw=0))
            for val, face in ((1, FG), (0, "none")):
                j = np.nonzero(seen[n][:k] == val)[0]
                arts.append(b.scatter(t[j] + X.DT / 2, np.full(len(j), top * 0.87), s=26, facecolors=face, edgecolors=FG, lw=1.1, zorder=5))
        return []

    FuncAnimation(fig, draw, frames=len(t) + hold).save(out, writer=PillowWriter(fps=10), dpi=70, savefig_kwargs={"facecolor": BG})
    plt.close(fig)
    print("wrote", out, "slot", slot, "leg", leg, "hit at", k_hit * X.DT, "struck", {n: float(f[-1].wreck_t[slot]) > 0 for n, f in fr.items()},
          "km/h at the strike", 3.6 * float(p.v[slot]), "min km/h", {n: float(v.min()) for n, v in speed.items()}, {n: "".join("-01"[x + 1] for x in v) for n, v in seen.items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gif", action="store_true")
    a = ap.parse_args()
    figure()
    if a.gif:
        gif()


if __name__ == "__main__":
    main()
