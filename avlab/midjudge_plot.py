"""Figure and GIF for `avlab.midjudge` (pedestrians who judge a gap by distance, `Behaviour.mid_judge`).

    python -m avlab.midjudge_plot          # docs/img/midjudge.png from results/midjudge/midjudge.json
    python -m avlab.midjudge_plot --gif    # also docs/img/midjudge.gif: one strike, replayed with a pedestrian who judges time
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from avlab.fogbank_plot import BG, FG, MUTED, _style  # noqa: E402

COL = {"time": "#56b4e9", "dist": "#e69f00"}  # Okabe-Ito
NAME = {"time": "judge time", "dist": "judge distance"}
PED = "#f778ba"


def figure(out="docs/img/midjudge.png"):
    from avlab.foglook_plot import poisson_ci
    d = json.load(open("results/midjudge/midjudge.json"))
    rows, t, vref = d["rows"], d["tests"], d["mid_vref"]
    fig = plt.figure(figsize=(11.5, 5.4), facecolor=BG)
    axs = [fig.add_axes([0.07, 0.13, 0.38, 0.60]), fig.add_axes([0.56, 0.13, 0.42, 0.60])]
    for ax in axs:
        _style(ax)
        ax.set_axisbelow(True)
    ax, v = axs[0], np.linspace(15, 60, 100)  # the rule: time left when the car is as near as the pedestrian allows
    g = 2.77
    ax.plot(v, np.full_like(v, g) + 3.6 / v, color=COL["time"], lw=2.4)
    ax.plot(v, (1 + vref * g) / (v / 3.6), color=COL["dist"], lw=2.4)
    ax.text(59, g + 0.2, "judge time", color=COL["time"], fontsize=10, ha="right")
    ax.text(22, (1 + vref * g) / (22 / 3.6) + 0.25, "judge distance", color=COL["dist"], fontsize=10)
    ax.axhline(g, color=MUTED, lw=1, ls=":")
    ax.text(15.5, g - 0.38, "time to cross one lane", color=MUTED, fontsize=9)
    ax.set(ylim=(0, 7.2), xlim=(15, 60))
    ax.set_xlabel("speed of the car [km/h]", color=MUTED)
    ax.set_ylabel("shortest accepted time gap [s]", color=MUTED)
    ax.set_title("the rule, for the median pedestrian", color=FG, fontsize=10.5, loc="left")
    ax, top = axs[1], 0.0
    for j in ("time", "dist"):
        pts = []
        for i, a in enumerate((f"{j}_posted", f"{j}_30")):
            k, n = rows[a]["strikes"], rows[a]["crossings"] / 1000
            lo, hi = poisson_ci(k, n)
            x = i + (-0.03 if j == "time" else 0.03)
            ax.plot([x, x], [lo, hi], color=COL[j], lw=1.6)
            pts.append((x, k / n))
            top = max(top, hi)
            side = -1 if i == 0 else 1
            ax.text(x + 0.09 * side, k / n, f"{NAME[j]}\n{k / n:.2f} (k = {k})", color=COL[j], fontsize=9, va="center", ha="right" if i == 0 else "left")
        ax.plot(*zip(*pts), color=COL[j], lw=2.4, marker="o", ms=7)
    ax.set(xlim=(-0.62, 1.62), ylim=(0, top * 1.12))
    ax.set_xticks([0, 1], ["posted limits", "30 km/h everywhere"], color=MUTED)
    ax.set_ylabel("strikes per 1000 crossings", color=MUTED)
    ax.set_title("the simulated city", color=FG, fontsize=10.5, loc="left")
    h, a, b = t["H1_interaction"], t["S1_limit_dist"], t["limit_time"]
    fig.text(0.01, 0.94, "Pedestrians who judge a gap by distance, and a 30 km/h limit", color=FG, fontsize=14, weight="bold")
    fig.text(0.01, 0.855, f"30 km/h vs posted limits: RR {a['RR']:.2f} (95% {a['lo']:.2f} to {a['hi']:.2f}) for distance judges, {b['RR']:.2f} "
             f"({b['lo']:.2f} to {b['hi']:.2f}) for time judges.  H1, their ratio: {h['RRR']:.2f} ({h['lo']:.2f} to {h['hi']:.2f}), p {h['p']:.2g}\n"
             f"Oakland by day, {rows['time_30']['copies']} copies x {d['seconds']:.0f} s per arm, seeds {', '.join(map(str, d['seeds']))}; whiskers: 95% Poisson",
             color=MUTED, fontsize=8.8)
    fig.savefig(out, dpi=110, facecolor=BG)
    plt.close(fig)
    print("wrote", out)


def fork(seed=75, copies=8, chunk_s=10.0, max_s=400.0, before=5.0, after=3.0):
    """Find a strike of a pedestrian who judges distance, go back `before` seconds and replay the same state and random key with
    pedestrians who judge time. Takes the first strike above 8 m/s in whose replay that pedestrian does not step out.
    Returns (net, geo, info, slot, link, first step on the road, {name: states})."""
    import jax
    import jax.numpy as jnp
    from avlab.midblock import RATE
    from examples import _common as C
    from xnet import network as NW
    from xnet import sim as X
    net, geo, info = NW.build("oakland")
    J, nh, L = X.to_jnp(net), jnp.asarray(net["nh"]), len(net["link_len"])
    beh = {n: C.calibrated(mid_rate=RATE, mid_judge=q) for n, q in (("dist", 1.0), ("time", 0.0))}
    st = jax.vmap(X.reset, in_axes=(0, None, None))(jax.random.split(jax.random.PRNGKey(seed), copies), J, 1024)

    def one(s):
        o, d = X.step(s, J, beh["dist"], nh, diag=True)
        hit = d["mid_hit"] & (s.v > 8.0) & (s.trk < 2 * L)
        return o, jnp.where(hit.any(), jnp.argmax(hit), -1)
    chunk = jax.jit(lambda s: jax.lax.scan(lambda q, _: jax.vmap(one)(q), s, None, length=int(round(chunk_s / X.DT))))
    single = {n: jax.jit(lambda s, b=b: X.step(s, J, b, nh)) for n, b in beh.items()}
    prev = None
    for _ in range(int(max_s / chunk_s)):
        nxt, who = chunk(st)
        for i, e in (np.argwhere(np.asarray(who) >= 0) if prev is not None and float(st.t[0]) > 60 else ()):
            slot, n0 = int(who[i, e]), int(round((chunk_s - before) / X.DT)) + int(i)
            s = jax.tree.map(lambda a: a[e], prev)
            for _ in range(n0):
                s = single["dist"](s)
            out = {}
            for n, f in single.items():
                q, fr = s, [jax.tree.map(np.asarray, s)]
                for _ in range(int(round((before + after) / X.DT))):
                    q = f(q)
                    fr.append(jax.tree.map(np.asarray, q))
                out[n] = fr
            k_hit = next((k for k, q in enumerate(out["dist"]) if q.wreck_t[slot] > 0), 0)
            if k_hit == 0:  # rounding in the single-copy program can change a near thing: take the next strike
                continue
            link = int(out["dist"][k_hit - 1].trk[slot]) // 2
            on = [k for k in range(k_hit) if out["dist"][k].mid[1][link] > 0]
            if on and on[0] > 2 and not any(q.mid[1][link] > 0 for q in out["time"]) and not any(q.wreck_t[slot] > 0 for q in out["time"]):
                return net, geo, info, slot, link, on[0], out
        prev, st = st, nxt
    raise RuntimeError("no strike found; try another seed")


def gif(out="docs/img/midjudge.gif", r=25.0, hold=12):
    from matplotlib.animation import FuncAnimation, PillowWriter
    from xnet import render as RD
    from xnet import sim as X
    net, geo, info, slot, link, k_on, fr = fork()
    tr, mp, heads = RD.Tracks(net, geo), RD.Map(net, geo, info), RD.signal_heads(net, geo)
    q = fr["dist"][k_on]
    x_ped, v0 = float(q.mid[0][link]), float(q.v[slot])
    gap = x_ped - float(q.s[slot]) if int(q.trk[slot]) // 2 == link else float("nan")  # nan: the car was still in the junction
    px, py, th = (float(a[0]) for a in tr.pose(np.array([2 * link]), np.array([x_ped]), np.zeros(1)))
    off = (net["link_lanes"][link] - 0.5) * X.MID["lane"]
    kerb = (px + np.sin(th) * off, py - np.cos(th) * off)
    fig, axs = plt.subplots(1, 2, figsize=(10.4, 6.1), facecolor=BG)
    fig.subplots_adjust(0.01, 0.07, 0.99, 0.80, wspace=0.03)
    for ax in axs:
        ax.set_facecolor(RD.GROUND)
        mp.draw(ax, labels=False)
        ax.set(xlim=(px - r, px + r), ylim=(py - r, py + r), aspect="equal", xticks=[], yticks=[])
    fig.text(0.01, 0.945, "The same eight seconds twice: a pedestrian who judges distance, and one who judges time", color=FG, fontsize=13, weight="bold")
    where = f"the car is {gap:.0f} m away at {3.6 * v0:.0f} km/h, {gap / v0:.1f} s" if gap == gap else f"the car comes at {3.6 * v0:.0f} km/h"
    fig.text(0.01, 0.895, f"Oakland by day, same saved state and random key. As the pedestrian on the left steps out, {where}.", color=MUTED, fontsize=8.8)
    fig.text(0.01, 0.02, "blue ring: the car   red ring: it struck the pedestrian   pink dot: on the road   pink circle: stays at the kerb   (played at 2x speed)",
             color=MUTED, fontsize=8.8)
    arts = []

    def draw(k):
        while arts:
            arts.pop().remove()
        for ax, n in zip(axs, ("dist", "time")):
            s = fr[n][min(k, len(fr[n]) - 1)]
            arts.extend(RD.snapshot_artists(ax, net, geo, tr, s, True, heads))
            x, y, _ = tr.pose(s.trk[[slot]], s.s[[slot]], s.length[[slot]])
            struck = s.wreck_t[slot] > 0
            arts.append(ax.scatter(x, y, s=700, facecolors="none", edgecolors="#ff7b72" if struck else COL["time"], lw=2.2, zorder=11))
            if n == "time" and k >= k_on:
                arts.append(ax.scatter(*kerb, s=70, facecolors="none", edgecolors=PED, lw=2, zorder=12))
            what = "struck" if struck else ("waits" if n == "time" and k >= k_on else ("steps out" if n == "dist" and k >= k_on else "looks for a gap"))
            ax.set_title(f"judges {'distance' if n == 'dist' else 'time'}: {what}", color="#ff7b72" if struck else FG, fontsize=12, weight="bold")
        return []

    FuncAnimation(fig, draw, frames=len(fr["dist"]) + hold).save(out, writer=PillowWriter(fps=10), dpi=70, savefig_kwargs={"facecolor": BG})
    plt.close(fig)
    print("wrote", out, "gap m", gap, "car km/h", 3.6 * v0, "lanes", net["link_lanes"][link])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gif", action="store_true")
    a = ap.parse_args()
    figure()
    if a.gif:
        gif()


if __name__ == "__main__":
    main()
