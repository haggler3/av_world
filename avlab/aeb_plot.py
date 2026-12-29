"""Figure and GIF for `avlab.aeb` (emergency braking in human-driven cars, `Behaviour.p_aeb`).

    python -m avlab.aeb_plot          # docs/img/aeb.png from results/aeb/aeb.json
    python -m avlab.aeb_plot --gif    # also docs/img/aeb.gif: one pedestrian strike, replayed with emergency braking
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from avlab.fogbank_plot import BG, FG, MUTED, _style  # noqa: E402

COL = {"none": "#8b949e", "blind": "#e69f00", "seeing": "#56b4e9"}  # Okabe-Ito
NAME = {"none": "no AEB", "blind": "half have AEB,\nblind to\npedestrians", "seeing": "half have AEB,\nsees pedestrians\nin the dark"}


def _bar(ax, x, k, km, col, width=0.62):
    from avlab.foglook_plot import poisson_ci
    lo, hi = poisson_ci(k, km / 1000)
    r = k / (km / 1000)
    ax.bar(x, r, color=col, width=width)
    ax.plot([x, x], [lo, hi], color=FG, lw=1.4)
    return r, hi


def figure(out="docs/img/aeb.png"):
    d = json.load(open("results/aeb/aeb.json"))
    rows, t = d["rows"], d["tests"]
    fig = plt.figure(figsize=(11.5, 5.4), facecolor=BG)
    a0, a1 = fig.add_axes([0.07, 0.17, 0.40, 0.56]), fig.add_axes([0.57, 0.17, 0.41, 0.56])
    top = 0.0
    for ax in (a0, a1):
        _style(ax)
        ax.set_axisbelow(True)
        ax.set_ylabel("pedestrian strikes per 1000 vehicle-km", color=MUTED)
    for i, a in enumerate(COL):
        r, hi = _bar(a0, i, rows[a]["strikes"], rows[a]["veh_km"], COL[a])
        a0.text(i, hi + 0.06, f"{r:.2f}\n(k = {rows[a]['strikes']})", ha="center", va="bottom", color=FG, fontsize=9)
        top = max(top, hi)
        for j, g in enumerate(("without", "with")):
            s = rows[a]["split"][g]
            x = i + (j - 0.5) * 0.42
            r, hi = _bar(a1, x, s["strikes"], s["veh_m"] / 1000, COL[a], 0.36)
            if j:
                a1.patches[-1].set(hatch="///", edgecolor=BG)
            a1.text(x, hi + 0.06, f"{r:.2f}", ha="center", va="bottom", color=FG, fontsize=9)
            top = max(top, hi)
    for ax in (a0, a1):
        ax.set_xticks(range(3), [NAME[a] for a in COL], color=MUTED, fontsize=9)
        ax.set_ylim(0, top * 1.28)
    a0.set_title("whole city", color=FG, fontsize=10.5, loc="left")
    a1.set_title("cars and vans split by the AEB draw: solid = without, hatched = with\n(grey hatched: would have had it, a placebo)", color=FG, fontsize=9.5, loc="left")
    h, s = t["H1_seeing_vs_blind"], t["S1_blind_vs_none"]
    fig.text(0.01, 0.94, "Emergency braking at night: it has to see pedestrians in the dark", color=FG, fontsize=14, weight="bold")
    fig.text(0.01, 0.855, f"H1, seeing vs blind: RR {h['RR']:.2f} (95% {h['lo']:.2f} to {h['hi']:.2f}), p {h['p']:.2g};  blind vs none: "
             f"RR {s['RR']:.2f} ({s['lo']:.2f} to {s['hi']:.2f})\nOakland at night, drivers see pedestrians within {d['sight_ped']:.0f} m, "
             f"{rows['none']['copies']} copies x {d['seconds']:.0f} s per arm, seed {d['seed']}; whiskers: 95% Poisson", color=MUTED, fontsize=8.8)
    fig.savefig(out, dpi=110, facecolor=BG)
    plt.close(fig)
    print("wrote", out)


def fork(seed=52, copies=8, chunk_s=10.0, max_s=400.0, before=3.0, after=4.0, base=None, hit_key="ped_hit", share=None, arms=None, hit_fn=None):
    """Find a strike by a car in the AEB half in a city without AEB, go back to `before` seconds earlier and replay the same
    state and random key twice: without and with emergency braking. `base`: Behaviour overrides of the city (default: night);
    `hit_key`: which strikes count ("mid_hit": those between the junctions). `arms`: {"without": overrides, "with": overrides}
    compares two other systems the same way; the strikes come from the "without" city, by cars in the AEB draw at `share`.
    `hit_fn(state, diag)` -> [slots] bool replaces that rule for which events count. Returns (net, geo, info, slot, {name: states})."""
    import jax
    import jax.numpy as jnp
    from avlab.aeb import RANGE, SHARE, SIGHT
    from examples import _common as C
    from xnet import network as NW
    from xnet import sim as X
    net, geo, info = NW.build("oakland")
    J, nh = X.to_jnp(net), jnp.asarray(net["nh"])
    base = dict(sight_ped=SIGHT) if base is None else base
    share = SHARE if share is None else share
    arms = {"without": {}, "with": dict(p_aeb=SHARE, aeb_ped=RANGE)} if arms is None else arms
    off = C.calibrated(**base, **arms["without"])
    st = jax.vmap(X.reset, in_axes=(0, None, None))(jax.random.split(jax.random.PRNGKey(seed), copies), J, 1024)

    def one(s):
        o, d = X.step(s, J, off, nh, diag=True)
        hit = d[hit_key] & X.aeb_equipped(s.uid, s.kind, s.av, share) & (s.v > 8.0) if hit_fn is None else hit_fn(s, d)
        return o, jnp.where(hit.any(), jnp.argmax(hit), -1)
    chunk = jax.jit(lambda s: jax.lax.scan(lambda q, _: jax.vmap(one)(q), s, None, length=int(round(chunk_s / X.DT))))
    single = {n: jax.jit(lambda s, b=b: X.step(s, J, b, nh)) for n, b in
              (("without", off), ("with", C.calibrated(**base, **arms["with"])))}
    prev = None
    for _ in range(int(max_s / chunk_s)):
        nxt, who = chunk(st)
        who = np.asarray(who)
        if prev is not None and float(st.t[0]) > 60 and (who >= 0).any():
            i, e = np.argwhere(who >= 0)[0]
            slot, n0 = int(who[i, e]), int(round((chunk_s - before) / X.DT)) + int(i)
            s = jax.tree.map(lambda a: a[e], prev)
            for _ in range(n0):
                s = single["without"](s)
            out = {}
            for n, f in single.items():
                q, fr = s, [jax.tree.map(np.asarray, s)]
                for _ in range(int(round((before + after) / X.DT))):
                    q = f(q)
                    fr.append(jax.tree.map(np.asarray, q))
                out[n] = fr
            return net, geo, info, slot, out
        prev, st = st, nxt
    raise RuntimeError("no strike found; try another seed")


def gif(out="docs/img/aeb.gif", r=25.0, hold=10, title="The same seven seconds twice: a night-time strike, replayed with emergency braking",
        sub="Oakland at night; both replays start from the same saved state and random key; the driver sees pedestrians within 30 m",
        names=("without AEB", "with AEB"), **fork_kw):
    from matplotlib.animation import FuncAnimation, PillowWriter
    from xnet import render as RD
    from xnet import sim as X
    net, geo, info, slot, fr = fork(**fork_kw)
    ix = X.METRICS.index("pedestrian")
    hits = {n: int(f[-1].m[ix] - f[0].m[ix]) for n, f in fr.items()}
    k_hit = next(k for k in range(len(fr["without"])) if fr["without"][k].wreck_t[slot] > 0)
    tr, mp, heads = RD.Tracks(net, geo), RD.Map(net, geo, info), RD.signal_heads(net, geo)
    q = fr["without"][k_hit]
    cx, cy, _ = tr.pose(q.trk[[slot]], q.s[[slot]], q.length[[slot]])
    fig, axs = plt.subplots(1, 2, figsize=(10.4, 6.1), facecolor=BG)
    fig.subplots_adjust(0.01, 0.07, 0.99, 0.80, wspace=0.03)
    for ax in axs:
        ax.set_facecolor(RD.GROUND)
        mp.draw(ax, labels=False)
        ax.set(xlim=(cx[0] - r, cx[0] + r), ylim=(cy[0] - r, cy[0] + r), aspect="equal", xticks=[], yticks=[])
    fig.text(0.01, 0.945, title, color=FG, fontsize=13, weight="bold")
    fig.text(0.01, 0.895, sub, color=MUTED, fontsize=8.8)
    fig.text(0.01, 0.02, "blue ring: the car   red ring: it struck a pedestrian   pink dot: pedestrian crossing   other shapes: traffic   (played at 2x speed)", color=MUTED, fontsize=8.8)
    arts = []

    def draw(k):
        while arts:
            arts.pop().remove()
        for ax, (n, f) in zip(axs, fr.items()):
            s = f[min(k, len(f) - 1)]
            arts.extend(RD.snapshot_artists(ax, net, geo, tr, s, True, heads))
            x, y, _ = tr.pose(s.trk[[slot]], s.s[[slot]], s.length[[slot]])
            struck = s.wreck_t[slot] > 0
            arts.append(ax.scatter(x, y, s=700, facecolors="none", edgecolors="#ff7b72" if struck else COL["seeing"], lw=2.2, zorder=11))
            ax.set_title(f"{names[n == 'with']}: {'struck a pedestrian' if struck else f'{3.6 * s.v[slot]:.0f} km/h'}",
                         color="#ff7b72" if struck else (FG if n == "without" else COL["seeing"]), fontsize=12, weight="bold")
        return []

    FuncAnimation(fig, draw, frames=len(fr["without"]) + hold).save(out, writer=PillowWriter(fps=10), dpi=70, savefig_kwargs={"facecolor": BG})
    plt.close(fig)
    print("wrote", out, "strikes in the copy during the replay:", hits, "final speed", {n: float(f[-1].v[slot]) for n, f in fr.items()},
          "impact speed km/h", 3.6 * float(fr["without"][k_hit - 1].v[slot]), "min speed with AEB", 3.6 * min(float(s.v[slot]) for s in fr["with"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gif", action="store_true")
    a = ap.parse_args()
    figure()
    if a.gif:
        gif()


if __name__ == "__main__":
    main()
