"""Figure and GIF for `avlab.aebmiss` (missed pedestrians in emergency braking, `Behaviour.aeb_miss`).

    python -m avlab.aebmiss_plot          # docs/img/aebmiss.png from results/aebmiss/aebmiss.json
    python -m avlab.aebmiss_plot --gif    # also docs/img/aebmiss.gif: one strike by a flickering system, replayed with a memory
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from avlab.fogbank_plot import BG, FG, MUTED, _style  # noqa: E402

GREY, ORANGE, BLUE = "#8b949e", "#e69f00", "#56b4e9"  # Okabe-Ito
ROWS = [("none", "no AEB", GREY), ("persistent", "never sees half of the pedestrians", ORANGE), ("second", "misses in 1 s spells", ORANGE),
        ("flicker", "misses single 0.2 s frames", ORANGE), ("second_mem", "1 s spells + 1 s memory", BLUE),
        ("flicker_mem", "single frames + 1 s memory", BLUE), ("perfect", "never misses", GREY)]


def figure(out="docs/img/aebmiss.png"):
    from avlab.foglook_plot import poisson_ci
    from xnet import sim as X
    import jax.numpy as jnp
    d = json.load(open("results/aebmiss/aebmiss.json"))
    rows, t = d["rows"], d["tests"]
    fig = plt.figure(figsize=(11.5, 5.6), facecolor=BG)
    a0, a1 = fig.add_axes([0.035, 0.12, 0.33, 0.60]), fig.add_axes([0.62, 0.12, 0.36, 0.60])
    for ax in (a0, a1):
        _style(ax)
        ax.set_axisbelow(True)
    n = 40  # left: what one car's sensor reports about one pedestrian, from the simulator's own function
    show = [("persistent", 0.0, 0.0), ("second", 1.0, 0.0), ("flicker", 0.2, 0.0), ("second_mem", 1.0, 1.0), ("flicker_mem", 0.2, 1.0)]
    title = {a: s for a, s, _ in ROWS}
    uid, leg = jnp.array([12]), jnp.array([3])
    for i, (a, spell, hold) in enumerate(show):
        see = np.array([bool(X.aeb_sees(uid, leg, jnp.float32(50.0 + X.DT * k), d["miss"], spell, hold)[0]) for k in range(n)])
        y = len(show) - 1 - i
        for k in range(n):
            a0.barh(y, X.DT * 0.86, left=k * X.DT, height=0.42, color=(BLUE if see[k] else "#30363d"))
        a0.text(0, y + 0.29, title[a], color=FG, fontsize=9, va="bottom")
    a0.set(xlim=(0, n * X.DT), ylim=(-0.4, len(show) - 0.35), yticks=[])
    a0.grid(False)
    a0.set_xlabel("time [s]", color=MUTED)
    a0.set_title("one car, one pedestrian: blue = counts as seen", color=FG, fontsize=10.5, loc="left")
    top = 0.0
    for i, (a, name, col) in enumerate(ROWS):
        k, km = rows[a]["strikes"], rows[a]["veh_km"] / 1000
        lo, hi = poisson_ci(k, km)
        y = len(ROWS) - 1 - i
        a1.barh(y, k / km, color=col, height=0.6)
        a1.plot([lo, hi], [y, y], color=FG, lw=1.4)
        a1.text(hi + 0.08, y, f"{k / km:.2f} (k = {k})", color=FG, fontsize=9, va="center")
        top = max(top, hi)
    a1.grid(False, axis="y")
    a1.set_yticks(range(len(ROWS)), [r[1] for r in ROWS][::-1], color=FG, fontsize=9)
    a1.set_xlim(0, top * 1.33)
    a1.set_xlabel("pedestrian strikes per 1000 km driven by cars and vans", color=MUTED)
    a1.set_title("the simulated city at night", color=FG, fontsize=10.5, loc="left")
    h, s = t["H1_flicker_mem_vs_flicker"], t["S1_persistent_vs_flicker"]
    fig.text(0.01, 0.94, "Emergency braking that misses half of its frames: a short memory decides", color=FG, fontsize=14, weight="bold")
    fig.text(0.01, 0.845, f"H1, single-frame misses with vs without a 1 s memory: RR {h['RR']:.3f} (95% {h['lo']:.4f} to {h['hi']:.3f}), p {h['p']:.2g};  "
             f"without memory, never-seen vs single-frame: RR {s['RR']:.2f} ({s['lo']:.2f} to {s['hi']:.2f})\nOakland at night, all human-driven cars and "
             f"vans have AEB, {rows['none']['copies']} copies x {d['seconds']:.0f} s per arm, seeds {', '.join(map(str, d['seeds']))}; whiskers: 95% Poisson",
             color=MUTED, fontsize=8.8)
    fig.savefig(out, dpi=110, facecolor=BG)
    plt.close(fig)
    print("wrote", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gif", action="store_true")
    a = ap.parse_args()
    figure()
    if a.gif:
        from avlab.aeb import RANGE
        from avlab.aeb_plot import gif
        from avlab.aebmiss import MISS
        flick = dict(p_aeb=1.0, aeb_ped=RANGE, aeb_miss=MISS, aeb_miss_s=0.2)
        gif("docs/img/aebmiss.gif", title="The same seven seconds twice: emergency braking that misses half of its frames, without and with a memory",
            sub="Oakland at night, same saved state and random key. Left: the car lets go of the brake in every missed frame. Right: it remembers a pedestrian for 1 s.",
            names=("no memory", "1 s memory"), seed=83, share=1.0, arms={"without": flick, "with": dict(flick, aeb_hold_s=1.0)})


if __name__ == "__main__":
    main()
