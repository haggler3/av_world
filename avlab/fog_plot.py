"""Figure and GIF for `avlab.fog`.

    python -m avlab.fog_plot          # docs/img/fog.png from results/fog/fog.json
    python -m avlab.fog_plot --gif    # also docs/img/fog.gif: one Oakland copy, clear vs 20 m sight, same seed
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

BG, FG, MUTED, GRID = "#0d1117", "#e6edf3", "#8b949e", "#30363d"
BLUE, ORANGE = "#56b4e9", "#e69f00"  # Okabe-Ito


def figure(path="results/fog/fog.json", out="docs/img/fog.png"):
    from avlab.fog import poisson_test
    from examples._common import poisson_ci
    d = json.load(open(path))
    rows = sorted(d["rows"].values(), key=lambda r: -r["sight_m"] if r["sight_m"] > 0 else -1e9)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4.2), facecolor=BG)
    fig.subplots_adjust(0.08, 0.13, 0.97, 0.79, wspace=0.32)
    xs = [r["sight_m"] if r["sight_m"] > 0 else 160.0 for r in rows]
    rate = [1000 * r["crashes"] / r["veh_h"] for r in rows]
    ci = [poisson_ci(r["crashes"], r["veh_h"] / 1000) for r in rows]
    for ax in (a1, a2):
        ax.set_facecolor(BG)
        ax.tick_params(colors=MUTED)
        for s in ax.spines.values():
            s.set_color(GRID)
        ax.grid(color=GRID, lw=0.6)
        ax.set_xlim(170, 10)
        ax.set_xticks([160, 120, 80, 60, 40, 30, 20])
        ax.set_xticklabels(["clear", "120", "80", "60", "40", "30", "20"])
        ax.set_xlabel("human drivers' sight distance [m]", color=MUTED)
    lo = [max(r - c[0], 1e-9) for r, c in zip(rate, ci)]
    hi = [c[1] - r for r, c in zip(rate, ci)]
    a1.errorbar(xs, np.maximum(rate, 0.3), yerr=[lo, hi], color=BLUE, marker="o", lw=2, capsize=3)
    a1.set_yscale("log")
    a1.set_ylabel("crashes per 1000 vehicle-hours", color=MUTED)
    a1.set_title("crash rate (95 % interval)", color=FG, fontsize=11, loc="left")
    for x, r, row in zip(xs, rate, rows):
        a1.annotate(f"{row['crashes']}", (x, max(r, 0.3)), textcoords="offset points", xytext=(4, 6), color=FG, fontsize=8)
    sp = [r["speed_kmh"] for r in rows]
    a2.plot(xs, sp, color=ORANGE, marker="o", lw=2)
    a2.set_ylabel("mean speed of all vehicles [km/h]", color=MUTED)
    a2.set_title("drivers do not slow down", color=FG, fontsize=11, loc="left")
    a2.set_ylim(0, max(sp) * 1.25)
    a2.text(150, sp[0] * 1.08, "same desired speed in fog;\nspeed falls only once\ncrashes block the streets", color=MUTED, fontsize=8, va="bottom")
    t = d["tests"]["40.0"]
    fig.suptitle(f"Fog for human drivers (Oakland, all-human): at 40 m sight RR = {t['RR']:.1f} "
                 f"({t['lo']:.1f} to {t['hi']:.1f}) vs clear", color=FG, fontsize=12, x=0.08, ha="left", y=0.96)
    fig.text(0.08, 0.875, "count = crashes per level; 48 copies at clear and 40 m, 16 elsewhere; 600 s each after 120 s warm-up",
             color=MUTED, fontsize=8.5)
    fig.savefig(out, dpi=110, facecolor=BG)
    print("wrote", out)


def gif(out="docs/img/fog.gif", sight=20.0, seconds=40.0, seed=4):
    from examples import _common as C
    from xnet import network as NW
    from xnet import render as R
    from xnet import sim as X
    net, geo, info = NW.build("oakland")
    frames = {}
    for s in (0.0, sight):
        sim = X.Sim(net, n_slots=1024, n_envs=1, beh=C.calibrated(sight=s), seed=seed)
        sim.run(120.0)
        frames[s] = sim.run(seconds, record=(0, 2))
    st = frames[sight][-1]
    counts = np.bincount(st.trk[st.alive] // 2, minlength=2 * len(net["link_len"]))
    sig = np.nonzero(net["node_signal"])[0]
    busy = max(sig, key=lambda nd: sum(counts[l] for l in np.nonzero(net["link_end"] == nd)[0]))
    R.animate(net, geo, info, frames[sight], out, zoom=(geo.node_xy[busy], 90.0),
              title=f"Fog: human drivers see {sight:.0f} m ahead (Oakland, same seed as clear)", fps=10, dpi=60)
    m0 = np.asarray(frames[0.0][0].m)
    for s in frames:
        d = dict(zip(X.METRICS, np.asarray(frames[s][-1].m) - np.asarray(frames[s][0].m)))
        print(f"sight {s}: crashes in the clip {int(sum(d[c] for c in X.CRASH_NAMES))}")
    del m0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gif", action="store_true")
    a = ap.parse_args()
    figure()
    if a.gif:
        gif()


if __name__ == "__main__":
    main()
