"""Figure and GIF for `avlab.vslwho` (who ignores the fog speed limit: the fastest drivers or a random share).

    python -m avlab.vslwho_plot          # docs/img/vslwho.png from results/vslwho/vslwho.json
    python -m avlab.vslwho_plot --gif    # also docs/img/vslwho.gif: a crash with the fastest quarter ignoring, replayed with
                                         # a random quarter ignoring (same random key)
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from avlab.fogbank_plot import BG, FG, GRID, MUTED, _style  # noqa: E402

COL = {"rand": "#56b4e9", "fast": "#d55e00"}  # Okabe-Ito
LAB = {"rand": "a random 25 % ignore", "fast": "the fastest 25 % ignore"}
REG = (("fast", "16 fast fogged streets\n(limit 40 km/h, was 56-64)"), ("slow", "158 fogged 40 km/h streets\n(no change)"),
       ("city", "whole city"))
PATH = "results/vslwho/vslwho.json"


def figure(path=PATH, out="docs/img/vslwho.png"):
    from avlab.vslwho import expected_rr
    from examples._common import poisson_ci
    d = json.load(open(path))
    rc, an, su = d["region_counts"], d["analysis"], d["setup"]
    fig = plt.figure(figsize=(12, 5.4), facecolor=BG)
    a1 = fig.add_axes([0.06, 0.14, 0.5, 0.64])
    a2 = fig.add_axes([0.66, 0.14, 0.31, 0.64])
    for j, (r, lab) in enumerate(REG):
        for i, a in enumerate(("rand", "fast")):
            k, t = rc[r][a]
            rate = 1000 * k / t
            lo, hi = poisson_ci(k, t / 1000)
            x = j + (i - 0.5) * 0.36
            a1.bar(x, rate, width=0.32, color=COL[a])
            a1.errorbar(x, rate, yerr=[[rate - lo], [hi - rate]], color=FG, lw=1.2, capsize=4)
            a1.text(x, hi, f"{k}", ha="center", va="bottom", color=COL[a], fontsize=9)
    a1.set_xticks(range(len(REG)), [r[1] for r in REG], color=FG, fontsize=8.5)
    _style(a1)
    a1.set_ylim(0, a1.get_ylim()[1] * 1.15)
    a1.set_ylabel("crashes per 1000 vehicle-hours", color=MUTED)
    a1.set_title("crash rate (95 % interval; numbers = crash events)", color=FG, fontsize=10, loc="left")
    ym = a1.get_ylim()[1]
    for i, a in enumerate(("rand", "fast")):
        a1.text(1.6, ym * (0.92 - 0.08 * i), LAB[a], color=COL[a], fontsize=9.5, weight="bold")
    b = np.linspace(0, 14, 141)
    c = su["comply"]
    a2.plot(b, [expected_rr(c, x, 20001) for x in b], color=MUTED, lw=1.5)
    a2.text(9.5, expected_rr(c, 9.5, 20001) * 1.08, "model:\nrate ~ v0f^b", color=MUTED, fontsize=8.5, ha="right")
    h = an["H1_fast_vs_rand_Ff"]
    a2.axhspan(h["lo"], min(h["hi"], 8), color=COL["fast"], alpha=0.18, lw=0)
    a2.axhline(h["rr"], color=COL["fast"], lw=2)
    a2.text(0.3, h["rr"] * 1.04, f"observed on fast streets {h['rr']:.2f}\n({h['lo']:.2f} to {h['hi']:.2f}), p {h['p']:.2g}",
            color=COL["fast"], fontsize=8.5, va="bottom")
    a2.axhline(1, color=MUTED, lw=0.8, ls="--")
    _style(a2)
    a2.grid(color=GRID, lw=0.6)
    a2.set_ylim(0.3, max(3.2, min(h["hi"], 8) * 1.1))
    a2.set_xlabel("speed exponent b", color=MUTED)
    a2.set_ylabel("rate ratio, fastest / random", color=MUTED)
    a2.set_title("H1 against the speed-power model", color=FG, fontsize=10, loc="left")
    verdict = "more" if h["rr"] > 1 and h["p"] < 0.05 else "not clearly more"
    fig.text(0.01, 0.95, f"Fog limit ignored by the fastest quarter: {h['rr']:.2f}x the crashes of a random quarter "
             f"({verdict})", color=FG, fontsize=12.5, weight="bold")
    sp = d["speed_kmh"]
    fig.text(0.01, 0.9, f"Oakland, fog bank at {su['sight']:.0f} m sight, 40 km/h limit on the 16 fast streets, 75 % obey "
             f"(Behaviour.vsl_comply_fast), {su['copies']} copies per arm, seed {su['seed']}, 600 s; city km/h "
             f"{sp['rand']:.2f} (random) / {sp['fast']:.2f} (fastest)", color=MUTED, fontsize=8.5)
    fig.savefig(out, dpi=110, facecolor=BG)
    print("wrote", out)


def gif(out="docs/img/vslwho.gif", path=PATH):
    """Replay the first crash on a fast street in the 'fast' arm with the same key in the 'rand' arm."""
    from avlab import fogspeed as FS
    from avlab.fogbank_plot import gif as bank_gif
    from xnet import network as NW
    d = json.load(open(path))
    su, ev = d["setup"], d["events"]
    net, _, _ = NW.build("oakland")
    fast, slow = FS.masks(net, su["slow_k"], su["slow_seed"], su["cut_kmh"])
    n = su["copies"]
    hits = sorted((t, c, l) for t, c, l in zip(ev["t"], ev["copy"], ev["link"]) if n <= c < 2 * n and fast[l] and t > 25)
    t, copy, link = hits[0]
    base = dict(sight=su["sight"], vsl=su["vsl_kmh"] / 3.6, vsl_comply=su["comply"])
    panels = (("rand", base | dict(vsl_comply_fast=0.0), "a random quarter ignores the 40 km/h limit", COL["rand"]),
              ("fast", base | dict(vsl_comply_fast=1.0), "the fastest quarter ignores it", COL["fast"]))
    bank_gif(out=out, sight=su["sight"], seed=su["seed"], copy=copy, t_crash=t, E=2 * n, mask=fast | slow,
             title="Who ignores the fog limit: same city, same random key", fallback_link=link, panels=panels,
             extra={"link_vsl": fast},
             subtitle=f"copy {copy} replayed from 20 s before a crash on a fast fogged street; city-wide counters; 4x real time")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gif", action="store_true")
    a = ap.parse_args()
    figure()
    if a.gif:
        gif()


if __name__ == "__main__":
    main()
