"""Figure and GIF for `avlab.fogspeed`.

    python -m avlab.fogspeed_plot          # docs/img/fogspeed.png from results/fogspeed/fogspeed.json
    python -m avlab.fogspeed_plot --gif    # also docs/img/fogspeed.gif: a fast-link fog crash replayed against a clear city
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402

from avlab.fogbank_plot import BG, FG, GRID, MUTED, _style  # noqa: E402

COL = {"clear": "#56b4e9", "bank": "#e69f00", "fast": "#e69f00", "slow": "#009e73"}  # Okabe-Ito
PATH = "results/fogspeed/fogspeed.json"


def figure(path=PATH, out="docs/img/fogspeed.png"):
    from examples._common import poisson_ci
    from xnet import network as NW
    d = json.load(open(path))
    c, an, su = d["counts"], d["analysis"], d["setup"]
    net, geo, _ = NW.build("oakland")
    fig = plt.figure(figsize=(12, 5.0), facecolor=BG)
    a0 = fig.add_axes([0.01, 0.06, 0.29, 0.70])
    a1 = fig.add_axes([0.36, 0.12, 0.25, 0.62])
    a2 = fig.add_axes([0.80, 0.12, 0.18, 0.62])
    a0.set_facecolor(BG)
    a0.add_collection(LineCollection([np.asarray(p) for p in geo.link_pts], colors=GRID, linewidths=0.8))
    for reg, lw in (("slow", 1.8), ("fast", 3.4)):
        a0.add_collection(LineCollection([np.asarray(geo.link_pts[i]) for i in d["regions"][reg]], colors=COL[reg], linewidths=lw))
    a0.autoscale()
    a0.set_aspect("equal")
    a0.axis("off")
    m = d["masks"]
    a0.text(0.0, -0.01, f"orange: all {m['fast']['links']} links at 56-64 km/h ({m['fast']['length_m'] / 1000:.1f} km)",
            color=COL["fast"], transform=a0.transAxes, fontsize=8.5, va="top")
    a0.text(0.0, -0.07, f"green: {m['slow']['links']} random 40 km/h links ({m['slow']['length_m'] / 1000:.1f} km)",
            color=COL["slow"], transform=a0.transAxes, fontsize=8.5, va="top")
    a0.set_title("fog bank: 40 m sight on both sets", color=FG, fontsize=10, loc="left")
    regs = [("fast", "56-64 km/h\nfogged"), ("slow", "40 km/h\nfogged"), ("rest", "40 km/h\nclear")]
    for j, (reg, _) in enumerate(regs):
        for k, arm in enumerate(("clear", "bank")):
            kk, t = c[reg][arm]
            r = 1000 * kk / t
            lo, hi = poisson_ci(kk, t / 1000)
            x = j + (k - 0.5) * 0.34
            a1.errorbar(x, r, yerr=[[r - lo], [hi - r]], color=COL[arm], marker="o", ms=8, lw=2, capsize=4)
            a1.annotate(f"{kk}", (x, hi), textcoords="offset points", xytext=(0, 4), ha="center", color=FG, fontsize=8)
    a1.set_xticks(range(3), [r[1] for r in regs], fontsize=8.5)
    a1.set_xlim(-0.6, 2.6)
    _style(a1)
    a1.set_ylim(0, None)
    a1.set_ylabel("crashes per 1000 vehicle-hours", color=MUTED)
    a1.set_title("crash rate by street (95 % interval)", color=FG, fontsize=10, loc="left")
    a1.text(0.98, 0.97, "clear city", color=COL["clear"], transform=a1.transAxes, ha="right", va="top", fontsize=9)
    a1.text(0.98, 0.90, "fog bank", color=COL["bank"], transform=a1.transAxes, ha="right", va="top", fontsize=9)
    rows = [(an["H1_fast"], "56-64 km/h fogged\n(H1)"), (an["S2_new_fast_links"], "10 fast links not\nin 12-10 bank (S2)"),
            (an["descriptive_slow"], "40 km/h fogged"), (an["descriptive_rest"], "40 km/h clear"),
            (an["S1_interaction_fast_vs_slow"], "fast / slow ratio\n(S1 interaction)")]
    rows = [(h, lab) for h, lab in rows if np.isfinite(h["rr"]) and h["rr"] > 0]
    for i, (h, lab) in enumerate(rows):
        a2.errorbar(h["rr"], i, xerr=[[h["rr"] - h["lo"]], [h["hi"] - h["rr"]]], color=COL["bank"], marker="o", ms=7, lw=2, capsize=4)
        a2.text(h["hi"] * 1.08, i, f"{h['rr']:.2f}, p {h['p']:.2g}", va="center", color=FG, fontsize=8)
    a2.axvline(1, color=MUTED, lw=1, ls="--")
    a2.set_xscale("log")
    a2.set_yticks(range(len(rows)), [k[1] for k in rows], fontsize=8)
    a2.set_ylim(len(rows) - 0.4, -0.6)
    xs = [h["lo"] for h, _ in rows] + [h["hi"] for h, _ in rows]
    a2.set_xlim(max(min(xs) * 0.7, 0.05), max(xs) * 6)
    _style(a2)
    a2.grid(color=GRID, lw=0.6, axis="x")
    a2.set_xlabel("rate ratio, fog bank / clear", color=MUTED)
    a2.set_title("rate ratio (95 % interval)", color=FG, fontsize=10, loc="left")
    h = an["H1_fast"]
    fig.text(0.01, 0.95, f"Fog on fast streets: 40 m sight raises crashes on 56-64 km/h links {h['rr']:.2f}x "
             f"({h['lo']:.2f} to {h['hi']:.2f}), p = {h['p']:.2g}", color=FG, fontsize=12.5, weight="bold")
    fig.text(0.01, 0.9, f"pre-registered test of the 2026-12-10 post hoc split; {su['copies']} copies per arm, 600 s, "
             f"all-human calibrated drivers, seed {su['seed']}; masks from avlab.linkmask", color=MUTED, fontsize=8.5)
    fig.savefig(out, dpi=110, facecolor=BG)
    print("wrote", out)


def gif(path=PATH, out="docs/img/fogspeed.gif"):
    """Replay the first bank-arm crash on a fast link (copy and time from the results file) against a clear city."""
    from avlab.fogbank_plot import gif as bank_gif
    from xnet import network as NW
    d = json.load(open(path))
    su, ev = d["setup"], d["events"]
    fast = set(d["regions"]["fast"])
    hits = [(t, c, l) for t, c, l in zip(ev["t"], ev["copy"], ev["link"]) if c >= su["copies"] and l in fast and t > 25]
    t, copy, link = sorted(hits)[0]
    net, _, _ = NW.build("oakland")
    mask = np.zeros(len(net["link_len"]), bool)
    mask[d["regions"]["fast"] + d["regions"]["slow"]] = True
    bank_gif(out=out, sight=su["sight"], seed=su["seed"], copy=copy, t_crash=t, E=2 * su["copies"], mask=mask,
             title="Fog on a fast street: same city, same seed", fallback_link=link)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gif", action="store_true")
    a = ap.parse_args()
    figure()
    if a.gif:
        gif()


if __name__ == "__main__":
    main()
