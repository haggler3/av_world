"""Figure and GIF for `avlab.speedcause`.

    python -m avlab.speedcause_plot          # docs/img/speedcause.png from results/speedcause/speedcause.json
    python -m avlab.speedcause_plot --gif    # also docs/img/speedcause.gif: a fog crash on a 40 km/h street raised to 56 km/h
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from avlab.fogbank_plot import BG, FG, GRID, MUTED, _style  # noqa: E402

COL = {"clear": "#56b4e9", "bank": "#e69f00", "40": "#009e73", "56": "#d55e00"}  # Okabe-Ito
PATH = "results/speedcause/speedcause.json"
# (run, region, label, limit class)
ROWS = [("base", "slow", "158 streets at 40 km/h\n(2026-12-11)", "40"), ("raise", "slow", "same streets\nraised to 56 km/h", "56"),
        ("base", "fast", "16 streets at 56-64 km/h\n(2026-12-11)", "56"), ("lower", "fast", "same streets\nlowered to 40 km/h", "40")]


def figure(path=PATH, out="docs/img/speedcause.png"):
    from avlab.speedcause import rr
    from examples._common import poisson_ci
    d = json.load(open(path))
    c, an = d["counts"], d["analysis"]
    fig = plt.figure(figsize=(12, 5.2), facecolor=BG)
    a1 = fig.add_axes([0.06, 0.17, 0.40, 0.58])
    a2 = fig.add_axes([0.66, 0.17, 0.25, 0.58])
    for j, (run, reg, lab, cls) in enumerate(ROWS):
        for k, arm in enumerate(("clear", "bank")):
            kk, t = c[run][reg][arm]
            r = 1000 * kk / t
            lo, hi = poisson_ci(kk, t / 1000)
            x = j + (k - 0.5) * 0.34
            a1.errorbar(x, r, yerr=[[r - lo], [hi - r]], color=COL[arm], marker="o", ms=8, lw=2, capsize=4)
            a1.annotate(f"{kk}", (x, hi), textcoords="offset points", xytext=(0, 4), ha="center", color=FG, fontsize=8)
    a1.set_xticks(range(4), [r[2] for r in ROWS], fontsize=8)
    for t_, (_, _, _, cls) in zip(a1.get_xticklabels(), ROWS):
        t_.set_color(COL[cls])
    a1.axvline(1.5, color=GRID, lw=1)
    a1.set_xlim(-0.6, 3.6)
    _style(a1)
    a1.set_ylim(0, a1.get_ylim()[1] * 1.1)
    a1.set_ylabel("crashes per 1000 vehicle-hours", color=MUTED)
    a1.set_title("crash rate on the fogged streets (95 % interval; number = crashes)", color=FG, fontsize=10, loc="left")
    a1.text(0.02, 0.97, "clear city", color=COL["clear"], transform=a1.transAxes, va="top", fontsize=9)
    a1.text(0.02, 0.90, "fog bank, 40 m sight", color=COL["bank"], transform=a1.transAxes, va="top", fontsize=9)
    rows = [(rr(c[run][reg]), lab.split("\n")[0] + " " + lab.split("\n")[1] if "\n" in lab else lab, cls) for run, reg, lab, cls in ROWS]
    labels = ["40 km/h streets", "raised to 56 (H1)", "56-64 km/h streets", "lowered to 40"]
    for i, ((h, _, cls), lab) in enumerate(zip(rows, labels)):
        a2.errorbar(h["rr"], i, xerr=[[h["rr"] - h["lo"]], [h["hi"] - h["rr"]]], color=COL[cls], marker="o", ms=7, lw=2, capsize=4)
        a2.text(h["hi"] * 1.1, i, f"{h['rr']:.2f}", va="center", color=FG, fontsize=8.5)
    a2.axvline(1, color=MUTED, lw=1, ls="--")
    a2.set_xscale("log")
    a2.set_yticks(range(4), labels, fontsize=8.5)
    for t_, (_, _, cls) in zip(a2.get_yticklabels(), rows):
        t_.set_color(COL[cls])
    a2.set_ylim(3.5, -0.6)
    xs = [h["lo"] for h, _, _ in rows] + [h["hi"] for h, _, _ in rows]
    a2.set_xlim(max(min(xs) * 0.6, 0.05), max(xs) * 4)
    _style(a2)
    a2.grid(color=GRID, lw=0.6, axis="x")
    a2.set_xlabel("rate ratio, fog bank / clear", color=MUTED)
    a2.set_title("fog rate ratio (95 % interval)", color=FG, fontsize=10, loc="left")
    s1, s2 = an["S1_raised_vs_base_slow"], an["S2_lowered_vs_base_fast"]
    fig.text(0.01, 0.865, f"ratio of rate ratios, raised / 40 km/h: {s1['rr']:.2f} ({s1['lo']:.2f} to {s1['hi']:.2f}), p {s1['p']:.2g};  "
             f"lowered / 56-64 km/h: {s2['rr']:.2f} ({s2['lo']:.2f} to {s2['hi']:.2f}), p {s2['p']:.2g} (neither passes Holm)",
             color=MUTED, fontsize=8.5)
    h = an["H1_raised_slow_links"]
    fig.text(0.01, 0.95, f"Change only the speed limit: fog on 40 km/h streets raised to 56 km/h gives {h['rr']:.2f}x the crashes "
             f"({h['lo']:.2f} to {h['hi']:.2f})", color=FG, fontsize=12.5, weight="bold")
    fig.text(0.01, 0.9, f"same masks, seed and drivers as 2026-12-11; {d['setup']['copies']} copies per arm, 600 s; "
             "limits set with avlab.linkmask.set_limit in both arms", color=MUTED, fontsize=8.5)
    fig.savefig(out, dpi=110, facecolor=BG)
    print("wrote", out)


def gif(out="docs/img/speedcause.gif", path="results/speedcause/raise.json"):
    """Replay the first bank-arm crash on a raised link (copy and time from the raise run) against the clear arm."""
    from avlab import fogspeed as FS
    from avlab.fogbank_plot import gif as bank_gif
    from xnet import network as NW
    d = json.load(open(path))
    su, ev = d["setup"], d["events"]
    net, _, _ = NW.build("oakland")
    fast, slow = FS.masks(net, su["slow_k"], su["slow_seed"], su["cut_kmh"])
    hits = [(t, c, l) for t, c, l in zip(ev["t"], ev["copy"], ev["link"]) if c >= su["copies"] and slow[l] and t > 25]
    t, copy, link = sorted(hits)[0]
    bank_gif(out=out, sight=su["sight"], seed=su["seed"], copy=copy, t_crash=t, E=2 * su["copies"], mask=fast | slow,
             title="A 40 km/h street raised to 56 km/h, then fogged", fallback_link=link, limits=((slow, su["raise_kmh"]),))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gif", action="store_true")
    a = ap.parse_args()
    figure()
    if a.gif:
        gif()


if __name__ == "__main__":
    main()
