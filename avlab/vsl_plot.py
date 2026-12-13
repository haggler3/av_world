"""Figure and GIF for `avlab.vsl` (a fog-triggered variable speed limit).

    python -m avlab.vsl_plot          # docs/img/vsl.png from results/vsl/vsl.json
    python -m avlab.vsl_plot --gif    # also docs/img/vsl.gif: a fog-bank crash on a fast street, replayed with the limit on
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from avlab.fogbank_plot import BG, FG, GRID, MUTED, _style  # noqa: E402

COL = {"clear": "#56b4e9", "bank": "#e69f00", "vsl": "#009e73"}  # Okabe-Ito
LAB = {"clear": "clear city", "bank": "fog bank, normal limit", "vsl": "fog bank + 40 km/h limit"}
PATH = "results/vsl/vsl.json"
REG = [("fast", "16 fast streets\n(56-64 km/h, VSL here)"), ("slow", "158 fogged streets\nat 40 km/h"), ("rest", "rest of the city\n(clear)")]


def figure(path=PATH, out="docs/img/vsl.png"):
    from examples._common import poisson_ci
    d = json.load(open(path))
    c, an, su = d["region_counts"], d["analysis"], d["setup"]
    fig = plt.figure(figsize=(12, 5.4), facecolor=BG)
    a1 = fig.add_axes([0.06, 0.16, 0.46, 0.6])
    a2 = fig.add_axes([0.70, 0.16, 0.22, 0.6])
    for j, (reg, _) in enumerate(REG):
        for k, arm in enumerate(("clear", "bank", "vsl")):
            kk, t = c[reg][arm]
            r = 1000 * kk / t
            lo, hi = poisson_ci(kk, t / 1000)
            x = j + (k - 1) * 0.26
            a1.errorbar(x, r, yerr=[[r - lo], [hi - r]], color=COL[arm], marker="o", ms=8, lw=2, capsize=4)
            a1.annotate(f"{kk}", (x, hi), textcoords="offset points", xytext=(0, 4), ha="center", color=FG, fontsize=8)
    a1.set_xticks(range(3), [r[1] for r in REG], fontsize=8.5, color=FG)
    a1.set_xlim(-0.6, 2.6)
    _style(a1)
    a1.set_ylim(0, a1.get_ylim()[1] * 1.12)
    a1.set_ylabel("crashes per 1000 vehicle-hours", color=MUTED)
    a1.set_title("crash rate by street group (95 % interval; number = crashes)", color=FG, fontsize=10, loc="left")
    for i, arm in enumerate(("clear", "bank", "vsl")):
        a1.text(0.98, 0.97 - 0.07 * i, LAB[arm], color=COL[arm], transform=a1.transAxes, va="top", ha="right", fontsize=9)
    rows = [("H1: VSL / fog, fast streets", an["H1_vsl_vs_bank_fast"], "vsl"),
            ("S1: VSL / clear, fast streets", an["S1_vsl_vs_clear_fast"], "clear"),
            ("S2: VSL / fog, whole city", an["S2_vsl_vs_bank_city"], "vsl"),
            ("fog / clear, fast streets", an["descriptive"]["fog_fast"], "bank")]
    for i, (lab, h, col) in enumerate(rows):
        lo = max(h["lo"], 1e-3)
        a2.errorbar(h["rr"], i, xerr=[[h["rr"] - lo], [h["hi"] - h["rr"]]], color=COL[col], marker="o", ms=7, lw=2, capsize=4)
        a2.text(h["hi"] * 1.15, i, f"{h['rr']:.2g}", va="center", color=FG, fontsize=8.5)
    a2.axvline(1, color=MUTED, lw=1, ls="--")
    a2.set_xscale("log")
    a2.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=8.5, color=FG)
    a2.set_ylim(len(rows) - 0.5, -0.6)
    xs = [max(r[1]["lo"], 1e-3) for r in rows] + [r[1]["hi"] for r in rows]
    a2.set_xlim(min(xs) * 0.6, max(xs) * 5)
    _style(a2)
    a2.grid(color=GRID, lw=0.6, axis="x")
    a2.set_xlabel("rate ratio (95 % interval)", color=MUTED)
    a2.set_title("rate ratios", color=FG, fontsize=10, loc="left")
    h = an["H1_vsl_vs_bank_fast"]
    sp = d["speed_kmh"]
    fig.text(0.01, 0.95, f"A 40 km/h limit switched on only in fog cuts fog crashes on fast streets to {h['rr']:.3f}x "
             f"({h['lo']:.4f} to {h['hi']:.3f})", color=FG, fontsize=12.5, weight="bold")
    fig.text(0.01, 0.9, f"Oakland, {su['copies']} copies per arm in one program (Behaviour.vsl, J['link_vsl']), seed {su['seed']}, "
             f"600 s; city mean speed {sp['clear']:.2f} / {sp['bank']:.2f} / {sp['vsl']:.2f} km/h (clear / fog / fog + VSL)",
             color=MUTED, fontsize=8.5)
    fig.savefig(out, dpi=110, facecolor=BG)
    print("wrote", out)


def gif(out="docs/img/vsl.gif", path=PATH):
    """Replay the first fog-bank crash on a fast street (copy and time from the run) with the same key in a VSL copy."""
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
    panels = (("vsl", dict(sight=su["sight"], vsl=su["vsl_kmh"] / 3.6), "fog + 40 km/h limit on fast streets", COL["vsl"]),
              ("bank", dict(sight=su["sight"]), f"fog bank ({su['sight']:.0f} m sight), normal limit", COL["bank"]))
    bank_gif(out=out, sight=su["sight"], seed=su["seed"], copy=copy, t_crash=t, E=3 * n, mask=fast | slow,
             title="A speed limit that switches on in fog: same drivers, same random key", fallback_link=link,
             panels=panels, extra={"link_vsl": fast},
             subtitle=f"fog-arm copy {copy} replayed from 20 s before a crash on a fast fogged street; city-wide counters; 4x real time")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gif", action="store_true")
    a = ap.parse_args()
    figure()
    if a.gif:
        gif()


if __name__ == "__main__":
    main()
