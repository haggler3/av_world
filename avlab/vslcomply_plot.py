"""Figure and GIF for `avlab.vslcomply` (partial compliance with a fog-triggered speed limit).

    python -m avlab.vslcomply_plot          # docs/img/vslcomply.png from results/vslcomply/vslcomply.json
    python -m avlab.vslcomply_plot --gif    # also docs/img/vslcomply.gif: a crash at 50 % compliance, replayed at 100 %
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from avlab.fogbank_plot import BG, FG, GRID, MUTED, _style  # noqa: E402

COL = {"bank": "#e69f00", "c100": "#009e73", "c75": "#56b4e9", "c50": "#cc79a7"}  # Okabe-Ito
PATH = "results/vslcomply/vslcomply.json"
C_OF = {"bank": 0.0, "c50": 0.5, "c75": 0.75, "c100": 1.0}


def figure(path=PATH, out="docs/img/vslcomply.png"):
    from examples._common import poisson_ci
    d = json.load(open(path))
    c, an, su = d["region_counts"]["fast"], d["analysis"], d["setup"]
    fig = plt.figure(figsize=(12, 5.4), facecolor=BG)
    a1 = fig.add_axes([0.07, 0.14, 0.46, 0.64])
    a2 = fig.add_axes([0.71, 0.14, 0.24, 0.64])
    rate = {a: 1000 * c[a][0] / c[a][1] for a in C_OF}
    for a, x in C_OF.items():
        k, t = c[a]
        lo, hi = poisson_ci(k, t / 1000)
        a1.errorbar(x, rate[a], yerr=[[rate[a] - lo], [hi - rate[a]]], color=COL[a], marker="o", ms=9, lw=2, capsize=5)
        lab = "no limit (fog bank)" if a == "bank" else f"{int(100 * x)} % obey"
        a1.annotate(f"{lab}\n{k} crashes", (x, hi), textcoords="offset points", xytext=(0, 6), ha="center", color=COL[a],
                    fontsize=8.5)
    a1.plot([0, 1], [rate["bank"], rate["c100"]], color=MUTED, ls="--", lw=1)
    a1.text(0.3, rate["bank"] * 0.62 + rate["c100"] * 0.38, "linear mixing", color=MUTED, fontsize=8.5, rotation=-14)
    a1.set_xlim(-0.15, 1.15)
    a1.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "0.25", "0.5", "0.75", "1"], color=FG)
    _style(a1)
    a1.set_ylim(0, a1.get_ylim()[1] * 1.2)
    a1.set_xlabel("share of human drivers who obey the 40 km/h fog limit, c", color=MUTED)
    a1.set_ylabel("crashes per 1000 vehicle-hours", color=MUTED)
    a1.set_title("crash rate on the 16 fast fogged streets (95 % interval)", color=FG, fontsize=10, loc="left")
    rows = [("H1: c 0.5 / c 1", an["H1_c50_vs_c100_fast"], "c50"),
            ("S1: c 0.75 / c 1", an["S1_c75_vs_c100_fast"], "c75"),
            ("S2: c 0.5 / no limit", an["S2_c50_vs_bank_fast_null_half"], "c50"),
            ("c 1 / no limit", an["descriptive"]["c100_vs_bank_fast"], "c100")]
    finite = [r[1]["hi"] for r in rows if r[1]["hi"] < float("inf")]
    top = max(finite + [r[1]["lo"] * 4 for r in rows])
    for i, (lab, h, col) in enumerate(rows):
        lo = max(h["lo"], 1e-3)
        if h["rr"] == float("inf"):  # no crash in the denominator arm: only a lower bound
            a2.plot([lo, top], [i, i], color=COL[col], lw=2)
            a2.plot(lo, i, marker="|", ms=10, mew=2, color=COL[col])
            a2.plot(top, i, marker=">", ms=7, color=COL[col])
            a2.text(top * 1.3, i, f"> {h['lo']:.1f}", va="center", color=FG, fontsize=8.5)
            continue
        rr = max(h["rr"], 1e-3)
        a2.errorbar(rr, i, xerr=[[rr - lo], [h["hi"] - rr]], color=COL[col], marker="o", ms=7, lw=2, capsize=4)
        a2.text(h["hi"] * 1.3, i, f"{h['rr']:.2g}", va="center", color=FG, fontsize=8.5)
    a2.axvline(1, color=MUTED, lw=1, ls="--")
    a2.axvline(0.5, color=MUTED, lw=0.8, ls=":")
    a2.set_xscale("log")
    a2.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=8.5, color=FG)
    a2.set_ylim(len(rows) - 0.5, -0.6)
    a2.set_xlim(min(max(r[1]["lo"], 1e-3) for r in rows) * 0.6, top * 8)
    _style(a2)
    a2.grid(color=GRID, lw=0.6, axis="x")
    a2.set_xlabel("rate ratio (95 % interval)", color=MUTED)
    a2.set_title("rate ratios", color=FG, fontsize=10, loc="left")
    h = an["H1_c50_vs_c100_fast"]
    s2 = an["S2_c50_vs_bank_fast_null_half"]
    fig.text(0.01, 0.95, f"Fog crashes fall in step with compliance: with half the drivers obeying, {s2['rr']:.2f}x the "
             f"no-limit rate ({s2['lo']:.2f} to {s2['hi']:.2f})", color=FG, fontsize=12.5, weight="bold")
    sp = d["speed_kmh"]
    fig.text(0.01, 0.9, f"Oakland, fog bank at {su['sight']:.0f} m sight, 40 km/h limit on the 16 fast streets, {su['copies']} "
             f"copies per arm (Behaviour.vsl_comply), seed {su['seed']}, 600 s; city km/h "
             + " / ".join(f"{sp[a]:.2f}" for a in C_OF) + " (c = none, 0.5, 0.75, 1)", color=MUTED, fontsize=8.5)
    fig.savefig(out, dpi=110, facecolor=BG)
    print("wrote", out)


def gif(out="docs/img/vslcomply.gif", path=PATH):
    """Replay the first crash on a fast street in the c = 0.5 arm with the same key at c = 1."""
    from avlab import fogspeed as FS
    from avlab.fogbank_plot import gif as bank_gif
    from xnet import network as NW
    d = json.load(open(path))
    su, ev = d["setup"], d["events"]
    net, _, _ = NW.build("oakland")
    fast, slow = FS.masks(net, su["slow_k"], su["slow_seed"], su["cut_kmh"])
    n = su["copies"]
    hits = sorted((t, c, l) for t, c, l in zip(ev["t"], ev["copy"], ev["link"]) if 3 * n <= c < 4 * n and fast[l] and t > 25)
    t, copy, link = hits[0]
    v = su["vsl_kmh"] / 3.6
    panels = (("c100", dict(sight=su["sight"], vsl=v, vsl_comply=1.0), "fog + 40 km/h limit, every driver obeys", COL["c100"]),
              ("c50", dict(sight=su["sight"], vsl=v, vsl_comply=0.5), "fog + 40 km/h limit, half the drivers ignore it",
               COL["c50"]))
    bank_gif(out=out, sight=su["sight"], seed=su["seed"], copy=copy, t_crash=t, E=4 * n, mask=fast | slow,
             title="A fog speed limit that half the drivers ignore: same city, same random key", fallback_link=link,
             panels=panels, extra={"link_vsl": fast},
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
