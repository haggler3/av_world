"""Build every figure page of the paper from result files in this repository.

    python paper/figures/figures.py && python paper/figures/render.py
"""
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
from svgkit import (AQUA, AXIS, BLUE, BLUE_RAMP, COL_W, FS_LABEL, FS_NOTE, FS_TICK, FS_TITLE, FULL_W, GRAY, GRID, INK, INK2,  # noqa: E402
                    INK3, LIGHTGRAY, ORANGE, SURF, Fig, Lin, Log, Panel, fmt)


def R(p):
    return json.load(open(os.path.join(ROOT, p)))


def save(fig, name):
    os.makedirs(f"{HERE}/src", exist_ok=True)
    open(f"{HERE}/src/{name}.html", "w").write(fig.html())
    print("wrote", name)


def key(f, x, y, color, s, dash=None, marker=True, w=14):
    """Legend/direct-label item: a short line in the series colour, the name in ink."""
    f.line(x, y, x + w, y, stroke=color, width=2.0, dash=dash, cap="round")
    if marker:
        f.circle(x + w / 2, y, 2.6, fill=color, stroke=SURF, width=1.0)
    f.text(x + w + 5, y + 3.2, s, size=FS_NOTE, fill=INK, weight=500)


# ---------------------------------------------------------------- constants used in the text, computed once
CRASH_PER_VEH_H = 6.0e-3          # calibrated all-human Oakland, crashes per vehicle-hour (H2: 4.7-7.7; fog clear: ~6)
STEP_S = 0.2
Z = 1.959964 + 0.841621           # two-sided 5 %, 80 % power


def crashes_needed(rr):
    """Crashes in the baseline arm for a Wald test of log RR at 80 % power (equal exposure)."""
    return Z ** 2 * (1 + 1 / rr) / math.log(rr) ** 2


def minutes_to_detect(rr, veh_steps_per_s):
    lam = CRASH_PER_VEH_H * STEP_S / 3600.0       # crashes per vehicle-step
    k0 = crashes_needed(rr)
    total_steps = 2 * k0 / lam                    # two arms, equal exposure
    return total_steps / veh_steps_per_s / 60.0


# ---------------------------------------------------------------- Figure 1: the world and the stack
def fig1():
    m = json.load(open(f"{HERE}/data/map.json"))
    W, H = FULL_W, 250
    f = Fig(W, H)
    # map panel (left)
    x0, y0, mw, mh = 6, 18, 300, 226
    allp = np.concatenate([np.asarray(r["pts"]) for r in m["roads"]])
    (bx0, by0), (bx1, by1) = allp.min(0) - 20, allp.max(0) + 20
    sx = min(mw / (bx1 - bx0), mh / (by1 - by0))
    ox = x0 + (mw - sx * (bx1 - bx0)) / 2
    oy = y0 + (mh - sx * (by1 - by0)) / 2
    P = lambda x, y: (ox + (x - bx0) * sx, oy + (by1 - y) * sx)  # noqa: E731
    f.text(x0, 11, "", size=FS_TITLE)
    f.add(f'<rect x="{x0}" y="{y0}" width="{mw}" height="{mh}" rx="6" fill="#f6f7f9"/>')
    for r in sorted(m["roads"], key=lambda r: r["rank"]):
        pts = [P(x, y) for x, y in r["pts"]]
        wpx = max(1.2, 0.95 * r["lanes"] * 3.4 * sx)
        f.path(pts, stroke="#d5d9df", width=wpx + 1.6, join="round")
    for r in sorted(m["roads"], key=lambda r: r["rank"]):
        pts = [P(x, y) for x, y in r["pts"]]
        wpx = max(1.0, 0.95 * r["lanes"] * 3.4 * sx)
        f.path(pts, stroke="#ffffff", width=wpx, join="round")
    v = m["vehicles"]
    for x, y, av, kind in zip(v["x"], v["y"], v["av"], v["kind"]):
        if av:
            continue
        X, Y = P(x, y)
        f.circle(X, Y, 1.25, fill="#8d96a3", stroke="none", width=0)
    for x, y, av in zip(v["x"], v["y"], v["av"]):
        if av:
            X, Y = P(x, y)
            f.circle(X, Y, 1.7, fill=BLUE, stroke="none", width=0)
    for x, y in zip(m["crashes"]["x"], m["crashes"]["y"]):
        X, Y = P(x, y)
        f.circle(X, Y, 4.2, fill="none", stroke=ORANGE, width=1.6)
    # map legend
    lx, ly = x0 + 10, y0 + mh - 34
    f.add(f'<rect x="{lx - 6}" y="{ly - 10}" width="150" height="38" rx="4" fill="#ffffff" opacity="0.92"/>')
    f.circle(lx, ly, 1.6, fill="#8d96a3", stroke="none", width=0)
    f.text(lx + 7, ly + 3, "human driver", size=FS_NOTE - 0.5, fill=INK)
    f.circle(lx + 78, ly, 1.9, fill=BLUE, stroke="none", width=0)
    f.text(lx + 85, ly + 3, "AV", size=FS_NOTE - 0.5, fill=INK)
    f.circle(lx + 2, ly + 14, 4.0, fill="none", stroke=ORANGE, width=1.5)
    f.text(lx + 10, ly + 17, f"crash site ({len(m['crashes']['x'])} in {m['veh_hours']:,.0f} vehicle-h)", size=FS_NOTE - 0.5, fill=INK)
    # scale bar 250 m
    sb = 250 * sx
    f.line(x0 + mw - 12 - sb, y0 + mh - 12, x0 + mw - 12, y0 + mh - 12, stroke=INK2, width=1.5)
    f.text(x0 + mw - 12 - sb / 2, y0 + mh - 16, "250 m", size=FS_NOTE - 0.5, anchor="middle")
    f.text(x0 - 2, 11, "", size=FS_TITLE)
    f.text(x0, 11, "", size=FS_TITLE)
    f.text(x0 + 0, 12, "", size=FS_TITLE)
    f.text(x0, 12, "a", size=FS_TITLE, fill=INK, weight=700)
    f.text(x0 + 12, 12, "A calibrated city, simulated whole", size=FS_TITLE, fill=INK, weight=500)

    # stack diagram (right)
    sx0 = 326
    f.text(sx0, 12, "b", size=FS_TITLE, fill=INK, weight=700)
    f.text(sx0 + 12, 12, "One pure step function, from a laptop CPU to GPUs", size=FS_TITLE, fill=INK, weight=500)

    def box(x, y, w, h, title, sub, fill="#f3f7fd", stroke="#cfe0f6", tcol=INK):
        f.add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="6" fill="{fill}" stroke="{stroke}" stroke-width="1"/>')
        f.text(x + 9, y + 15, title, size=FS_NOTE + 0.5, fill=tcol, weight=650)
        for i, s in enumerate(sub):
            f.text(x + 9, y + 28 + 11.5 * i, s, size=FS_NOTE - 0.5, fill=INK2)

    def arrow(x1, y1, x2, y2):
        f.line(x1, y1, x2, y2, stroke=GRAY, width=1.3)
        ang = math.atan2(y2 - y1, x2 - x1)
        a1 = (x2 - 6 * math.cos(ang - 0.45), y2 - 6 * math.sin(ang - 0.45))
        a2 = (x2 - 6 * math.cos(ang + 0.45), y2 - 6 * math.sin(ang + 0.45))
        f.path([a1, (x2, y2), a2], stroke=GRAY, width=1.3)

    bw = 316
    box(sx0, 24, bw, 54, "World: open map data + calibrated humans",
        ["signals, conflict-point right of way, merges, pedestrians, cyclists, buses",
         "mistake rates (red running, not looking, distraction) fitted to crash mix by type"],
        fill="#f6f7f9", stroke="#e1e4e8")
    arrow(sx0 + bw / 2, 79, sx0 + bw / 2, 89)
    box(sx0, 90, bw, 42, "step(state, net, behaviour) → state, transitions",
        ["pure JAX, fixed shapes (1024 vehicle slots); 7 crash types; barrier filter optional"],
        fill="#eaf2fc", stroke="#bcd5f3")
    # vmap / shard
    arrow(sx0 + bw / 2, 133, sx0 + bw / 2, 143)
    box(sx0, 144, 152, 40, "vmap × E copies", ["lax.scan over time", "identity-keyed random numbers"], fill="#eaf2fc", stroke="#bcd5f3")
    box(sx0 + 164, 144, 152, 40, "shard_map × D devices", ["CPU cores or GPUs,", "the same line of code"], fill="#eaf2fc",
        stroke="#bcd5f3")
    arrow(sx0 + 153, 164, sx0 + 163, 164)
    arrow(sx0 + bw / 2, 185, sx0 + bw / 2, 195)
    # uses
    uses = [("PPO", "multi-agent, barrier teacher"), ("Forks", "exact interventions"), ("Falsify", "rare-failure search"),
            ("AVBench", "18 scenarios × 8 checks")]
    uw = (bw - 3 * 6) / 4
    for i, (t, s) in enumerate(uses):
        x = sx0 + i * (uw + 6)
        f.add(f'<rect x="{x:.1f}" y="196" width="{uw:.1f}" height="46" rx="6" fill="#ffffff" stroke="#bcd5f3" stroke-width="1"/>')
        f.text(x + uw / 2, 213, t, size=FS_NOTE + 0.5, fill=INK, weight=650, anchor="middle")
        words = s.split(" ")
        half = (len(words) + 1) // 2
        f.text(x + uw / 2, 226, " ".join(words[:half]), size=FS_NOTE - 1, fill=INK2, anchor="middle")
        f.text(x + uw / 2, 236, " ".join(words[half:]), size=FS_NOTE - 1, fill=INK2, anchor="middle")
    save(f, "fig1_world")


# ---------------------------------------------------------------- Figure 2: throughput and what it buys
def fig2():
    one = R("results/scaling/cpu_1dev_rule.json")["rows"]
    shd = R("results/scaling/cpu_4dev_shard_rule.json")["rows"]
    ppo = R("results/scaling/cpu_1dev_ppo.json")["rows"]
    W, H = FULL_W, 206
    f = Fig(W, H)
    # (a) throughput vs copies
    pa = Panel(f, 52, 28, 248, 140, Log(1, 128, 0, 1, base=2), Log(1e5, 2e7, 0, 1))
    yt = [1e5, 3e5, 1e6, 3e6, 1e7]
    pa.grid(yticks=yt)
    # projected A100 band (roofline 15-30 % of HBM bandwidth), drawn as a light hatched region with its own label
    f.add('<defs><pattern id="hatch" width="5" height="5" patternTransform="rotate(45)" patternUnits="userSpaceOnUse">'
          f'<line x1="0" y1="0" x2="0" y2="5" stroke="{BLUE}" stroke-width="1" opacity="0.35"/></pattern></defs>')
    lo, hi = 17e3 * 445, 34e3 * 445
    f.rect(pa.X(32), pa.Y(hi), pa.X(128) - pa.X(32), pa.Y(lo) - pa.Y(hi), fill="url(#hatch)")
    f.text(pa.X(32) - 5, pa.Y(hi) + 8, "one A100: roofline", size=FS_NOTE - 0.5, fill=INK2, anchor="end")
    f.text(pa.X(32) - 5, pa.Y(hi) + 19, "projection, not measured", size=FS_NOTE - 0.5, fill=INK2, anchor="end")
    pa.axes(xticks=[1, 2, 4, 8, 16, 32, 64, 128], yticks=yt, xfmt=lambda v: f"{int(v)}", ylab="vehicle-steps per second",
            xlab="area copies simulated in parallel", ylab_dx=40)
    s1 = pa.series([r["copies"] for r in shd], [r["vehicle_steps_per_s"] for r in shd], color=BLUE)
    s2 = pa.series([r["copies"] for r in one], [r["vehicle_steps_per_s"] for r in one], color=AQUA)
    s3 = pa.series([r["copies"] for r in ppo], [r["vehicle_steps_per_s"] for r in ppo], color=ORANGE)
    f.text(s1[0][0] + 2, s1[0][1] - 9, "4 CPU devices (shard_map)", size=FS_NOTE, fill=INK, weight=600)
    f.text(s2[1][0] - 2, s2[1][1] - 9, "1 CPU device", size=FS_NOTE, fill=INK, weight=600)
    f.text(s3[-1][0] + 2, s3[-1][1] + 18, "1 device, learned (PPO) AVs", size=FS_NOTE, fill=INK, weight=600, anchor="end")
    best = max(r["vehicle_steps_per_s"] for r in shd)
    pa.title("a", "Measured throughput on a 4-core CPU")
    # (b) minutes to detect a crash-rate ratio
    pb = Panel(f, 384, 28, 250, 140, Log(1.1, 3.0, 0, 1), Log(0.1, 1000, 0, 1))
    yt = [0.1, 1, 10, 100, 1000]
    pb.grid(yticks=yt)
    rr = np.exp(np.linspace(math.log(1.1), math.log(3.0), 60))
    hw = [("4-core CPU, sharded (measured)", best, BLUE, None), ("4-core CPU, 1 device (measured)", max(r["vehicle_steps_per_s"] for r in one), AQUA, None),
          ("one A100 (projected)", 17e3 * 445, BLUE, "4 3")]
    pb.axes(xticks=[1.1, 1.25, 1.5, 2, 3], yticks=yt, xfmt=lambda v: f"{v:g}×", yfmt=lambda v: f"{v:g}",
            ylab="wall-clock minutes", xlab="crash-rate ratio to detect (80 % power, α = 0.05)", ylab_dx=30)
    ends = []
    for name, thr, col, dash in hw:
        ys = [minutes_to_detect(r, thr) for r in rr]
        pts = pb.series(rr, ys, color=col, markers=False, dash=dash, width=2.0)
        ends.append((name, pts, col))
    # mark 1.5x on the sharded CPU line
    t15 = minutes_to_detect(1.5, best)
    f.circle(pb.X(1.5), pb.Y(t15), 3.4, fill=BLUE)
    lx_, ly_ = pb.X(1.95), pb.Y(28)
    f.line(pb.X(1.5) + 3, pb.Y(t15) - 3, lx_ - 3, ly_ + 2, stroke=INK3, width=0.8)
    f.text(lx_, ly_ + 3, f"1.5\u00d7 change in {t15:.0f} min", size=FS_NOTE, fill=INK, weight=650)
    lx = 600
    f.text(lx - 2, 34, "", size=FS_NOTE)
    for i, (name, pts, col) in enumerate(ends):
        y = pts[0][1]
        f.text(pts[0][0] + 4, y - 5 - (0 if i != 1 else -14), "", size=FS_NOTE)
    kx = pb.X(1.85)
    key(f, kx, 40, AQUA, "4-core CPU, 1 device", marker=False)
    key(f, kx, 54, BLUE, "4-core CPU, sharded", marker=False)
    key(f, kx, 68, BLUE, "one A100 (projected)", dash="4 3", marker=False)
    pb.title("b", "What throughput buys: time to resolve an effect")
    save(f, "fig2_scaling")



# ---------------------------------------------------------------- Figure 3: calibration and realism
def fig3():
    cal = R("results/calibration.json")["fit"]
    sb = R("results/realism/scoreboard.json")["decomposition"]
    fog = R("results/fog/fog.json")["tests"]
    W, H = FULL_W, 196
    f = Fig(W, H)
    # (a) crash mix: published share vs simulated share
    types = ["rear-end", "left-turn", "angle", "sideswipe"]
    pa = Panel(f, 64, 30, 130, 120, Lin(0, 0.4, 0, 1), Lin(0, 1, 0, 1))
    xt = [0, 0.1, 0.2, 0.3, 0.4]
    pa.grid(xticks=xt, ygrid=False, xgrid=True)
    rowh = 120 / len(types)
    for i, t in enumerate(types):
        y = 30 + rowh * (i + 0.5)
        a, b = cal["target"][t], cal["predicted"][t]
        f.line(pa.X(a), y, pa.X(b), y, stroke=LIGHTGRAY, width=3, cap="round")
        f.circle(pa.X(a), y, 4.0, fill=SURF, stroke=INK3, width=1.6)
        f.circle(pa.X(b), y, 4.0, fill=BLUE, stroke=SURF, width=1.2)
        f.text(pa.x - 8, y + 3.2, t, anchor="end", size=FS_TICK, fill=INK)
    pa.axes(xticks=xt, yticks=[], xfmt=lambda v: f"{100 * v:.0f} %", xlab="share of junction crashes")
    f.circle(70, 186, 3.6, fill=SURF, stroke=INK3, width=1.5)
    f.text(77, 189, "published", size=FS_NOTE, fill=INK)
    f.circle(130, 186, 3.6, fill=BLUE, stroke=SURF, width=1.0)
    f.text(137, 189, "simulated", size=FS_NOTE, fill=INK)
    pa.title("a", "Crash mix by type", dy=-12)
    # (b) sim-to-real gap, step by step
    steps = ["as logged", "via real tracker", "both cleaned", "+ scene mix", "+ density", "+ driver patch"]
    vals = [r["gap"] for r in sb]
    pb = Panel(f, 262, 30, 150, 120, Lin(0, len(steps), 0, 1), Lin(0, 2.6, 0, 1))
    yt = [0, 0.5, 1, 1.5, 2, 2.5]
    pb.grid(yticks=yt)
    bw = 150 / len(steps) - 6
    for i, (nm, v) in enumerate(zip(steps, vals)):
        x = pb.X(i) + 3
        col = BLUE if i == len(steps) - 1 else LIGHTGRAY
        f.bar(x, pb.Y(0), bw, pb.Y(v), fill=col)
        f.text(x + bw / 2, pb.Y(v) - 4, f"{v:.2f}", anchor="middle", size=FS_NOTE - 0.5, fill=INK if i == len(steps) - 1 else INK2,
               weight=650 if i == len(steps) - 1 else 400)
        f.text(x + bw / 2 + 2, pb.Y(0) + 8, nm, anchor="end", size=FS_NOTE - 1, fill=INK2, rotate=-38)
    pb.axes(xticks=[], yticks=yt, yfmt=lambda v: f"{v:g}", ylab="distribution gap to real (AV2)", ylab_dx=26)
    pb.title("b", "Sim-to-real gap, decomposed", dy=-12)
    # (c) fog: dose-response of human crashes on sight distance
    sights = [120, 80, 60, 40, 30, 25, 20]
    pc = Panel(f, 482, 30, 150, 120, Lin(15, 125, 0, 1), Log(0.25, 300, 0, 1))
    yt = [0.3, 1, 3, 10, 30, 100, 300]
    pc.grid(yticks=yt)
    f.line(pc.x, pc.Y(1), pc.x + pc.w, pc.Y(1), stroke=INK3, width=1.0)
    f.text(pc.x + pc.w - 2, pc.Y(1) - 4, "clear weather", anchor="end", size=FS_NOTE - 0.5, fill=INK2)
    for sgt in sights:
        t = fog[f"{float(sgt)}"]
        pc.errbar(sgt, t["lo"], t["hi"], color=GRAY, width=1.1, cap=2.5)
    pc.series(sights, [fog[f"{float(x)}"]["RR"] for x in sights], color=BLUE, width=1.8, r=3.0)
    t40 = fog["40.0"]
    f.text(pc.X(40) + 6, pc.Y(t40["RR"]) + 3, f"{t40['RR']:.1f}× at 40 m", size=FS_NOTE, fill=INK, weight=600)
    pc.axes(xticks=[20, 40, 60, 80, 100, 120], yticks=yt, xfmt=lambda v: f"{v:g}", yfmt=lambda v: f"{v:g}×",
            xlab="human drivers' sight distance (m)", ylab="crash-rate ratio", ylab_dx=28)
    pc.title("c", "Fog: a pre-registered dose\u2013response", dy=-12)
    save(f, "fig3_calibration")


# ---------------------------------------------------------------- Figure 4: evaluation is fragile
def fig4():
    lb = R("results/bench/leaderboard.json")
    full = [p for p in lb["scores"] if len(lb["scores"][p]) == 18]
    scen = lb["scenarios"] + lb["tail_scenarios"]
    pairs = [(p, p[:-1] + ", GPU retrain)") for p in full if p.endswith(")") and "GPU" not in p and p[:-1] + ", GPU retrain)" in full]
    W, H = FULL_W, 196
    f = Fig(W, H)
    # (a) per-scenario score change between two trainings of the same recipe
    pa = Panel(f, 64, 30, 238, 118, Lin(-100, 100, 0, 1), Lin(0, len(pairs), 0, 1))
    xt = [-100, -50, 0, 50, 100]
    f.rect(pa.X(-5), pa.y, pa.X(5) - pa.X(-5), pa.h, fill="#eaf2fc")
    pa.grid(xticks=xt, xgrid=True, ygrid=False)
    names = ["phase 1", "phase 2", "phase 3"]
    allds = []
    rng = np.random.default_rng(0)
    for i, (a, b) in enumerate(pairs):
        y = pa.y + pa.h * (i + 0.5) / len(pairs)
        ds = [lb["scores"][b][n]["av_score"] - lb["scores"][a][n]["av_score"] for n in scen]
        allds += ds
        for d in ds:
            jit = rng.uniform(-9, 9)
            col = BLUE if abs(d) <= 5 else ORANGE
            f.circle(pa.X(d), y + jit, 2.6, fill=col, stroke=SURF, width=0.8, opacity=0.95)
        f.text(pa.x - 8, y + 3.2, names[i], anchor="end", size=FS_TICK, fill=INK)
    sd = float(np.std(allds, ddof=1))
    within = float(np.mean(np.abs(np.array(allds)) <= 5))
    f.text(pa.X(0), pa.y - 2, "±5 points", anchor="middle", size=FS_NOTE - 0.5, fill=INK2)
    pa.axes(xticks=xt, yticks=[], xfmt=lambda v: f"{v:+g}" if v else "0", xlab="score change on retraining the same recipe (points)")
    f.text(pa.x + pa.w, pa.y + pa.h + 40, f"SD {sd:.0f} points; {100 * within:.0f} % within ±5", anchor="end", size=FS_NOTE, fill=INK,
           weight=600)
    pa.title("a", "One training run is not a result", dy=-14)
    # (b) filter share vs unaided crash rate
    fs, cr = [], []
    for p in full:
        for n in lb["scenarios"]:
            mm = lb["scores"][p][n]["metrics"]
            fs.append(mm["filter_share"]); cr.append(mm["crash_per_h_unaided"])
    fs, cr = np.array(fs), np.array(cr)
    floor = 0.003
    pb = Panel(f, 404, 30, 228, 118, Log(1e-4, 0.3, 0, 1), Log(floor, 3, 0, 1))
    xt = [1e-4, 1e-3, 1e-2, 1e-1]
    yt = [0.01, 0.1, 1]
    pb.grid(xticks=xt, yticks=yt, xgrid=True)
    for x, y in zip(fs, cr):
        if x <= 0:
            continue
        f.circle(pb.X(max(x, 1.01e-4)), pb.Y(max(y, floor * 1.05)), 2.6, fill=BLUE, stroke=SURF, width=0.8, opacity=0.85)
    pb.axes(xticks=xt, yticks=yt, xfmt=lambda v: f"{100 * v:g} %", yfmt=lambda v: f"{v:g}",
            xlab="share of AV time the safety filter overrides the policy", ylab="crashes / AV-h, filter off", ylab_dx=30)
    from scipy import stats
    rho = stats.spearmanr(fs, cr).statistic
    f.text(pb.x + 6, pb.y + 10, f"Spearman \u03c1 = {rho:.2f} [0.81, 0.90]", size=FS_NOTE, fill=INK, weight=600)
    f.text(pb.x + 6, pb.y + 22, f"n = {len(fs)} driver \u00d7 scenario pairs", size=FS_NOTE - 0.5, fill=INK2)
    f.text(pb.x + 6, pb.y + 33, "bottom row: no unaided crash", size=FS_NOTE - 0.5, fill=INK2)
    pb.title("b", "How often the filter steps in predicts hidden risk", dy=-14)
    save(f, "fig4_evaluation")


# ---------------------------------------------------------------- Figure 5: interventional vs observational critic
def fig5():
    cf = R("results/nets/counterfactual.json")["budget"]
    W, H = COL_W, 200
    f = Fig(W, H)
    p = Panel(f, 56, 22, 178, 136, Log(0.001, 1.0, 0, 1), Log(0.01, 3, 0, 1))
    xt = [0.001, 0.01, 0.1, 1]
    yt = [0.01, 0.03, 0.1, 0.3, 1, 3]
    p.grid(yticks=yt)
    b = cf["budgets"]
    pct = lambda v: [100 * x for x in v]  # noqa: E731
    f.line(p.x, p.Y(100 * cf["as_is"]), p.x + p.w, p.Y(100 * cf["as_is"]), stroke=INK3, width=1.0)
    f.text(p.x + 3, p.Y(100 * cf["as_is"]) - 4, "policy as is", size=FS_NOTE - 0.5, fill=INK2)
    so = p.series(b, pct(cf["observational"]), color=ORANGE, r=2.8)
    si = p.series(b, pct(cf["interventional"]), color=BLUE, r=2.8)
    sr = p.series(b, pct(cf["oracle"]), color=GRAY, r=2.4, width=1.5, dash="3 3")
    f.text(so[-1][0] + 5, so[-1][1] + 3, "trained on the log", size=FS_NOTE, fill=INK, weight=600)
    f.text(si[-1][0] + 5, si[-1][1] + 3, "trained on forks", size=FS_NOTE, fill=INK, weight=600)
    f.text(sr[-1][0] + 5, sr[-1][1] + 3, "oracle", size=FS_NOTE, fill=INK2)
    i10 = b.index(0.1)
    f.text(p.X(0.1) - 2, p.Y(100 * cf["interventional"][i10]) + 14, "−71 % at 10 %", size=FS_NOTE, fill=INK, weight=650, anchor="middle")
    p.axes(xticks=xt, yticks=yt, xfmt=lambda v: f"{100 * v:g} %", yfmt=lambda v: f"{v:g} %", xlab="share of moments the critic may override",
           ylab="bad outcomes in the next 4 s", ylab_dx=42)
    save(f, "fig5_critic")


# ---------------------------------------------------------------- Figure 6: falsification
def fig6():
    lbud = R("results/latbudget/latbudget.json")
    sh = R("results/shieldstack/shieldstack.json")
    W, H = FULL_W, 190
    f = Fig(W, H)
    floor = 3e-6
    pa = Panel(f, 62, 28, 230, 120, Lin(0.45, 2.05, 0, 1), Log(floor, 0.3, 0, 1))
    yt = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1]
    pa.grid(yticks=yt)
    cols = [ORANGE, AQUA, BLUE]
    labs = ["no reflex sensor", "5 m reflex", "10 m reflex"]
    for r, col, lab in zip(range(3), cols, labs):
        pts = pa.series(lbud["delays"], [max(v, floor) for v in lbud["rate"][r]], color=col, r=2.6)
        f.text(pts[-1][0] + 5, pts[-1][1] + 3, lab, size=FS_NOTE, fill=INK, weight=600)
    on = lbud["onset"]["0.0"]
    f.line(pa.X(0.75), pa.y, pa.X(0.75), pa.y + pa.h, stroke=INK3, width=1.0)
    f.text(pa.X(0.75) + 4, pa.y + 9, "reference driver reacts in 0.75 s", size=FS_NOTE - 0.5, fill=INK2)
    pa.axes(xticks=[0.5, 0.75, 1, 1.25, 1.5, 1.75, 2], yticks=yt, xfmt=lambda v: f"{v:g}", yfmt=lambda v: f"{100 * v:g} %",
            xlab="perception delay (s; the simulator rounds to 0.2 s steps)", ylab="avoidable-failure rate", ylab_dx=46)
    pa.title("a", f"Latency budget: failures start at {on['point']:.2f} s", dy=-12)
    # (b) shield on/off, counts of 131,072 scenarios
    pb = Panel(f, 400, 28, 160, 120, Lin(0, 6, 0, 1), Log(0.5, 1e5, 0, 1))
    yt = [1, 10, 100, 1e3, 1e4, 1e5]
    pb.grid(yticks=yt)
    cells = [("d1.0_r0.0", "1 s"), ("d2.0_r0.0", "2 s"), ("d3.0_r0.0", "3 s"), ("d1.0_r10.0", "1 s"), ("d2.0_r10.0", "2 s"), ("d3.0_r10.0", "3 s")]
    for i, (k, lab) in enumerate(cells):
        c = sh["cells"][k]
        x = pb.X(i + 0.5)
        a, bb = c["fail_off"], c["fail_on"]
        f.line(x, pb.Y(a), x, pb.Y(max(bb, 0.6)), stroke=LIGHTGRAY, width=2.5, cap="round")
        f.circle(x, pb.Y(a), 3.6, fill=ORANGE, stroke=SURF, width=1.0)
        f.circle(x, pb.Y(max(bb, 0.6)), 3.6, fill=BLUE, stroke=SURF, width=1.0)
        f.text(x, pb.Y(a) - 7, f"{a:,}", size=FS_NOTE - 1.5, fill=INK2, anchor="middle")
        f.text(x + 6, pb.Y(max(bb, 0.6)) + 3, f"{bb}", size=FS_NOTE - 1, fill=INK, anchor="start", weight=600)
        f.text(x, pb.y + pb.h + 13, lab, size=FS_TICK, anchor="middle")
    f.text(pb.X(1.5), pb.y + pb.h + 26, "no reflex", size=FS_NOTE, anchor="middle", fill=INK2)
    f.text(pb.X(4.5), pb.y + pb.h + 26, "10 m reflex", size=FS_NOTE, anchor="middle", fill=INK2)
    f.line(pb.X(3), pb.y + pb.h + 4, pb.X(3), pb.y + pb.h + 28, stroke=GRID, width=1)
    pb.axes(xticks=[], yticks=yt, yfmt=lambda v: fmt(v), ylab="failures of 131,072 scenarios", ylab_dx=34)
    f.circle(pb.x + pb.w + 14, 70, 3.4, fill=ORANGE, stroke=SURF, width=1)
    f.text(pb.x + pb.w + 21, 73, "shield off", size=FS_NOTE, fill=INK)
    f.circle(pb.x + pb.w + 14, 86, 3.4, fill=BLUE, stroke=SURF, width=1)
    f.text(pb.x + pb.w + 21, 89, "barrier shield on", size=FS_NOTE, fill=INK)
    pb.title("b", "A barrier shield that reads the truth", dy=-12)
    save(f, "fig6_falsify")


# ---------------------------------------------------------------- Figure 7: the cross-city failure database
SHORT = {"austin": "Austin", "boston": "Boston", "chicago": "Chicago Loop", "downtown": "Pittsburgh Downtown", "los_angeles": "Los Angeles",
         "new_york": "Midtown Manhattan", "oakland": "Pittsburgh Oakland", "paris": "Paris Op\u00e9ra", "phoenix": "Phoenix",
         "san_francisco": "San Francisco SoMa", "squirrel_hill": "Pittsburgh Sq. Hill"}


def fig7():
    d = R("results/failures/rates.json")
    rows = {(r["city"], r["condition"]): r for r in d["rates"]}
    cities = sorted({c for c, _ in rows}, key=lambda c: rows[(c, "dry")]["per_1000_veh_h"])
    W, H = FULL_W, 236
    f = Fig(W, H)
    # (a) rate per city, dry vs wet, exact 95 % intervals
    pa = Panel(f, 112, 30, 250, 170, Log(2, 200, 0, 1), Lin(0, len(cities), 0, 1))
    xt = [3, 10, 30, 100]
    pa.grid(xticks=xt, xgrid=True, ygrid=False)
    for i, c in enumerate(cities):
        y = pa.y + pa.h * (len(cities) - i - 0.5) / len(cities)
        for cond, col, dy in (("dry", BLUE, -2.6), ("wet", ORANGE, 2.6)):
            r = rows[(c, cond)]
            lo, hi = max(r["ci"][0], 2.05), min(r["ci"][1], 199)
            f.line(pa.X(lo), y + dy, pa.X(hi), y + dy, stroke=col, width=1.3, opacity=0.55)
            f.circle(pa.X(r["per_1000_veh_h"]), y + dy, 3.0, fill=col, stroke=SURF, width=1.0)
        f.text(pa.x - 6, y + 3.2, SHORT.get(c, c), anchor="end", size=FS_TICK, fill=INK)
    pa.axes(xticks=xt, yticks=[], xlab="crashes per 1,000 vehicle-hours (95 % exact interval)")
    key(f, pa.x + 8, pa.y + 8, BLUE, "dry")
    key(f, pa.x + 8, pa.y + 20, ORANGE, "wet (friction 0.5)")
    pa.title("a", "Seven-fold spread across cities, and wet roads raise every one", dy=-14)
    # (b) what kind of crash: pooled shares, dry vs wet
    types = ["pedestrian", "rear-end", "merge", "left-turn", "angle", "bicycle"]
    tot = {cond: {t: sum(rows[(c, cond)]["types"][t] for c in cities) for t in types} for cond in ("dry", "wet")}
    n = {cond: sum(sum(rows[(c, cond)]["types"].values()) for c in cities) for cond in ("dry", "wet")}
    pb = Panel(f, 478, 30, 150, 170, Lin(0, 0.6, 0, 1), Lin(0, len(types), 0, 1))
    xt = [0, 0.2, 0.4, 0.6]
    pb.grid(xticks=xt, xgrid=True, ygrid=False)
    bh = 7.5
    for i, t in enumerate(types):
        y = pb.y + pb.h * (i + 0.5) / len(types)
        for cond, col, dy in (("dry", BLUE, -bh - 1), ("wet", ORANGE, 1)):
            v = tot[cond][t] / n[cond]
            f.hbar(pb.X(0), y + dy, pb.X(v), bh, fill=col, r=2)
            f.text(pb.X(v) + 3, y + dy + bh - 1, f"{100 * v:.0f}", size=FS_NOTE - 1, fill=INK2)
        f.text(pb.x - 6, y + 3.2, t, anchor="end", size=FS_TICK, fill=INK)
    pb.axes(xticks=xt, yticks=[], xfmt=lambda v: f"{100 * v:g} %", xlab=f"share (dry n = {n['dry']}, wet n = {n['wet']})")
    pb.title("b", "What kind of crash", dy=-14)
    save(f, "fig7_failures")

# ---------------------------------------------------------------- Figure 8: does an amplified world give the same answer?
def fig8():
    d = R("results/transport/transport.json")
    fr = sorted({float(k.split("/")[0]) for k in d["effects"]})
    base = [d["base_rate_per_1000_vh"][str(f)] for f in fr]
    W, H = FULL_W, 210
    f = Fig(W, H)
    lo_b, hi_b = min(base) / 1.6, max(base) * 1.6
    rr_all = [v[k] for v in d["effects"].values() for k in ("lo", "hi") if 0 < v[k] < 1e3]
    pa = Panel(f, 60, 34, 240, 130, Log(lo_b, hi_b, 0, 1), Log(max(min(rr_all) / 1.2, 0.3), max(rr_all) * 1.2, 0, 1))
    yt = [t for t in (0.5, 1, 1.5, 2, 3, 5, 10, 20) if pa.ys.d0 <= t <= pa.ys.d1]
    xt = [t for t in (1, 3, 10, 30, 100, 300, 1000, 3000) if lo_b <= t <= hi_b]
    pa.grid(yticks=yt)
    f.line(pa.x, pa.Y(1), pa.x + pa.w, pa.Y(1), stroke=INK3, width=1.0, dash="3 3")
    for arm, col, dx in (("fog", BLUE, -0.03), ("speed", ORANGE, 0.03)):
        xs, ys = [], []
        for f_, b in zip(fr, base):
            e = d["effects"][f"{f_}/{arm}"]
            x = b * 10 ** dx
            lo, hi = max(e["lo"], pa.ys.d0), min(e["hi"], pa.ys.d1)
            f.line(pa.X(x), pa.Y(lo), pa.X(x), pa.Y(hi), stroke=col, width=1.3, opacity=0.55)
            xs.append(x); ys.append(e["RR"])
        pts = pa.series(xs, ys, color=col, r=3.0, width=1.6)
        lx, ly = (pts[0][0] + 8, pts[0][1] - 6) if arm == "fog" else (pts[0][0] + 8, pts[0][1] + 14)
        f.text(lx, ly, "fog, 40 m sight" if arm == "fog" else "desired speed \u00d71.25", size=FS_NOTE, fill=INK, weight=600)
    pa.axes(xticks=xt, yticks=yt, yfmt=lambda v: f"{v:g}\u00d7", xlab="base crash rate of the world (per 1,000 vehicle-hours)",
            ylab="rate ratio (95 % exact)", ylab_dx=36)
    for f_, b in zip(fr, base):
        f.text(pa.X(b), pa.y + pa.h + 38, f"f = {f_:g}", size=FS_NOTE - 1, fill=INK3, anchor="middle")
    pa.title("a", "The same intervention, measured in riskier worlds", dy=-16)
    # (b) excess crashes per 1,000 vehicle-hours
    ex = [d["effects"][f"{f_}/{a}"]["excess_per_1000_vh"] for f_ in fr for a in ("fog", "speed")]
    pb = Panel(f, 420, 34, 210, 130, Log(lo_b, hi_b, 0, 1), Log(max(min(e for e in ex if e > 0) / 2, 0.3), max(ex) * 2, 0, 1))
    yt2 = [t for t in (1, 3, 10, 30, 100, 300, 1000) if pb.ys.d0 <= t <= pb.ys.d1]
    pb.grid(yticks=yt2)
    for arm, col in (("fog", BLUE), ("speed", ORANGE)):
        xs, ys = [], []
        for f_, b in zip(fr, base):
            v = d["effects"][f"{f_}/{arm}"]["excess_per_1000_vh"]
            if v > 0:
                xs.append(b); ys.append(v)
        pb.series(xs, ys, color=col, r=3.0, width=1.6)
    key(f, pb.x + 8, pb.y + 8, BLUE, "fog, 40 m sight")
    key(f, pb.x + 8, pb.y + 20, ORANGE, "desired speed \u00d71.25")
    pb.axes(xticks=xt, yticks=yt2, xlab="base crash rate (per 1,000 vehicle-hours)", ylab="extra crashes / 1,000 veh-h", ylab_dx=34)
    pb.title("b", "Extra crashes the intervention adds", dy=-16)
    save(f, "fig8_transport")


if __name__ == "__main__":
    for fn in sys.argv[1:] or ["fig1", "fig2", "fig3", "fig4", "fig5", "fig6"]:
        globals()[fn]()
