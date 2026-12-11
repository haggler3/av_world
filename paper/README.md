# Paper: Counting Crashes

Two versions of the same paper:

* **`tmlr/main.pdf`: the journal version** (TMLR style, single column, no page limit). This is the one to submit. It adds a section on
  the rare-failure factory and interoperability (Figure 7, Table 2), a pre-registered test of whether effects measured in riskier worlds
  transport back (Section 7, Figure 8, `avlab/transport.py`), and states the absolute-rate gap to real roads. Build:
  `cd paper/tmlr && latexmk -pdf main.tex`.
* **`main.pdf`: the conference version** (ICML 2026 style, 8 pages).

Which other papers the repository supports, and what each still needs: [`PORTFOLIO.md`](PORTFOLIO.md).

The conference version is an ICML-style paper (official `icml2026.sty`) that pulls the pieces of av_world into one argument: safety evaluation is
counting, and the time to resolve an effect falls with crash rate x throughput x pairing. The PDF is `main.pdf`.

## Rebuild

```bash
python scripts/scaling_bench.py --copies 1,2,4,8,16,32,64,128 --out results/scaling/cpu_1dev_rule.json     # Figure 2 (~25 min)
python scripts/scaling_bench.py --cpu-devices 4 --shard --copies 4,8,16,32,64 --out results/scaling/cpu_4dev_shard_rule.json
python scripts/scaling_bench.py --policy --copies 1,8,32 --out results/scaling/cpu_1dev_ppo.json
python paper/figures/map_data.py                 # Figure 1 map data (~10 min)
python paper/figures/figures.py                  # every figure page from results/ -> paper/figures/src/*.html
NODE_PATH=$(npm root -g) node paper/figures/render.js    # vector PDFs + PNG previews (Playwright + Chromium)
cd paper && latexmk -pdf main.tex
```

On a GPU host, the same benchmark measures raw simulator throughput (the paper reports GPU simulation throughput only as a
projection): `python scripts/scaling_bench.py --copies 8,64,256,1024 --out results/scaling/gpu.json`.

## Figures

Each figure is an HTML page with inline SVG built from result files (`figures/svgkit.py`, `figures/figures.py`): Inter type,
a colour-blind-validated palette (blue / orange / aqua, checked with the dataviz validator), direct labels, recessive grids.

| figure | data |
|---|---|
| 1 world + stack | `figures/data/map.json` (from `map_data.py`) |
| 2 scaling | `results/scaling/*.json` |
| 7 failure database | `results/failures/rates.json` |
| 8 transport | `results/transport/transport.json` |
| 3 calibration, sim-to-real, fog | `results/calibration.json`, `results/realism/scoreboard.json`, `results/fog/fog.json` |
| 4 evaluation | `results/bench/leaderboard.json` |
| 5 critic | `results/nets/counterfactual.json` |
| 6 falsification | `results/latbudget/latbudget.json`, `results/shieldstack/shieldstack.json` |

## Writing guidelines followed

Simon Peyton Jones's *How to write a great research paper* (Microsoft Research): one key idea stated early (Equation 1),
an example before the generality (the one-line planner change), refutable contributions with forward references, related
work after the reader knows the idea, and limitations stated plainly. Also Lipton and Steinhardt's *Troubling Trends in ML
Scholarship* (say where gains come from, separate speculation from evidence, report failures) and ICML's own guidance (4-6
sentence abstract, 8-page body, impact statement).
