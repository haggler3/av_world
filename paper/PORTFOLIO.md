# What papers are in this repository, and what each still needs

Written 2026-12-11 after reading the whole repository (docs, results, the GPU runs). This is advice for an independent author. Every
number below comes from a result file named next to it.

## Recommendation in one paragraph

Submit **Paper A** (the instrument and failure factory, `paper/tmlr/main.pdf`) to **TMLR**. TMLR is a journal that accepts papers from
authors without an affiliation, has no page limit, and judges whether claims are correct and supported, not whether they are fashionable.
The pre-registered record and released code fit what it values. After that, the world-model and learning work is a second paper (B), and the
sim-to-real study is a third (C) aimed at a transportation journal. A fourth (D, diffusion world models) is workshop-sized. Do not merge them:
a single paper covering everything reads as "a big repo", and each reviewer community would find the parts outside its field thin.

## Paper A: Counting Crashes (the instrument and the failure factory)

**Claim.** A simulator used for safety evaluation is a counting instrument. One formula (time to resolve an effect is proportional to
1 / (log RR)^2 / (crash rate x throughput x pairing gain)) gives its design requirements. av_world meets them on a laptop CPU and doubles
as a rare-failure factory whose output loads into the field's existing tools.

**Status.** Draft complete: `paper/tmlr/main.tex` (journal version, single column) and `paper/main.tex` (ICML-format version, 8 pages).

**What makes it publishable now**
- A clear design principle with numbers (80 crashes for RR 1.5; 5 min on 4 CPU cores).
- Measured CPU scaling (`results/scaling/`), cost follows slots not vehicles (6 cities).
- Real-data contact: the 400-scene Argoverse 2 decomposition (gap 2.47 -> 0.85, `results/realism/scoreboard.json`).
- A failure database checked with the official readers of Waymo, AV2, MetaDrive and CommonRoad (889/889, `results/failures/validation.json`).
- **New: a pre-registered transport test** (`avlab/transport.py`, `results/transport/`), which answers the first objection any
  reviewer will raise ("your crash rate is 100x real roads"). Result: across a 148-fold range of base rates the fog rate ratio falls
  from 3.0 to 1.12 (all three hypotheses supported). Effects must be measured at a calibrated base rate; amplifying every risk changes
  the answer. This is the paper's strongest new argument for throughput over tilting.
- Over 40 pre-registered tests, failures reported.

**What a reviewer will still ask for, in order of how much it matters**
1. **A measured GPU number.** Raw simulator throughput on an accelerator is projected, not measured. One run fixes it:
   `python scripts/scaling_bench.py --copies 8,32,128,512,1024 --out results/scaling/gpu_a100.json` on any A100/H100/L4
   (about 15 minutes). The Modal account attached to this environment could do it, but the bridge from this sandbox was blocked, so it
   needs your approval or your own machine. Replace the hatched projection in Figure 2 with the measurement.
2. **A comparison against another simulator on the same task.** For example, load 100 failure scenarios into Waymax or GPUDrive and
   replay them with a log-replay policy; or count crashes per wall-clock hour in SUMO (zero) and CARLA (few) at matched settings. Even a
   small table makes the "counting instrument" framing concrete.
3. **A second neighbourhood for the evaluation findings.** H7 and H10 use Oakland only. Rerunning H10 (filter share vs unaided risk) in
   one other city is about an hour on a CPU.
4. **Absolute calibration.** The rate is 1-2 orders of magnitude above real roads. The paper says so and tests transport. A stronger
   version would fit the base rate to a real per-junction crash count (for example Pittsburgh's open crash data by intersection) and
   show the simulated ranking of junctions correlates with the real ranking. That is the single experiment most likely to turn a
   "nice tool" review into an accept.
5. **Seeds on the falsification numbers.** The latency onset (0.56 s) is from one scenario set; three more sets would give an interval
   over scenario sets, not just over Monte Carlo draws.

**Venue alternatives.** IEEE Transactions on Intelligent Transportation Systems (T-ITS) and Transportation Research Part C value the
calibration and failure-database parts more and the ML framing less; both accept independent authors. NeurIPS Datasets & Benchmarks is a
fit for the failure database alone.

## Paper B: Learning from a simulator that can intervene

**Claim.** A simulator that can fork the world gives learners data that logs cannot, and this changes what works. Interventional risk
critics help where observational ones hurt; a barrier can teach instead of filter; latent world-model planning does not beat a good prior.

**Material already in the repository**
- Interventional vs observational critic: 0.186 % -> 0.054 % vs 0.314 % at 10 % budget (`results/nets/counterfactual.json`, docs/NEURAL_NETS.md N2).
- Social response model N7 (effect error 0.11 vs 0.37 trained on logs), occlusion belief N6, but-for blame N5.
- Barrier as teacher: unaided crashes 0.64 -> 0.028 per AV-hour (`results/unaided/`).
- Latent world-model planner v1-v3, a clean negative result: averts 18 % of crashes vs 75 % for braking harder (wmplan/README.md).
- Conservative imagination: exploitation gap 1.54 -> 0.19-0.31 with a distance-from-data penalty (docs/WORLD_MODEL_UPGRADES.md).
- Learned sim agents: open-loop accuracy 93 % but closed loop crashes 3875 -> 11 after one DAgger round (docs/WORLD_MODELS.md section 3).

**What it needs.** One unifying experiment that pits "trained on forks" against "trained on logs" across three learners (critic, response
model, world model) with the same data budget; seeds (3-5) on every learning result; and a comparison with a published offline-RL baseline
(for example CQL or IQL on the logged data). Target: TMLR or CoRL.

## Paper C: Why simulated traffic looks gentle

**Claim.** Most of the reported gap between simulated and real traffic comes from the comparison (tracker noise, field of view, scene mix),
not from the drivers. Removing those first shows a structural car-following gap that IDM+ plus a deconvolved headway bank closes.

**Material.** docs/SIM2REAL.md, `realism/`, `results/realism/`: 400 real AV2 scenes, a ten-step pipeline, honest residuals (classifier
AUROC 0.95, jerk, TTC tails, log replay worse than constant velocity).

**What it needs.** A second real dataset (Waymo Open Motion or highD) to show the decomposition generalises; a comparison with at least one
learned sim-agent model on the same scoreboard. Target: Transportation Research Part C or IEEE T-ITS.

## Paper D (workshop): diffusion world models with a physics residual

**Material.** docs/WORLD_MODELS.md section 2, `results/dwm/`: the physics residual is essential (10x), flow matching beats diffusion at equal
steps, and every learned model fails to transfer to a different driving policy except the one with a physics decoder (1.06 vs 1.9-2.8).
Trained on one L4 GPU in 4 minutes. A good workshop paper on distribution shift in learned world models.

## What was done in this pass

- Easy-mode one-liners for the merged research tools: `easy.failures`, `easy.falsify`, `easy.paired`, `easy.learned_traffic`, plus weather
  knobs, documented in docs/EASY.md and tested in tests/test_easy.py.
- The pre-registered transport experiment (`results/transport/predictions.md`, committed before the run).
- The journal manuscript `paper/tmlr/main.tex` with a failure-factory section, interoperability table, a new Figure 7 (cross-city failure
  database) and Figure 8 (transport), an explicit statement of the absolute-rate gap, and learning results reduced to one paragraph.
- Full test suite run after the merges: all passing (one tolerance fix to tests/test_crashlog.py, explained in the commit).

## Author notes for independent submission

- The manuscript is anonymous for double-blind review. On acceptance, use `\usepackage[accepted]{tmlr}` and add your name; an
  affiliation line such as "Independent researcher" is normal and accepted. Use a contact address you are happy to publish.
- Post the preprint to arXiv with `\usepackage[preprint]{tmlr}`; arXiv's endorsement for cs.LG or cs.RO may require an endorser if you
  have no prior arXiv papers. A former advisor or co-author can endorse.
- Release the code with a tagged version and a DOI (Zenodo's GitHub integration does this automatically) and cite it in the paper.
