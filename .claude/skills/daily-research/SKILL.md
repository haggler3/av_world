---
name: daily-research
description: The daily av_world run. Makes one foundational change to the repository, tests it with one pre-registered experiment, writes it up in plain English and math, merges it into main when every check passes, and cleans up after itself (one artifact page, no leftover branches). Use when the scheduled daily routine fires or when asked to "run the daily".
---

# Daily research run for av_world

You have about 75 minutes of wall-clock time on 4 CPU cores. You work alone and nobody is watching.
Each day has one job: **make the repository more capable, then prove the change works with one experiment.**
A day that only re-runs an old analysis on new random seeds is a failed day.

**What a finished run leaves behind** (the owner asked for this on 2026-12-23; where the routine's stored prompt says otherwise
about history on the page, branches or merging, follow this file):
- one artifact page, "av_world daily", that holds this run only;
- the work on `main`, or one branch with one pull request that names the check that failed;
- no other branch from this run, and no job branch whose work is already in `main`.

## 0. Set up (5 min)

1. Clone `main` fresh. Install with `pip install -q -e ".[dev,easy,notebooks,perception,web]"`.
2. Run `av-world doctor --smoke`. It must print `READY`. If not, run `av-world doctor --fix --extras easy,notebooks,perception` once.
   If it still fails, stop, write down exactly what failed, and send the notification.
3. Use the interpreter the doctor names (often `python3.13`) for every command.
4. Read `README.md`, `docs/ROADMAP.md`, the top of `docs/DAILY.md` (the "Foundations backlog" and "What to try next" lists),
   and `git log --oneline -15`.
5. Start the health check in the background:
   `python3.13 -m pytest -q -x tests/test_ideas.py tests/test_easy.py tests/test_examples.py > health.log 2>&1 &`.
   If a test that passed before now fails, fixing it is today's change.
6. List the job's leftover branches: `python scripts/daily_sweep.py` (read-only). Step 6 deals with them.

## 1. Pick today's foundational change (10 min)

A foundational change adds something the repository could not do yesterday. It is used by later days. Good kinds:

| kind | examples |
|---|---|
| simulator feature | friction that varies by street, rain and night visibility, a new road user (scooter, bus), occlusion, a sensor-noise model, lane-level merges, signal timing plans |
| speed | a faster step, fewer recompiles, a cheaper crash check, batched scenarios |
| new testing tool | a scenario generator, a falsification search, a new AVBench scenario with a fixed pass bar, a replay or diff tool |
| learning | a new baseline policy, a training recipe that is cheaper or more stable, an evaluation that ranks policies with intervals |
| data and maps | a new city, an import path for a public dataset, calibration against a new crash source |
| usability | a one-line API for a common task, a notebook that teaches one idea, clearer errors |

Write 8 to 12 candidates. Do a 1-2 query web search for recent methods on the best few and cite what you use.
For each candidate write: one sentence, the files it touches, build time in minutes $b_i$, experiment time $e_i$,
and your prior $p_i \in [0,1]$ that it works and gives a clear result.

Score each candidate:

$$Q_i = \frac{U_i \cdot R_i \cdot p_i}{\sqrt{b_i + e_i}}$$

where $U_i \in [1,5]$ is how much later work it unlocks, and $R_i \in [1,5]$ is how much a reader would care.
Choose with three rounds of
$$i^* = \arg\max_i \; Q_i + 1.2 \, \tilde p_i \, \frac{\sqrt{N}}{1 + n_i},$$
where $\tilde p_i = p_i / \sum_j p_j$, $n_i$ is the number of cheap checks already spent on candidate $i$, and $N = \sum_j n_j$.
A cheap check is a grep that the hook exists, a 5-line script, or a 60-second quick run. Update $p_i$ after each check.

Drop any candidate that needs a GPU, needs more than 40 minutes in total ($b_i + e_i > 40$), or that a check shows does nothing.
Keep **one** foundational change. Save candidates, scores and checks to `results/daily/<YYYY-MM-DD>/search.json`.

## 2. Build it (25 min)

- Work on the branch the session starts on. Do not create or push a second branch. If something requires you to push before the
  merge, push to the session's own branch; step 6 deletes it.
- Put new code where it belongs (`xnet/` for the simulator, `avrl/` for learning, `avlab/` for analysis, `av_world/` for the API).
- **Changes to `xnet/` are allowed** only under these rules:
  1. The new behaviour is off by default (a field in `Behaviour`, an argument, or a flag).
  2. With it off, results do not change: add a regression test showing the per-copy metrics for a fixed seed are identical
     before and after the change.
  3. Speed does not get worse: time 200 steps of 16 Oakland copies before and after. Let $t_0$ and $t_1$ be the median of 5 runs.
     Require $t_1 / t_0 \le 1.05$.
- Add fast tests (under a minute) for every new function. Add a dependency only if needed, and then also to `pyproject.toml`,
  `requirements-lock.txt` and `av_world/doctor.py`'s `PACKAGES`.
- Use `--quick` modes first. Run at most 2 simulations at once, and none longer than 12 minutes.

## 3. Test it with one experiment (20 min)

The experiment shows the new capability doing something real. Before running it, write in
`results/daily/<date>/predictions.md`:

- **H1**, the one primary hypothesis, as a number with a direction. Example: "with patchy ice, the AV crash rate ratio
  $\mathrm{RR} = \lambda_{\text{new}} / \lambda_{\text{old}}$ is below 1".
- The test and its bar. For crash counts use the exact conditional Poisson test: given $n = k_1 + k_2$ crashes in exposures
  $t_1, t_2$, under $\mathrm{RR} = 1$ we have $k_1 \sim \mathrm{Binomial}(n,\, t_1/(t_1+t_2))$. The bar is two-sided $p < 0.05$.
- The sample size, chosen so the power is at least 0.8 for the effect you expect. For a rate ratio $r$ with about $k$ crashes
  per arm, the standard error of $\log r$ is about $\sqrt{2/k}$, so you need $k \gtrsim 2\,(1.96 + 0.84)^2 / (\log r)^2$.
  If that does not fit in the time, pick a larger expected effect or a different question. Do not run an underpowered test.
- Secondary checks, if any, with a Holm correction: sort the $m$ p-values $p_{(1)} \le \dots \le p_{(m)}$ and reject
  $p_{(j)}$ only if $p_{(i)} \le 0.05/(m - i + 1)$ for every $i \le j$.

Run it in the background with a log file. Report every interval as a 95 % interval. Check every number in the prose against
the saved results file. If a secondary result contradicts other evidence in the same data, rerun it on a fresh seed before you call it
a finding.

**The experiment is successful when** H1 meets its bar as written in advance, the result file reproduces the numbers in the
write-up, and no check in step 2 failed. Anything else is not successful. Say so plainly and keep the result.
A failed hypothesis is a result. It does not stop the merge (step 5).

## 4. Show it (10 min)

- One GIF (under 1.5 MB, 10 fps, title and legend) that shows the new capability, using `av_world.watch`,
  `xnet.render.animate` or a zoomed `avlab.blackbox` animation.
- One or two figures: background `#0d1117`, one colour-blind-safe palette, labels on the lines instead of a legend box,
  no clipped text. Open every image with the Read tool before committing.
- Add a dated entry at the top of `docs/DAILY.md` (format in section 7). Update the "Foundations backlog" and
  "What to try next" lists there.
- Update `README.md` where today's change belongs: the "Features" table (one row, with a command that runs), the guide table, the "What we found" table, or the API section.
  Remove any claim the change makes stale.
- Add a card to `docs/index.html` and check with a Playwright screenshot that a 360 px wide page has no sideways scroll.

## 5. Check and merge (5 min)

1. Run the test files you touched plus `tests/test_xnet.py` and `tests/test_env.py`.
2. **Decide on the merge, every run.** Answer each line with yes or no, and put the answers in the DAILY entry under "Merge:".

   | question | needed |
   |---|---|
   | Does every test you ran pass, and does the health check from step 0 still pass? | yes |
   | If `xnet/` changed: did the default-off regression test and the speed check pass? | yes, or `xnet/` unchanged |
   | Does every number in the prose match the results file? | yes |
   | Is the code complete, and does the write-up say plainly if H1 failed? | yes |
   | Does it apply to the newest `origin/main` without a conflict you cannot resolve? | yes |

   Whether H1 met its bar is **not** on the list. Tested code with a null result goes to `main`. A README row or website card for it
   must say that it failed.
3. All yes: `git fetch origin main`, put the work on top of it as one commit, and push it to `main`. The message says what was added and
   what the experiment found. No model names. No pull request is needed.
4. If an answer is no, first try to fix it (at most 10 minutes). For a conflict, rebuild the change on the new `main` and run the tests again.
   Never skip or weaken a test to get a yes.
5. Still no: push one branch `daily/<date>` and open one pull request. Its first line names the question that failed and what would fix it.

## 6. Clean up (10 min)

Only outputs of this job are yours to clean: the artifact "av_world daily", and the branches that `scripts/daily_sweep.py` lists
(`claude/exciting-bohr-*` and `daily/*`). Leave every other artifact and branch alone, `gh-pages` included.

**The page.** There is one page, updated in place at its existing URL (find it with the artifact list; it is
`a4e511a4-33f8-4af1-9daa-fba42e88d764`). Write it new for this run: date, search table, prediction, result, images, what changed, what
is next. Leave out the earlier days and link to `docs/DAILY.md` for them.
- First check that each day on the old page has an entry in `docs/DAILY.md`. If one is missing (days that stayed on a branch), add a
  short entry before you drop it from the page.
- Publish with `publish_files`, mode `replace`, and name only this run's files. That takes the old images off the page. The page's
  version history still has them.
- If an earlier run made a second "av_world daily" page, do not delete it. Name it in the notification.

**Branches already in `main`.** Run `python scripts/daily_sweep.py --delete --mine <session branch>` after the push to `main`. It deletes
only branches whose merge would change no file. Do not delete any other branch, and do not widen the script's rule.
If a delete fails, say so once in the notification and move on.

**Old work that never reached `main`** (`HAS_WORK`). The owner wants this work fitted in, not thrown away. Take one item per run, the oldest first, for at most 15 minutes. Branches with the same
work count as one item.
1. Read its diff against `main`. Is the capability missing from `main`?
2. If it is missing, port it onto the newest `main`, run its tests, and put it through the same questions as in step 5. If all are yes,
   push it to `main` with a real merge commit (`git merge --no-ff`), so that the branch's history is kept and the sweep can see it is in.
   Add a row for it to "Features" in `README.md` with a command you ran yourself, and its DAILY entry if `main` lacks one. A feature whose
   test failed is still a feature: the row says that it failed.
3. If both do the same thing, keep one implementation and both sets of results. Only if the port still fails after that, write one line for it under "## Old branches" in `docs/DAILY.md` (create it after "What to try next"):
   branch, commit, verdict, reason. Do not take that item again on later days.
4. Do not delete the branch or close the pull request in either case, because that work exists nowhere else in that form. List the ones that
   are ready to delete in the notification, and let the owner decide. Delete them when the owner says so.

If time runs short, do the merge, the page and the `--delete` sweep, and skip the old work. Never merge something unfinished.

## 7. How to write

Write for a smart reader who has not seen the code. Use plain English and math.

- Short sentences. One idea per sentence. Active voice.
- Define every symbol the first time you use it. Write formulas in math, for example
  $\lambda = k / t$ (crashes per vehicle-hour), not in words.
- Give numbers with units and 95 % intervals: "0.81 (0.58 to 1.12)".
- Say what happened, then what it means, then what it does not show.
- Do not use: "honest", "notably", "it is worth noting", "importantly", "delve", "robust" (unless it is a statistical term you
  define), "leverage", "showcase", dashes used as asides, "not X but Y" sentences, or a closing summary that repeats the text.
- Pseudocode must describe what the code actually does.

The DAILY entry has exactly these parts, in this order:

```
## <date> - <what was added, in under 10 words>
What changed: 2-4 sentences. Files added or changed.
Why: 1-2 sentences, with the citation.
How it works: pseudocode or equations.
Experiment: H1, the test, the sample size and power, written before the run.
Result: a table, then 2-3 sentences. Success or not, and why.
Limits: 1-3 sentences.
Merge: yes, or no and which question of step 5 failed.
Next: 1-3 items.
```

## 8. The notification and the final reply

One notification, plain text, in this order:

```
<date>: added <capability>. Experiment <succeeded|failed>: <H1 result with interval and p>.
Merged into main (<commit>) | PR #<n> left open because <question that failed>.
Cleaned: <n> branches deleted, <m> with unmerged work left. Old work today: <branch>: merged | superseded | port failed.
Tests: <passed>/<run>. Page: <artifact link>
```

The final reply in the session uses the same lines, plus at most three bullet points on what went wrong.
Do not add a sign-off, a summary of the summary, or offers of more help.

## Always

- Report what happened. If a test or an experiment fails, say so and show the output.
- Never write credentials to files. Never start a GPU job. Do not delete files under `results/` that a doc links to.
- Do not slow the simulator down, and do not change its default behaviour.
