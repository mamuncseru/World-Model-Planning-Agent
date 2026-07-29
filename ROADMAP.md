# Roadmap — World-Model Planning Agent

Living plan. Updated as phases land.

**Goal.** Give an agent a *learned dynamics model* — an LLM that predicts what
the environment will do — and have it plan by simulating candidate action
sequences in imagination before committing to a single real action. When a
prediction misses reality, the miss is recorded and the model is revised.
Benchmark it against a reactive ReAct agent on **success rate** and
**steps-to-goal**, at matched compute.

The question is not "does lookahead beat reacting." Given unlimited imagined
rollouts and a perfect model, of course it does. The real questions are:

> **Is an LLM's prediction of a text environment accurate enough to plan
> against — and is the ~10–50× extra inference the planner spends worth more
> than spending that same budget on the reactive agent?**

Both halves have to be answered with numbers, or the result is a demo rather
than a benchmark.

## Decisions locked in

| Decision | Choice | Why |
| --- | --- | --- |
| Compute | Slurm `gpu` partition, `nedc_012` — 4× A40 48GB, idle, no walltime limit | Same cluster as the sibling TTC project; lets policy and world model sit on separate GPUs |
| Backend | Mock-first (deterministic, offline) with a real `hf` backend behind one interface; `anthropic` stubbed for when a key exists | No API key on this host, and tests/CI must run with no GPU and no network |
| World model | Chosen by **Phase 0 measurement**, not assumption — candidates Qwen2.5-1.5B / 7B / 14B-Instruct | If no candidate can predict transitions above the trivial baseline, the project's premise is falsified on day one. Better to find that out first |
| Environment | **Custom text gridworld** (`vault`), not TextWorld/ALFWorld | Stock benchmarks either have no irreversible mistakes (so lookahead can't pay) or confound dynamics-learning with parser difficulty. See "Why not a stock benchmark" below |
| Output format | Constrained JSON from the dynamics model, parsed and validated | A world model whose predictions can't be mechanically compared to reality can't be scored, and can't detect its own surprises |
| Accounting | Every LLM call and token charged to one shared `CallLedger` | Same contract as the sibling project. A planner that self-reports its own cost can flatter itself |
| Determinism | Environment fully deterministic; seeds fixed per world | A stochastic env would confound "the model was wrong" with "the world rolled differently" — exactly the distinction this project is about |

## The two contracts

A world-model result is only as honest as its isolation and its accounting.
Both are enforced in code, not by convention.

### 1. The isolation contract — the model may never touch the world

The planner reasons over a `WorldModel`, which exposes
`predict(state, action) -> Prediction`. It has **no reference to the
`Environment`**, cannot import it, and is constructed without it. Everything
the model knows about the world arrives through observations the agent
actually received.

This sounds obvious and is the single easiest thing to get wrong. A world model
that can peek at the true transition function is not a world model; it is the
environment wearing a hat, and every result derived from it is worthless. The
one deliberate exception is `OracleWorldModel`, which *does* wrap the real
environment — it exists precisely to measure the ceiling (see below) and is
excluded from all headline numbers.

### 2. The compute contract — compare at matched budget

A planner that expands a beam of 8 candidates over a horizon of 5 spends on the
order of 40 LLM calls to choose one action. ReAct spends one. Reporting "the
planner wins on success rate" against that is not a finding, it is a budget
difference.

So every comparison is reported twice:

- **Per-episode**, the natural unit a user cares about.
- **Per-LLM-call and per-token**, with a **compute-matched ReAct** baseline that
  is handed the planner's measured budget and allowed to spend it the way a
  reactive agent naturally would — best-of-N action proposals with
  self-consistency voting, and more retries after failure.

If the planner cannot beat ReAct-at-equal-spend, that is the result, and it gets
reported as the result.

## Why not a stock benchmark

ALFWorld, TextWorld, and Jericho were all considered and rejected for v1:

- **Lookahead only pays where mistakes are expensive.** In most gridworld and
  household-task benchmarks, a wrong move costs one step and is undone by the
  opposite move. Under those dynamics a greedy reactive policy is near-optimal
  by construction, and any planner "win" is noise. The environment has to
  contain choices you cannot take back.
- **The dynamics must be genuinely unknown to the LLM.** If the transition rules
  are the obvious ones ("go north → you are one cell north"), the LLM already
  knows them from pretraining, nothing is *learned*, and the model-update
  machinery is decoration. The rules that matter have to contradict the model's
  prior.
- **Parser difficulty is a confound.** Failures in Jericho are dominated by
  guessing the right verb phrasing. That is a real problem, but it is not this
  problem, and it would swamp the signal.

A TextWorld adapter behind the same `Environment` interface is planned for
Phase 6 as an external-validity check, once the custom environment has shown
the effect exists.

## The environment: `vault`

A deterministic, partially observable text gridworld built so that lookahead has
something to buy. The agent sees a local window, not the map.

Three properties, each doing a specific job:

1. **Irreversible failure.** Cracked floor tiles collapse under load. Stepping on
   one while carrying too much ends the episode. There is no undo, so a reactive
   agent that discovers the rule by triggering it has already lost.
2. **A hidden rule that contradicts the LLM's prior.** Keys and doors are both
   coloured, but the key→door mapping is a **random permutation per world**. The
   overwhelming prior is red-key-opens-red-door. It is usually wrong, and the
   agent has to learn the actual mapping from failed attempts.
3. **Consumed resources.** A key is destroyed by the attempt, whether or not it
   worked. So "try every key on every door" is not a free strategy, and a wrong
   guess can make the goal unreachable — the mistake is silent and only bites
   later, which is exactly the failure mode one-step reactive agents cannot see.

Difficulty tiers exist so the benchmark can show where lookahead *doesn't* pay,
which is as much a result as where it does:

| Tier | Key mapping | Keys consumed | Cracked floor | Expectation |
| --- | --- | --- | --- | --- |
| `easy` | identity (red→red) | no | none | Lookahead should **not** help. Reactive is near-optimal; a planner that wins here is measuring something other than planning |
| `medium` | permuted | yes | none | Lookahead should help via resource reasoning |
| `hard` | permuted | yes | yes | Lookahead should help most; reactive should fail irreversibly |

## Phases

- [x] **Phase 0a — Scaffold & environment.** Repo, this roadmap, the `vault`
      environment, its generator and exact solver. **Done — validated below.**
- [ ] **Phase 0b — Probe.** Measure, on the A40: candidate models' **one-step
      transition prediction accuracy** against ground truth, and sampling
      throughput. Pick the world model from the measurement rather than from a
      guess. If no candidate clears the trivial baseline, the project's premise
      is falsified and that is the finding.
- [ ] **Phase 1 — Core runtime.** `Environment` interface, `LLMBackend`
      (`mock` / `hf` / `anthropic`), `CallLedger`, the episode runner, and
      JSONL trajectory logging with full state/action/observation records.
- [ ] **Phase 2 — Baselines.** Random and a hand-written reactive policy as
      floors; **ReAct** (thought → action → observation, no lookahead) as the
      headline baseline. This is the line every later number is measured
      against.
- [ ] **Phase 3 — World model.** `WorldModel.predict(state, action)` returning
      validated structured output, with three implementations: the LLM model,
      `OracleWorldModel` (wraps the true environment — the ceiling), and a
      calibrated mock. Measure standalone prediction accuracy before any
      planning happens, because a planner built on an unmeasured model is
      uninterpretable.
- [ ] **Phase 4 — Planner.** Imagined rollouts scored by a value heuristic,
      beam search over action sequences, explicit risk penalties for
      irreversible transitions, and receding-horizon replanning (execute the
      first action, re-plan). Beam width, horizon, and replan cadence are the
      compute knobs.
- [ ] **Phase 5 — Model updates.** Compare each prediction to what actually
      happened; on a mismatch, record the surprise and revise a textual rule
      memory that is retrieved into later prediction prompts. Track prediction
      accuracy **over episodes** — if it does not rise, the update mechanism is
      decoration and gets reported as such.
- [ ] **Phase 6 — Benchmark.** Held-out world set, all agents, all tiers.
      Success rate, steps-to-goal, irreversible-failure rate, LLM calls and
      tokens, paired bootstrap confidence intervals, and the compute-matched
      ReAct comparison. TextWorld adapter as an external-validity check.
- [ ] **Phase 7 — Report.** Markdown + self-contained HTML + JSON, with
      findings *derived from* the numbers.

## Environment validation (Phase 0a)

540 worlds — three tiers × three splits × 60 seeds — generated, solved exactly,
and the resulting plan replayed through the real dynamics:

| Tier | Optimal steps (min/median/max) | Median `max_steps` | Unsolvable |
| --- | --- | --- | --- |
| `easy` | 18 / 21 / 25 | 53 | 0 / 180 |
| `medium` | 17 / 21 / 25 | 64 | 0 / 180 |
| `hard` | 18 / 22 / 25 | 87 | 0 / 180 |

Every plan escapes when replayed against `transition()`, so the solver agrees
with the world rather than with a second implementation of it.

The load-bearing number here is that **optimal path length is flat across
tiers** — median 21–22 everywhere, same range. The tiers are matched on how far
you have to walk and differ only in what you have to *know*, which is what lets
a success-rate gap between tiers be attributed to the hidden dynamics instead of
to distance. Had `hard` also been longer, every result would have been
confounded and the confound would have been invisible in the headline numbers.

The step budgets differ (53 / 64 / 87) because the slack multiplier is
per-tier: on `hard`, recovering from a wrong key guess means walking back across
the cracked strip to swap keys, which is part of solving the world correctly
rather than dithering, and a flat budget would score it as "out of steps".

## What gets measured

Success rate and steps-to-goal are the headline, but on their own they cannot
distinguish a good planner from an expensive one, or a good world model from a
lucky one. The full set:

| Metric | Why it is here |
| --- | --- |
| **Success rate** | The headline. Reached the exit within the step limit |
| **Steps-to-goal** | The headline, on successes only. Reported with the success rate always attached — a method that only succeeds on easy worlds gets a flattering step count |
| **Irreversible-failure rate** | Died on cracked floor, or made the goal unreachable by burning the wrong key. The specific thing lookahead is supposed to prevent |
| **LLM calls / tokens per episode** | What the win costs. Without it, no comparison is honest |
| **World-model prediction accuracy** | Per-episode, and over time. The load-bearing quantity: planning quality is bounded by it |
| **Planner regret vs. oracle** | Same planner, oracle model. Separates "planning is a bad fit here" from "our model is too inaccurate to plan with" — two failures that look identical in the success rate |
| **Surprise rate** | How often reality contradicted the prediction. Should fall across episodes if learning works |

## Evaluation protocol

Worlds are procedurally generated from seeds and split three ways, with no
overlap. The seed ranges are fixed in code so the split cannot drift.

- **train** — develops the prompt, fits the rule-memory format, and calibrates
  the mock.
- **val** — chooses hyperparameters: beam width, horizon, replan cadence, risk
  penalty.
- **test** — held out. Read **once**, by the report.

## Known limitations

*(Written from results, not hopes. Populated as phases land.)*

## Layout

```
src/wmp/
  envs/         base.py (interface), vault.py (the gridworld), generator.py
  backends/     base.py, mock.py, hf.py, anthropic_backend.py
  world_model/  base.py, llm.py, oracle.py, mock.py, memory.py (learned rules)
  agents/       react.py, planner.py, reactive.py, random_agent.py
  ledger.py     CallLedger — the single source of truth for compute spent
  runner.py     Episode loop, trajectory logging, resume
  analysis.py   Curves, bootstrap CIs, per-tier breakdown
  report.py     Markdown + HTML + JSON
  cli.py        probe | play | run | sweep | report
```
