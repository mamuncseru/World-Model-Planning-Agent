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
| World model | **Factored**: exact bookkeeping in code + `Qwen2.5-7B-Instruct` for the two hidden rules. Chosen by Phase 0b measurement — 7B beats 14B here, at half the wall clock | Every monolithic LLM variant lost to hard-coded priors, failing at coordinate arithmetic rather than at the rules. Factoring puts the same 7B above the prior, near the ceiling once informed, and 3× faster |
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
one deliberate exception is `oracle.py`, which *does* read the real rules — it
exists precisely to measure the ceiling (see below), is excluded from all
headline numbers, and is the single file the structural import test exempts.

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
   coloured, but the key→door mapping is a **random derangement fixed per world
   family** — no colour ever opens its own colour. The overwhelming prior is
   red-key-opens-red-door, and Phase 0b confirmed it: cold, the world model
   predicts unlocks at exactly prior level. Because the mapping is shared across
   a family, what is learned in episode 1 pays off in episode 2.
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
- [x] **Phase 0b — Probe.** Measured candidate models' one-step transition
      prediction accuracy against ground truth on the A40. **Done — and it
      changed the architecture; see the findings below.** The monolithic LLM
      dynamics model lost to a dozen hard-coded if-statements; a *factored*
      model beats them and lands near the ceiling once informed.
- [x] **Phase 1 — Core runtime.** `Environment` interface, `LLMBackend`
      (`mock` / `hf`), `CallLedger`, the episode runner with per-kind failure
      accounting, and JSONL trajectory logging. Random and optimal agents as
      floor and ceiling. **Done.**
- [ ] **Phase 2 — Baselines.** Random and a hand-written reactive policy as
      floors; **ReAct** (thought → action → observation, no lookahead) as the
      headline baseline. This is the line every later number is measured
      against.
- [x] **Phase 3 — World model.** `FactoredWorldModel` (exact bookkeeping plus a
      `RulePredictor` for the two hidden rules), `PriorRules`, `LLMRules`, and
      `OracleRules` as the sanctioned ceiling. Standalone accuracy measured
      before any planning, because a planner built on an unmeasured model is
      uninterpretable. **Done — see findings.** Still to add: a calibrated mock
      rule predictor, so planner behaviour can be exercised at a chosen accuracy
      without a GPU.
- [ ] **Phase 4 — Planner.** Imagined rollouts scored by a value heuristic,
      beam search over action sequences, explicit risk penalties for
      irreversible transitions, and receding-horizon replanning (execute the
      first action, re-plan). Beam width, horizon, and replan cadence are the
      compute knobs.
- [ ] **Phase 5 — Model updates.** Compare each prediction to what actually
      happened; on a mismatch, record the surprise and revise a textual rule
      memory that is retrieved into later prediction prompts. Phase 0b makes
      the target exact: the cold factored model sits at prior level on unlocks
      (0.40) and reaches 0.93–1.00 when told the mapping, so **learning the
      mapping is worth 0.865 → 0.984 in prediction accuracy**. Track it over
      episodes within a family — if it does not rise, the update mechanism is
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

## Phase 0b findings — the probe changed the design

One-step transition prediction, scored against ground truth on 377 stratified
samples drawn from 60 worlds (20 per tier), on one A40. `exact` means position,
inventory, event and done are **all** right. `informed` means the hidden rules
were stated outright in the prompt — the ceiling on what any amount of learning
could reach.

| Model | exact | position | event | `collapsed` | `unlock_ok` | seconds |
| --- | --- | --- | --- | --- | --- | --- |
| static (predicts nothing changes) | 0.103 | 0.743 | 0.106 | 0.00 | 0.00 | 0 |
| **naive prior** (hard-coded) | **0.820** | 1.000 | 0.867 | 0.00 | 0.40 | 0 |
| *factored + oracle rules (ceiling)* | *0.992* | *1.000* | *1.000* | *1.00* | *1.00* | *0* |
| Qwen2.5-1.5B, grid, cold | 0.058 | 0.552 | 0.294 | 0.00 | 0.00 | 27 |
| Qwen2.5-7B, grid, cold | 0.255 | 0.536 | 0.462 | 0.00 | 0.05 | 67 |
| Qwen2.5-7B, relational, cold | 0.414 | 0.729 | 0.653 | 0.00 | 0.00 | 59 |
| Qwen2.5-14B, coords, cold | 0.578 | 0.873 | 0.748 | 1.00 | 0.03 | 129 |
| Qwen2.5-14B, coords, informed | 0.687 | 0.878 | 0.782 | 1.00 | 0.68 | 146 |
| Qwen2.5-14B, factored, cold | 0.844 | 1.000 | 0.894 | 1.00 | 0.30 | 37 |
| Qwen2.5-14B, factored, informed | 0.958 | 1.000 | 0.966 | 1.00 | 0.84 | 36 |
| **Qwen2.5-7B, factored, cold** | **0.865** | 1.000 | 0.912 | 1.00 | 0.40 | **19** |
| **Qwen2.5-7B, factored, informed** | **0.984** | 1.000 | 0.992 | 1.00 | 0.93 | **18** |

Three things fell out, and the third one changed the architecture.

**1. A monolithic LLM dynamics model does not work at this scale.** Every
monolithic variant lost to a dozen hard-coded if-statements. The gap is not
subtle: the best of them (14B, coordinates supplied, hidden rules supplied)
reached 0.687 against the prior's 0.820.

**2. The failures were in bookkeeping, not in the rules.** Qwen2.5-7B predicted
`moved` correctly 17% of the time while getting the *event* right 65% of the
time — it knew it had moved and could not say where to. Handing it the
destination coordinate in the prompt moved that to 23%. Meanwhile it was fine on
`took_key` (0.90) and `dropped_key` (0.85). Presentation mattered a lot —
swapping the ASCII grid for a relational description lifted 7B from 0.255 to
0.414 — but no presentation fixed the arithmetic.

**3. Factoring the model fixed it.** Splitting the transition into the part that
is *derivable* from the observation (where a move lands, what a wall blocks,
what leaves the inventory) and the part that is genuinely *hidden* (does this
key open that door, does the floor hold under this load) put the same 7B model
above the prior — and near the ceiling once informed. It is also three times
faster, because the LLM is consulted only for the handful of transitions that
turn on a hidden rule rather than for every one.

The per-event breakdown is what makes this a design decision rather than a
score. Cold, the factored 7B is **already right about `collapsed` (1.00 against
the prior's 0.00)** — it knows cracked floor is dangerous under load — and
**exactly at prior level on unlocks (0.40)** — it does not know the key mapping
and defaults to red-opens-red. Told the mapping, unlocks go to 1.00 / 0.93.

So the remaining gap is a single, sharply-defined thing: **learning the key
mapping from experience is worth 0.865 → 0.984**, and that is precisely what
Phase 5 has to deliver. A vaguer result would have left "improve the world
model" as the next step; this one names the quantity.

**4. Scale stops paying once the question is small.** Monolithically, 14B beat
7B on every variant — 0.578 against 0.369 on the `coords` view. Factored, the
ordering reverses: 7B reaches 0.865 / 0.984 where 14B manages 0.844 / 0.958, at
half the wall clock. The two models fail differently under the derangement, and
in a way that shows what "cold" accuracy is really measuring: 14B is *better* at
predicting a failed unlock (0.60 vs 0.40) and *worse* at a successful one (0.00
vs 0.40), because it leans toward "this key does not fit". That bias is right
more often than not — under a derangement most guesses do fail — so it buys a
cheap edge cold and costs real accuracy on the unlocks that actually matter.

**Qwen2.5-7B-Instruct in the factored model is therefore the operating point**,
picked on measurement rather than on the assumption that bigger is better.

### What this costs, stated plainly

The derivable half of the factored model is **hand-written for this
environment**. That is a real limitation and it narrows the claim: this project
now measures *planning against a model whose hidden rules are learned*, not
end-to-end dynamics learning from raw text. The honest framing is that the LLM
is doing the part that cannot be derived, and code is doing the part that can.

The monolithic results above are kept and reported rather than discarded,
because "we tried the obvious thing and measured why it fails" is the evidence
that justifies the architecture.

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

*(Written from results, not hopes.)*

- **The derivable half of the world model is hand-written for this
  environment.** The project measures planning against a model whose *hidden
  rules* are learned, not end-to-end dynamics learning from raw text. Phase 0b
  is the justification and the monolithic numbers are reported alongside.
- **The planner's navigation heuristic is hand-written too**, and it turned out
  to be the hard part. It is shared unchanged by every planner variant, so
  comparisons between world models are still like-for-like — but it means a
  planner failure is not necessarily a world-model failure, which is exactly why
  the oracle row exists.
- **`hard` is not solved even with a perfect world model** (see below). Until
  that gap closes, `hard` cannot carry a claim about planning versus reacting.

## Planner status (Phase 4, in progress)

Success rate on 12 val worlds per tier, beam 5, horizon 4:

| Tier | planner + oracle rules | planner + prior rules | random |
| --- | --- | --- | --- |
| `easy` | 0.92 | 0.92 | 0.00 |
| `medium` | **1.00** | 0.00 | 0.00 |
| `hard` | 0.17 | 0.00 | 0.00 |

`medium` is the result the project is after in miniature: identical planner,
identical navigation, and the only difference is what the model believes about
the key mapping — 1.00 against 0.00. `easy` behaves as the negative control
should, with oracle and prior identical because on that tier the prior is right.

`hard` is not working yet, and the cause is understood well enough to state:
with a perfect model the agent still times out. A horizon sweep settles what it
is *not* — success was 0.08 at horizon 4, 6, and 8 alike, so the search is not
short-sighted, and doubling the beam moved it only to 0.17. The remaining
failures are the value function losing its gradient rather than the search
failing to look far enough. Four separate deadlocks have been found and fixed
this way (goal thrash, drop-retake loops, an unreachable-goal exploit, and a
tile classified as a key never also counting as a doorway), each found by
tracing a failing episode rather than by tuning weights, and each is recorded in
a comment where it happened.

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
