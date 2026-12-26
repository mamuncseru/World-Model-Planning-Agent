# World Model Planning Agent

[![Docs](https://img.shields.io/badge/docs-mamuncseru.github.io-0284c7)](https://mamuncseru.github.io/World-Model-Planning-Agent/)
![Status](https://img.shields.io/badge/status-work%20in%20progress-f59e0b)
![Python](https://img.shields.io/badge/python-3.10%2B-3776ab)

An agent that uses an LLM as a **learned dynamics model**: before committing to
an action it simulates candidate action sequences in imagination, scores the
imagined outcomes, and plays the first action of the best plan. When reality
contradicts a prediction, the miss is recorded and the rule memory is revised.
Benchmarked against a reactive **ReAct** baseline on success rate and
steps-to-goal — **at matched compute**.

📖 **Documentation:** <https://mamuncseru.github.io/World-Model-Planning-Agent/>

## The question

> **Is an LLM's prediction of a text environment accurate enough to plan
> against — and is the extra inference the planner spends worth more than
> handing that same budget to the reactive agent?**

Lookahead beats reacting whenever the model is perfect and rollouts are free.
Neither holds. Planning costs on the order of 10–50 LLM calls per action; ReAct
costs one. Every comparison is therefore reported per-episode *and* per-token,
against a compute-matched ReAct baseline handed the planner's measured budget.
If the planner cannot win at equal spend, that is the result.

## Headline result (Phase 0b probe)

Before building a planner, Phase 0b measured whether candidate LLMs can predict
one-step transitions in `vault` against ground truth (377 stratified samples
across 60 worlds, on one A40). **It changed the architecture:**

| World model | Exact | Position | `collapsed` | `unlock_ok` | Calls | Wall clock |
| --- | --- | --- | --- | --- | --- | --- |
| hand-coded prior (the bar) | 0.820 | 1.000 | 0.00 | 0.40 | 0 | 0 s |
| `Qwen2.5-7B`, monolithic (relational) | 0.414 | 0.729 | 0.00 | 0.00 | 377 | 59 s |
| `Qwen2.5-14B`, monolithic (coords, *told*) | 0.687 | 0.878 | 1.00 | 0.68 | 377 | 146 s |
| `Qwen2.5-14B`, factored | 0.844 | 1.000 | 1.00 | 0.30 | 97 | 37 s |
| **`Qwen2.5-7B`, factored** | **0.865** | 1.000 | 1.00 | 0.40 | **97** | **19 s** |
| `Qwen2.5-7B`, factored, *told the rules* | 0.984 | 1.000 | 1.00 | 0.93 | 97 | 18 s |
| *factored + oracle rules (ceiling)* | *0.992* | *1.000* | *1.00* | *1.00* | *0* | *0 s* |

- **Every monolithic variant lost to a dozen if-statements**, and the reason
  was arithmetic, not the hidden rules: `Qwen2.5-7B` knew it had *moved* 65% of
  the time but got the resulting coordinate right only 17% of the time (23%
  even when handed the destination coordinate in the prompt).
- **Factoring fixed it.** Deriving the observable bookkeeping in code and
  asking the LLM only the two hidden questions (*does this key open that door*,
  *does cracked floor hold under this load*) puts `Qwen2.5-7B` above the prior,
  cuts LLM calls from 377 to 97, and runs 3× faster.
- **Scale stops paying once the question is small.** Factored, 7B beats 14B
  (0.865 vs. 0.844 cold; 0.984 vs. 0.958 told) at half the wall clock, so
  **`Qwen2.5-7B-Instruct`, factored** is the operating point.
- **Learning the key mapping is worth 0.865 → 0.984.** Cold, 7B already gets
  `collapsed` right (1.00 vs. prior 0.00) and sits at prior level on unlocks
  (0.40). That gap is what Phase 5's rule memory has to close.

On the Phase 4 planner (12 validation worlds per tier, beam 5, horizon 4),
identical navigation with oracle vs. prior beliefs scores **1.00 vs. 0.00** on
`medium`, **0.92 vs. 0.92** on the `easy` negative control, and **0.17 vs.
0.00** on `hard` (still under investigation). See
[Results](https://mamuncseru.github.io/World-Model-Planning-Agent/results/) for
all figures and tables.

## The environment (`vault`)

`vault` is a deterministic, partially observable text gridworld designed so
lookahead has something to buy:

- **Irreversible failure:** cracked floor (`~`) collapses under load, ending
  the episode with no undo.
- **A hidden rule contradicting the prior:** keys and doors are coloured, but
  the key→door mapping is a random derangement fixed per *world family* (never
  red-opens-red). What is learned in episode 1 transfers to episode 2.
- **Consumed resources:** an unlock attempt destroys the key whether or not it
  fits; burning the wrong key in room 1 can silently make the exit unreachable.

Every required key sits in the first room, and optimal path length is matched
across tiers (median 21–22 steps everywhere), so gaps between `easy`,
`medium`, and `hard` reflect hidden dynamics rather than walking distance.

## Quick start

```bash
git clone https://github.com/mamuncseru/World-Model-Planning-Agent.git
cd World-Model-Planning-Agent
pip install -r requirements.txt

pytest                                            # 89 tests, CPU only, no network
python bench/probe.py --backend mock --worlds 4   # offline probe controls
python scripts/collect_docs_data.py               # regenerate planner & sweep data
```

The real world model runs on a GPU through the `hf` backend; everything else
runs on a deterministic offline `mock` backend in milliseconds. No reported
result comes from the mock.

## How the comparison is kept honest

| Contract | Enforced by |
| --- | --- |
| **Isolation:** no world model may import or touch `Vault` / `transition()` (except `oracle.py`, excluded from headlines) | `tests/test_world_model.py` parses the AST import graph |
| **Honest accounting:** no agent self-reports cost; the backend bills every call and token to one shared ledger | `CallLedger` (`src/wmp/ledger.py`) |
| **Matched compute:** every comparison is reported per-episode and per-token against a compute-matched ReAct baseline | Runner + `CallLedger` (Phase 2 / 6) |
| **No split drift:** `train` / `val` / `test` seed ranges are fixed in code | `SPLIT_SEEDS` (`src/wmp/envs/generator.py`) |

## Status

| Phase | State |
| --- | --- |
| 0a: `vault` environment, generator, exact solver (540 worlds validated) | ✅ Done |
| 0b: one-step dynamics probe on A40 (377 transitions, 1.5B / 7B / 14B) | ✅ Done |
| 1: core runtime (`Environment`, `LLMBackend`, `CallLedger`, runner) | ✅ Done |
| 2: ReAct and compute-matched reactive baselines | ⏳ Not started |
| 3: `FactoredWorldModel`, `PriorRules`, `LLMRules`, `OracleRules` | ✅ Done |
| 4: lookahead beam planner (`medium` 1.00 oracle; `hard` value function open) | 🚧 In progress |
| 5: `RuleMemory` / `MemoryRules` (built & tested; end-to-end learning curve pending) | 🚧 In progress |
| 6–7: held-out benchmark with CIs, TextWorld external check, final report | ⏳ Not started |

The full plan, design decisions, and known limitations are in
[ROADMAP.md](ROADMAP.md).

## Layout

```
src/wmp/
  envs/         base.py (interface), vault.py (dynamics), generator.py (worlds + exact solver)
  backends/     base.py, mock.py (deterministic offline), hf.py (Hugging Face GPU)
  world_model/  base.py, factored.py, rules.py, memory.py, llm.py, naive.py, oracle.py, prompts.py
  agents/       base.py, simple.py (RandomAgent, ScriptedAgent), planner.py (PlannerAgent)
  ledger.py     CallLedger — single source of truth for LLM calls and tokens
  runner.py     episode loop, per-kind failure accounting, trajectory logging
bench/          probe.py, probe.sh, smoke.sh
runs/           committed JSON probe reports behind every published number
scripts/        collect_docs_data.py, make_figures.py
tests/          89 unit and contract tests (CPU, no network)
docs/           this project's documentation site
```

## Documentation site

```bash
pip install -r requirements-docs.txt
mkdocs serve
```

It deploys to GitHub Pages automatically on every push to `main`.
