# wmp — a world-model planning agent

An agent that uses an LLM as a **learned dynamics model**: before it commits to
an action it simulates candidate action sequences in imagination, scores the
imagined outcomes, and plays the first action of the best plan. When reality
contradicts a prediction, the miss is recorded and the model is revised.

Benchmarked against a reactive **ReAct** baseline on success rate and
steps-to-goal — at matched compute.

Work in progress. See [ROADMAP.md](ROADMAP.md) for the plan and what has landed.

## The question

Lookahead beats reacting whenever the model is perfect and rollouts are free.
Neither holds. So the benchmark asks the two questions that are actually open:

> **Is an LLM's prediction of a text environment accurate enough to plan
> against — and is the extra inference the planner spends worth more than
> handing that same budget to the reactive agent?**

Planning costs on the order of 10–50 LLM calls per action; ReAct costs one.
Every comparison is therefore reported per-episode *and* per-token, against a
ReAct baseline handed the planner's measured budget. If the planner cannot win
at equal spend, that is the result.

## Two things the code enforces

**The world model may never touch the world.** The planner reasons over a
`WorldModel`; it holds no reference to the `Environment` and cannot import one.
Everything it knows arrives through observations the agent actually received. A
model that can peek at the true transition function isn't a world model, it's
the environment wearing a hat. The single exception is `OracleWorldModel`, which
wraps the real dynamics on purpose — it measures the planning *ceiling*, and it
is excluded from every headline number.

**Nothing accounts for its own cost.** All LLM calls go through one shared
`CallLedger`, charged by the backend as a side effect of doing the work.

## The environment

[`vault`](src/wmp/envs/vault.py) is a deterministic, partially observable text
gridworld built so lookahead has something to buy. Most gridworlds make every
mistake cost one step and be undone by the opposite move — under those dynamics
a greedy policy is near-optimal by construction and any "planning wins" result
is noise. Three properties break that:

- **Irreversible failure.** Cracked floor collapses under load, ending the
  episode. No undo.
- **A hidden rule that contradicts the model's prior.** Keys and doors are both
  coloured, but the key→door mapping is a random derangement fixed per *world
  family* — never red-opens-red. It is shared across every world in the family,
  so what is learned in episode 1 pays off in episode 2, which is what makes the
  model-update machinery measurable rather than decorative.
- **Consumed resources.** An unlock attempt destroys the key whether or not it
  fits. Trying every key is not free, and a wasted one can make the goal
  unreachable — a mistake that is silent when made and only bites rooms later.

```
################
#@ybpY..~.#....#     @ you        ~ cracked floor    E exit
#...g#..~.#...E#     y b p g keys  Y P locked doors   # wall
#....#..~.P....#
################
```

Every required key sits in the first room, and on `hard` the cracked strip lies
*between* the agent and the final door. So the agent must cross carrying exactly
the one key that door needs — which means knowing the mapping, and dropping
everything else first. Picking up every key you see is the natural reactive
behaviour, costs nothing for twelve steps, and is then instantly fatal.

Three tiers, differing in *what must be learned* rather than how far you walk:

| Tier | Key mapping | Keys consumed | Cracked floor | Role |
| --- | --- | --- | --- | --- |
| `easy` | identity | no | none | **Negative control.** Dynamics the LLM already assumes, nothing irreversible. A planner that wins here is measuring something other than planning |
| `medium` | derangement | yes | none | Resource reasoning |
| `hard` | derangement | yes | yes | Resource reasoning + an irreversible hazard tied to the hidden rule |

Worlds are built from a solution outwards and gated by an exact solver, so
solvability is a property of the construction. `max_steps` is set per world as a
multiple of its optimal plan, so "out of steps" means the same thing at every
size.

## Quick start

```bash
pip install -r requirements.txt
export PYTHONPATH=src
pytest tests/ -q          # no GPU and no network needed
```

The real world model runs on the cluster's A40s through the `hf` backend;
everything else runs on a deterministic offline `mock` backend so the agents,
the planner, and the analysis can be developed and tested on a laptop in
milliseconds. No reported result comes from the mock.

## Layout

```
src/wmp/
  envs/         base.py (interface), vault.py (dynamics), generator.py (worlds + exact solver)
  backends/     base.py, mock.py, hf.py
  world_model/  base.py, llm.py, oracle.py, memory.py
  agents/       react.py, planner.py
  ledger.py     CallLedger — the single source of truth for compute spent
```
