# Concepts

This page explains the ideas the codebase is built around: why the `vault`
domain exists, the two contracts enforced in code, why the world model is
factored, and how the receding-horizon planner and rule memory work.

---

## Why `vault` instead of a stock benchmark

Stock text environments (ALFWorld, TextWorld, Jericho) were evaluated and
deferred for v1 for three reasons:

1. **Lookahead only pays where mistakes are irreversible.** In most gridworlds,
   a wrong move costs one step and is undone by the opposite move. Under those
   dynamics a greedy reactive policy is near-optimal by construction.
2. **The dynamics must contradict the LLM's prior.** If the rules are obvious
   ("go north → one cell north", "red key opens red door"), the LLM already
   knows them from pretraining and rule learning is decorative.
3. **Parser difficulty is a confound.** Failures in Jericho are dominated by
   guessing verb phrasing rather than planning.

`vault` (`src/wmp/envs/vault.py`) is deterministic, partially observable (view
radius 2, a 5×5 local window), and built around three properties:

- **Irreversible failure:** cracked floor tiles (`~`) collapse when stepped on
  while carrying `load_limit` (default 2) or more keys, immediately ending the
  episode (`outcome = "collapsed"`).
- **A hidden derangement shared per world family:** keys and doors come in five
  colours (`red`, `green`, `blue`, `yellow`, `purple`). On `medium` and `hard`,
  `make_family()` draws a random permutation with **no fixed points** — no
  colour opens its own colour. Because the mapping is shared across every world
  in the family, what is learned in episode 1 pays off in episode 2.
- **Consumed resources:** an unlock attempt destroys the key whether or not it
  fits. Because **every required key is placed in the first room**, burning the
  wrong key on door 1 can silently make the exit unreachable rooms later.

![A hard-tier vault map](assets/figures/vault-map.png#only-light)
![A hard-tier vault map](assets/figures/vault-map-dark.png#only-dark)

### Difficulty tiers

Tiers change *what must be learned*, not how far you walk. Across 540 generated
worlds, median optimal length is 21–22 steps on every tier:

| Tier | Key mapping | Keys consumed | Cracked floor | Step slack | Role |
| --- | --- | --- | --- | --- | --- |
| `easy` | identity (`red→red`) | no | none | `2.5×` | **Negative control.** Pretrained prior is right; nothing is irreversible |
| `medium` | derangement | yes | none | `3.0×` | Resource reasoning under a hidden mapping |
| `hard` | derangement | yes | yes | `4.0×` | Resource reasoning + irreversible hazard tied to the hidden rule |

---

## The two contracts

A world-model benchmark is only as honest as its isolation and accounting. Both
are enforced by code and tests rather than convention.

### 1. Isolation: the world model may never touch the world

A `WorldModel` exposes `predict(belief, action) -> Prediction`. It holds no
reference to `Vault` or `World`, and everything it knows arrives through
`Observation` objects the agent actually received.

`tests/test_world_model.py` enforces this mechanically by parsing the Python
AST of every file under `src/wmp/world_model/` and failing if any module
imports `Vault`, `VaultState`, `World`, `transition`, `Environment`, or
`initial_state`.

The sole sanctioned exception is `src/wmp/world_model/oracle.py`, which wraps
the true rules to measure the **planning ceiling**. Separating the oracle
ceiling from a learned model distinguishes two failures that look identical in
success rate: *"our model is too inaccurate to plan with"* vs. *"the planner
itself cannot solve this tier even with a perfect model"*. Oracle rows are
labelled explicitly and excluded from all headline claims.

### 2. Accounting: nothing accounts for its own cost

Every LLM call and token goes through one shared `CallLedger`
(`src/wmp/ledger.py`), charged by the backend (`HFBackend` or `MockBackend`) as
a side effect of `generate()`. Agents never touch the ledger. Charges are
tagged by stage — `world_model`, `policy`, `value`, `revision` — and both
**calls** (latency) and **tokens** (cost) are recorded.

---

## Why the world model is factored

In Phase 0b, every monolithic LLM world model (1.5B, 7B, and 14B, across
`grid`, `relational`, and `coords` prompt styles) lost to a dozen hard-coded
if-statements (`NaiveWorldModel`, 0.820 exact match). The error was not the
hidden rules — it was coordinate arithmetic.

`FactoredWorldModel` (`src/wmp/world_model/factored.py`) splits every
transition into two parts:

1. **Derived in code:** where a move lands, whether a wall (`#`) or locked door
   blocks it, and how `take` / `drop` update the inventory. None of this is
   hidden; it is a deterministic function of the agent's local view.
2. **Predicted by a `RulePredictor`:** only the two genuinely hidden questions:
   - `UnlockQuery(key_colour, door_colour)` → `UnlockAnswer(fits, key_lost, confidence)`
   - `FloorQuery(load)` → `FloorAnswer(holds, confidence)`

This turns the LLM's job into a small binary JSON question, cuts LLM calls on
the probe from 377 to 97, and lets `Qwen2.5-7B-Instruct` beat both the prior
and 14B. The limitation is stated plainly on the [results page](results.md):
the derivable half is hand-written for `vault`, so the benchmark measures
*planning against a model whose hidden rules are learned*, not end-to-end
dynamics learning from raw text.

---

## Receding-horizon planning

`PlannerAgent` (`src/wmp/agents/planner.py`) expands a beam of width `beam`
(default 5) over `horizon` imagined steps (default 4) through its `WorldModel`,
executes **only the first action** of the highest-scoring sequence, and
re-plans from the real observation on the next turn.

Four details of the planner do real work:

- **BFS distance over the agent's own `MapMemory`** — never straight-line
  distance and never the true layout.
- **Root-fixed goal with hysteresis (`choose_goal`)** — picking one target tile
  at the root of the search (and holding it unless a rival beats it by
  `GOAL_SWITCH_MARGIN = 6.0`) prevents frontier drift and two-target
  oscillation.
- **Potential-based shaping with discounting (`GAMMA = 0.9`)** — each imagined
  step is scored by the *change* in state value plus terminal bonuses
  (`W_ESCAPE = 100.0`, `W_COLLAPSE = -120.0 * max(confidence, 0.25)`), so
  reaching the same state sooner scores higher and drop-then-take loops cannot
  be farmed.
- **Bounded opening-move diversity (`_prune`)** — half the beam is reserved for
  distinct opening actions so one attractive move cannot crowd out alternatives
  whose first step looks bad on its own (such as dropping keys before crossing
  cracked floor).

---

## Cross-episode rule memory

`RuleMemory` and `MemoryRules` (`src/wmp/world_model/memory.py`) close the
0.865 → 0.984 unlock gap from experience rather than a prompt handout:

- **Records every informative transition**, not only surprises (surprises are
  counted separately as the learning signal).
- **Exploits bijection structure:** once `red` is seen opening `yellow`,
  `RuleMemory.unlock_verdict` knows both that `red` opens no other door and
  that no other key opens `yellow`.
- **Short-circuits the fallback predictor:** settled questions are answered
  directly at `confidence = 1.0` without spending an LLM call; genuinely open
  questions are deferred to the fallback (`LLMRules` or `PriorRules`) with
  `memory.as_rules()` injected as prose context.
