# 03 · Planning in imagination

In this tutorial you will run `PlannerAgent` on the same `medium`-tier vault
twice — once with `PriorRules` (red opens red) and once with
`oracle_world_model` (the true derangement) — keeping navigation, beam width,
and horizon identical.

## Run both models on one `medium` vault

```python
from wmp.agents.planner import PlannerAgent
from wmp.envs import Vault, generate, make_family
from wmp.runner import run_episode
from wmp.world_model.factored import FactoredWorldModel
from wmp.world_model.oracle import oracle_world_model
from wmp.world_model.rules import PriorRules

med_family = make_family("medium-default", "medium")
med = generate(seed=2, tier="medium", family=med_family)

for label, model in [
    ("prior", FactoredWorldModel(PriorRules())),
    ("oracle", oracle_world_model(med)),
]:
    agent = PlannerAgent(model, beam=5, horizon=4)
    res = run_episode(Vault(med), agent, med)
    print(
        f"{label:7} outcome={res.outcome:12} steps={res.steps:2d}/{med.max_steps}"
        f"  keys_wasted={res.keys_wasted}  expansions={res.agent_stats['expansions']}"
    )
```

Output:

```text
prior   outcome=out_of_steps steps=60/60  keys_wasted=1  expansions=5274
oracle  outcome=escaped      steps=25/60  keys_wasted=0  expansions=2238
```

## What happened inside the beam

Both runs used the exact same `PlannerAgent(beam=5, horizon=4)`:

1. At each turn, `choose_goal()` picked one reachable target tile over the
   agent's `MapMemory` (holding the previous target unless a rival beat it by
   `GOAL_SWITCH_MARGIN = 6.0`).
2. `plan()` expanded up to 4 imagined steps through `model.predict_batch()`,
   scoring each step by potential-based value differences discounted by
   `GAMMA = 0.9` plus terminal bonuses (`W_ESCAPE = 100.0`,
   `W_COLLAPSE = -120.0 * max(confidence, 0.25)`).
3. Only the **first action** of the best imagined sequence was executed; the
   rest of the plan was discarded and rebuilt after observing reality.

With `PriorRules`, the planner imagines that the matching-colour key will open
the door, burns a key on the wrong lock (`keys_wasted = 1`), and times out
after 60 steps and 5,274 imagined expansions. With `oracle_world_model`, the
identical planner wastes zero keys and escapes in 25 steps (optimal is 20–22)
with 2,238 expansions.

Across all 12 `medium` validation worlds, this exact contrast holds at **1.00
vs. 0.00** (see [Results](../results.md#phase-4-planner-validation-by-tier)).
