# 01 · Meet the vault domain

In this tutorial you will generate a `hard`-tier `vault` world, inspect its
hidden rules, replay the exact shortest solution, and compare it against a
random agent through the shared episode runner.

## Generate and inspect a `hard` world

Every world belongs to a `Family` that fixes the hidden key→door mapping,
`keys_consumed`, and `load_limit`. On `medium` and `hard`, `make_family()`
draws a **derangement** (no colour opens its own colour):

```python
from wmp.agents.simple import RandomAgent, ScriptedAgent
from wmp.envs import Vault, generate, make_family
from wmp.envs.generator import shortest_solution
from wmp.envs.vault import initial_state
from wmp.runner import run_episode

family = make_family("demo", "hard")
world = generate(seed=0, tier="hard", family=family)
state = initial_state(world)
for r in range(world.height):
    print("".join(state.glyph((r, c)) for c in range(world.width)))

print(f"\nid={world.id}  optimal={world.optimal_steps}  max_steps={world.max_steps}")
print(f"hidden key->door: {world.key_to_door}")
print(f"keys_consumed={world.keys_consumed}  load_limit={world.load_limit}")
```

Output:

```text
################
#r..gB..~.R....#
#...b#..~.#....#
#...y#..~.#...E#
################

id=demo/hard/0  optimal=21  max_steps=84
hidden key->door: {'red': 'blue', 'green': 'red', 'blue': 'green', 'yellow': 'purple', 'purple': 'yellow'}
keys_consumed=True  load_limit=2
```

Notice the geometry:

- Lowercase letters (`r`, `g`, `b`, `y`) are keys, all sitting in the first
  room.
- Uppercase letters (`B`, `R`) are locked doors. Here, `red` opens `blue`
  (`B`) and `green` opens `red` (`R`).
- `~` is the vertical strip of cracked floor separating room 2 from the final
  door `R`. With `load_limit = 2`, stepping onto `~` while carrying 2 or more
  keys ends the episode immediately.
- `E` is the exit. `max_steps` is set to `4.0 × optimal_steps = 84` on `hard`.

## Replay the exact solver vs. a random floor

```python
plan = shortest_solution(world)
opt = run_episode(Vault(world), ScriptedAgent(plan, name="optimal"), world)
rnd = run_episode(Vault(world), RandomAgent(seed=0), world)

print(f"optimal: outcome={opt.outcome}  steps={opt.steps}  keys_wasted={opt.keys_wasted}")
print(f"random:  outcome={rnd.outcome}  steps={rnd.steps}  keys_wasted={rnd.keys_wasted}")
```

Output:

```text
optimal: outcome=escaped  steps=21  keys_wasted=0
random:  outcome=out_of_steps  steps=84  keys_wasted=1
```

`shortest_solution` is computed by the generator and replayed through the real
`Vault` environment, guaranteeing that every generated world is solvable and
that `optimal_steps` is exact. `RandomAgent` only chooses from
`agent_actions(observation)` (never peeking at the environment's hidden
`legal_actions`), wastes a key on a wrong door, and runs out of steps.
