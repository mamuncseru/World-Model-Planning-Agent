# 04 · Learning rules from experience

Phase 0b showed that a cold factored `Qwen2.5-7B` sits at prior level on
unlocks (0.40) and jumps to 0.93 when told the mapping — a **0.865 → 0.984**
overall gain. `RuleMemory` and `MemoryRules` (`src/wmp/world_model/memory.py`)
are built to close that gap from real observations across episodes in the same
world family.

## Record observations and query `MemoryRules`

`MemoryRules` wraps any fallback `RulePredictor` (`PriorRules` on CPU here, or
`LLMRules` on GPU). When a question is settled by memory, it answers directly
at `confidence = 1.0` without calling the fallback; when a question is still
open, it defers to the fallback and injects `memory.as_rules()` as prompt
context.

```python
from wmp.envs import Vault, generate, make_family
from wmp.world_model.base import Belief
from wmp.world_model.factored import FactoredWorldModel
from wmp.world_model.memory import MemoryRules, RuleMemory
from wmp.world_model.rules import PriorRules, UnlockQuery

med_family = make_family("medium-default", "medium")
med = generate(seed=2, tier="medium", family=med_family)

memory = RuleMemory()
rules = MemoryRules(memory, fallback=PriorRules())
model = FactoredWorldModel(rules)

# Before any experience, MemoryRules defers to PriorRules (red -> red)
belief = Belief(observation=Vault(med).reset())
print("cold red->red verdict:", rules.answer([(belief, UnlockQuery("red", "red"))])[0])

# Record real unlock and cracked-floor observations
memory.record_unlock("red", "red", opened=False, key_lost=True)
memory.record_unlock("red", "yellow", opened=True, key_lost=True)
memory.record_floor(load=1, held=True)
memory.record_floor(load=2, held=False)

print("memory rules:", memory.as_rules())
print("red->red now:   ", rules.answer([(belief, UnlockQuery("red", "red"))])[0])
print("red->yellow now:", rules.answer([(belief, UnlockQuery("red", "yellow"))])[0])
print("blue->yellow:   ", rules.answer([(belief, UnlockQuery("blue", "yellow"))])[0])
print(f"answered_from_memory={rules.answered_from_memory}  deferred={rules.deferred}")
```

Output:

```text
cold red->red verdict: UnlockAnswer(fits=True, key_lost=False, confidence=1.0)
memory rules: ('the red key opens yellow doors', 'an unlock attempt destroys the key, whether or not it fitted', 'cracked floor collapsed while carrying 2 keys', 'cracked floor held while carrying 1 keys')
red->red now:    UnlockAnswer(fits=False, key_lost=True, confidence=1.0)
red->yellow now: UnlockAnswer(fits=True, key_lost=True, confidence=1.0)
blue->yellow:    UnlockAnswer(fits=False, key_lost=True, confidence=1.0)
answered_from_memory=3  deferred=1
```

## Two design details visible in the output

1. **Bijection inference.** Recording `red -> yellow` settled `blue -> yellow`
   as `fits = False` automatically without ever trying the blue key on a yellow
   door, because the key→door mapping is a bijection.
2. **Zero wasted fallback calls on settled facts.** Out of the four queries
   above, only the initial cold query was deferred to the fallback
   (`deferred = 1`); the three post-observation queries were answered straight
   from memory (`answered_from_memory = 3`). On a GPU run with `LLMRules`,
   every settled fact also saves an LLM call in `CallLedger`.

In an episode loop, `learn_from(memory, action, before, after, event)` reads
only the visible `before` and `after` observations (never the `World`) and
calls `record_unlock` or `record_floor` automatically.
