# Adding a Rule Predictor

Because `FactoredWorldModel` handles all observable bookkeeping in code, adding
a new learned or heuristic dynamics model means implementing just one class:
`RulePredictor` in `src/wmp/world_model/rules.py`.

---

## The interface

```python
from typing import Sequence
from wmp.world_model.base import Belief
from wmp.world_model.rules import (
    FloorAnswer,
    FloorQuery,
    RulePredictor,
    UnlockAnswer,
    UnlockQuery,
)


class RulePredictor:
    name: str = "base"

    def answer(
        self, items: Sequence[tuple[Belief, UnlockQuery | FloorQuery]]
    ) -> list[UnlockAnswer | FloorAnswer]:
        ...
```

`FactoredWorldModel.predict_batch()` collects every hidden question across a
whole beam expansion and passes them to `answer()` in a single batch. Returning
answers in the exact input order is the only contract on the return value.

- For `UnlockQuery(key_colour, door_colour)`, return
  `UnlockAnswer(fits: bool, key_lost: bool, confidence: float = 1.0)`.
- For `FloorQuery(load)`, return
  `FloorAnswer(holds: bool, confidence: float = 1.0)`.

Set `confidence = 0.0` when an underlying model returns an unparseable reply so
the planner discounts the branch and the probe counts it under `unparseable`
rather than conflating formatting failures with dynamics accuracy.

---

## Example: a calibrated noisy predictor for offline sweeps

A useful tool for testing planner sensitivity without a GPU is a predictor that
answers with a target accuracy `p` (e.g., to measure how planner success scales
from 0.50 to 1.00 accuracy):

```python
import random
from wmp.world_model.factored import FactoredWorldModel
from wmp.world_model.rules import (
    FloorAnswer,
    FloorQuery,
    RulePredictor,
    UnlockAnswer,
    UnlockQuery,
)


class ConservativeRules(RulePredictor):
    """Assumes keys do not fit and cracked floor collapses at load >= 2."""

    name = "conservative"

    def answer(self, items):
        out = []
        for _, query in items:
            if isinstance(query, UnlockQuery):
                out.append(UnlockAnswer(fits=False, key_lost=True, confidence=0.5))
            else:
                out.append(FloorAnswer(holds=query.load < 2, confidence=0.8))
        return out


model = FactoredWorldModel(ConservativeRules())
```

---

## Two contracts your module must pass

1. **Isolation (`tests/test_world_model.py`).** If you place your predictor in
   `src/wmp/world_model/`, it must **not** import `Vault`, `VaultState`,
   `World`, `transition`, `Environment`, or `initial_state`. Run `pytest` to
   verify the AST check passes.
2. **Compute accounting (`CallLedger`).** If your predictor calls an LLM, go
   through an `LLMBackend` with `stage=WORLD_MODEL` so every call and token is
   billed to the shared ledger automatically. Never self-report token counts.
