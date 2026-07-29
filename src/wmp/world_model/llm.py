"""The learned dynamics model: an LLM asked to predict one transition.

This is the component the project is named after. It holds a backend and a
prompt, and it holds **no environment** — the isolation contract in ROADMAP.md
is enforced structurally here, by there being nothing to leak.

`predict_batch` is the important entry point rather than a convenience. A
planner expanding a beam of 8 over a horizon of 5 has up to 8 imagined
transitions it needs simultaneously, and issuing them one at a time turns a
single batched forward pass into eight sequential ones. On an A40 that is most
of the planner's wall clock, and a planner that is slow for implementation
reasons would be indistinguishable in the results from one that is slow because
planning is expensive.
"""

from __future__ import annotations

from typing import Sequence

from ..backends.base import LLMBackend
from ..envs.base import Action
from ..ledger import WORLD_MODEL
from .base import Belief, Prediction, WorldModel
from .prompts import SYSTEM, SYSTEM_REASONING, build_prompt, parse_prediction


class LLMWorldModel(WorldModel):
    """Predicts transitions by asking a language model for structured output."""

    def __init__(
        self,
        backend: LLMBackend,
        *,
        max_tokens: int = 128,
        temperature: float = 0.0,
        view_style: str = "grid",
        reasoning: bool = False,
        name: str | None = None,
    ):
        self.backend = backend
        self.max_tokens = max_tokens
        self.view_style = view_style
        self.reasoning = reasoning
        # Greedy by default: the planner needs the model's modal belief about
        # the world, and sampling would make the same imagined branch score
        # differently on re-expansion, turning search noise into apparent
        # planning behaviour.
        self.temperature = temperature
        suffix = f"{view_style}+cot" if reasoning else view_style
        self.name = name or f"llm:{backend.name}:{suffix}"
        self.unparseable = 0

    def predict(self, belief: Belief, action: Action) -> Prediction:
        return self.predict_batch([(belief, action)])[0]

    def predict_batch(self, items: Sequence[tuple[Belief, Action]]) -> list[Prediction]:
        if not items:
            return []
        prompts = [build_prompt(b, a, view_style=self.view_style) for b, a in items]
        completions = self.backend.generate(
            prompts,
            system=SYSTEM_REASONING if self.reasoning else SYSTEM,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            stage=WORLD_MODEL,
        )

        out: list[Prediction] = []
        for (belief, action), completion in zip(items, completions):
            guess = parse_prediction(completion.text, belief, action)
            if guess is None:
                self.unparseable += 1
                # A planner cannot hold a hole, so an unreadable reply becomes
                # an explicit no-op at zero confidence rather than a crash or a
                # silent retry. Zero confidence is what lets the planner
                # discount the branch instead of trusting a fabricated one, and
                # the count above keeps the failure visible in the results.
                guess = Prediction(
                    position=belief.observation.position,
                    inventory=belief.observation.inventory,
                    event="nothing",
                    done=False,
                    confidence=0.0,
                    raw=completion.text.strip(),
                )
            out.append(guess)
        return out
