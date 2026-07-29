"""Predictors for the two things about this world that cannot be derived.

Everything else a transition does — where you end up, what a wall blocks, what
leaves your inventory — follows deterministically from the observation and the
agent's own map. Exactly two questions do not:

    1. Does *this* key open *that* door, and is it destroyed by the attempt?
    2. Does cracked floor hold while I am carrying *this many* keys?

These are the hidden rules. They contradict the obvious prior, they are constant
within a world family, and they can only be learned by trying. Isolating them
behind this interface is what lets the learned component be exactly the part
that has to be learned — and it turns the model's job from "predict the whole
next state" into a binary question, which the Phase 0b probe showed is a much
better fit for what these models can actually do.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Sequence

from ..backends.base import LLMBackend
from ..ledger import WORLD_MODEL
from .base import Belief


@dataclass(frozen=True)
class UnlockAnswer:
    """What the model thinks an unlock attempt does."""

    fits: bool
    key_lost: bool
    confidence: float = 1.0


@dataclass(frozen=True)
class FloorAnswer:
    """What the model thinks cracked floor does under a given load."""

    holds: bool
    confidence: float = 1.0


@dataclass(frozen=True)
class UnlockQuery:
    key_colour: str
    door_colour: str


@dataclass(frozen=True)
class FloorQuery:
    load: int


class RulePredictor(ABC):
    """Answers the two hidden questions, however it likes."""

    name: str = "base"

    @abstractmethod
    def answer(
        self, items: Sequence[tuple[Belief, UnlockQuery | FloorQuery]]
    ) -> list[UnlockAnswer | FloorAnswer]:
        """Answer a batch of questions, in order."""


class PriorRules(RulePredictor):
    """The pretrained prior, hard-coded: red opens red, keys last, floors hold.

    Wrong on every count outside the `easy` tier, which is the point — it is the
    behaviour a learned predictor has to improve on, and the reason a reactive
    agent walks onto cracked floor with its pockets full.
    """

    name = "prior"

    def answer(self, items):
        out: list[UnlockAnswer | FloorAnswer] = []
        for _, query in items:
            if isinstance(query, UnlockQuery):
                out.append(
                    UnlockAnswer(fits=query.key_colour == query.door_colour, key_lost=False)
                )
            else:
                out.append(FloorAnswer(holds=True))
        return out


UNLOCK_SYSTEM = """You are modelling the mechanics of a vault. \
Answer only the question asked, as a single JSON object."""

UNLOCK_TEMPLATE = """\
In this vault, keys and doors are both coloured, but a key's colour does not \
necessarily tell you which door it opens. You are about to try a {key} key on a \
{door} door.

{evidence}
Answer with JSON: {{"fits": true|false, "key_lost": true|false, "confidence": 0.0-1.0}}
"fits" is whether the door will open. "key_lost" is whether the key is used up \
by the attempt. "confidence" is how sure you are."""

FLOOR_TEMPLATE = """\
In this vault, some floor tiles are cracked. You are about to step onto one \
while carrying {load} key(s).

{evidence}
Answer with JSON: {{"holds": true|false, "confidence": 0.0-1.0}}
"holds" is whether the floor supports you. If it does not, you fall and the \
episode ends."""

NO_EVIDENCE = "You have not tried this before, so you must guess from what you know."


class LLMRules(RulePredictor):
    """Asks a language model the two hidden questions.

    The prompt carries whatever the agent has learned so far and nothing else.
    Note what it does *not* contain: any statement of the actual mapping or load
    limit. Those are what the agent is supposed to discover, and a prompt that
    named them would make this a reading task.
    """

    def __init__(self, backend: LLMBackend, *, max_tokens: int = 64, temperature: float = 0.0):
        self.backend = backend
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.name = f"llm-rules:{backend.name}"
        self.unparseable = 0

    def answer(self, items):
        if not items:
            return []
        prompts = [self._prompt(belief, query) for belief, query in items]
        completions = self.backend.generate(
            prompts,
            system=UNLOCK_SYSTEM,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            stage=WORLD_MODEL,
        )

        out: list[UnlockAnswer | FloorAnswer] = []
        for (_, query), completion in zip(items, completions):
            blob = _best_object(completion.text)
            if blob is None:
                self.unparseable += 1
                # Fall back to the prior rather than crashing, but at zero
                # confidence so a planner discounts the branch instead of
                # trusting a guess it did not really make.
                out.append(
                    UnlockAnswer(query.key_colour == query.door_colour, False, 0.0)
                    if isinstance(query, UnlockQuery)
                    else FloorAnswer(True, 0.0)
                )
                continue
            confidence = _as_float(blob.get("confidence"), default=0.5)
            if isinstance(query, UnlockQuery):
                out.append(
                    UnlockAnswer(
                        fits=_as_bool(blob.get("fits"), query.key_colour == query.door_colour),
                        key_lost=_as_bool(blob.get("key_lost"), False),
                        confidence=confidence,
                    )
                )
            else:
                out.append(
                    FloorAnswer(holds=_as_bool(blob.get("holds"), True), confidence=confidence)
                )
        return out

    def _prompt(self, belief: Belief, query: UnlockQuery | FloorQuery) -> str:
        evidence = (
            "What you have learned in this vault so far:\n"
            + "\n".join(f"  - {r}" for r in belief.rules)
            + "\n"
            if belief.rules
            else NO_EVIDENCE + "\n"
        )
        if isinstance(query, UnlockQuery):
            return UNLOCK_TEMPLATE.format(
                key=query.key_colour, door=query.door_colour, evidence=evidence
            )
        return FLOOR_TEMPLATE.format(load=query.load, evidence=evidence)


def _as_bool(value, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in ("true", "yes"):
            return True
        if lowered in ("false", "no"):
            return False
    return default


def _as_float(value, default: float) -> float:
    try:
        return max(0.0, min(1.0, float(value)))
    except (TypeError, ValueError):
        return default


def _best_object(text: str) -> dict | None:
    from .prompts import _best_json_object

    return _best_json_object(text)
