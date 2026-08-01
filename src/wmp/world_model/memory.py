"""Learning the hidden rules by being wrong about them.

Phase 0b measured exactly what this has to achieve. Cold, the factored model
predicts unlocks at the pretrained prior's level (0.40) because it assumes red
opens red; told the mapping outright it reaches 0.93–1.00, taking overall
prediction accuracy from 0.865 to 0.984. Everything here exists to close that
gap from experience rather than from a handout.

Two design points are worth stating because the obvious alternatives are worse.

**Facts are recorded on every informative transition, not only on surprises.**
The roadmap frames this as surprise-driven revision, and the *metric* is the
surprise rate — but gating the write on a mismatch would throw away a confirmed
observation just because the model happened to expect it, and the second time
the agent meets that door it would have to rediscover it. Surprises are counted
separately, as the learning signal; facts are kept whenever they are seen.

**Learned facts short-circuit the model rather than being fed to it as text.**
A remembered `purple key -> yellow door` is a certainty the agent paid for with
a real attempt, so `MemoryRules` answers from it directly and only falls back to
the LLM for genuinely open questions. Passing it as prompt context instead would
leave a 7B model free to disagree with something the agent watched happen, and
would spend a GPU call re-deriving a lookup.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

from ..envs.base import Action, Observation
from .base import COLLAPSED_EVENT, UNLOCK_FAILED, UNLOCK_SUCCESS, Belief
from .rules import (
    FloorAnswer,
    FloorQuery,
    RulePredictor,
    UnlockAnswer,
    UnlockQuery,
)


@dataclass
class RuleMemory:
    """What the agent has established about this family's hidden rules.

    Lives across episodes, because the mapping does. This is the object that
    makes the learning curve within a family a real effect rather than a
    restatement of the prior.
    """

    opens: dict[str, str] = field(default_factory=dict)
    does_not_open: set[tuple[str, str]] = field(default_factory=set)
    keys_consumed: bool | None = None
    heaviest_safe_load: int | None = None
    lightest_fatal_load: int | None = None
    surprises: int = 0
    observations: int = 0

    # --- recording -------------------------------------------------------
    def record_unlock(self, key_colour: str, door_colour: str, opened: bool, key_lost: bool):
        self.observations += 1
        if opened:
            # The mapping is a bijection, so one positive fact settles a whole
            # row and column of the table. `unlock_verdict` draws both
            # conclusions from this single entry rather than storing them.
            self.opens[key_colour] = door_colour
            self.does_not_open.discard((key_colour, door_colour))
        else:
            self.does_not_open.add((key_colour, door_colour))
        if key_lost:
            self.keys_consumed = True
        elif self.keys_consumed is None:
            self.keys_consumed = False

    def record_floor(self, load: int, held: bool) -> None:
        self.observations += 1
        if held:
            if self.heaviest_safe_load is None or load > self.heaviest_safe_load:
                self.heaviest_safe_load = load
        else:
            if self.lightest_fatal_load is None or load < self.lightest_fatal_load:
                self.lightest_fatal_load = load

    # --- recall ----------------------------------------------------------
    def unlock_verdict(self, key_colour: str, door_colour: str) -> bool | None:
        """True/False if known, None if still open."""
        known = self.opens.get(key_colour)
        if known is not None:
            return known == door_colour
        if (key_colour, door_colour) in self.does_not_open:
            return False
        # A door already claimed by another key cannot also be opened by this one.
        if door_colour in self.opens.values():
            return False
        return None

    def floor_verdict(self, load: int) -> bool | None:
        if self.lightest_fatal_load is not None and load >= self.lightest_fatal_load:
            return False
        if self.heaviest_safe_load is not None and load <= self.heaviest_safe_load:
            return True
        return None

    def as_rules(self) -> tuple[str, ...]:
        """The memory in words, for prompting the fallback model."""
        lines = [f"the {k} key opens {v} doors" for k, v in sorted(self.opens.items())]
        lines += [
            f"the {k} key does NOT open {d} doors"
            for k, d in sorted(self.does_not_open)
            if k not in self.opens
        ]
        if self.keys_consumed is True:
            lines.append("an unlock attempt destroys the key, whether or not it fitted")
        elif self.keys_consumed is False:
            lines.append("keys are not used up by unlocking")
        if self.lightest_fatal_load is not None:
            lines.append(
                f"cracked floor collapsed while carrying {self.lightest_fatal_load} keys"
            )
        if self.heaviest_safe_load is not None:
            lines.append(f"cracked floor held while carrying {self.heaviest_safe_load} keys")
        return tuple(lines)


class MemoryRules(RulePredictor):
    """Answers from memory where it can, and defers to another predictor where
    it cannot."""

    def __init__(self, memory: RuleMemory, fallback: RulePredictor):
        self.memory = memory
        self.fallback = fallback
        self.name = f"memory+{fallback.name}"
        self.answered_from_memory = 0
        self.deferred = 0

    def answer(self, items: Sequence[tuple[Belief, UnlockQuery | FloorQuery]]):
        out: list[UnlockAnswer | FloorAnswer | None] = [None] * len(items)
        deferred: list[tuple[int, Belief, UnlockQuery | FloorQuery]] = []

        for i, (belief, query) in enumerate(items):
            if isinstance(query, UnlockQuery):
                verdict = self.memory.unlock_verdict(query.key_colour, query.door_colour)
                if verdict is not None:
                    out[i] = UnlockAnswer(
                        fits=verdict,
                        key_lost=bool(self.memory.keys_consumed),
                        confidence=1.0,
                    )
            else:
                verdict = self.memory.floor_verdict(query.load)
                if verdict is not None:
                    out[i] = FloorAnswer(holds=verdict, confidence=1.0)

            if out[i] is None:
                deferred.append((i, belief, query))
            else:
                self.answered_from_memory += 1

        if deferred:
            self.deferred += len(deferred)
            # The fallback still gets the memory as prose, so a partially-solved
            # mapping can narrow the guesses it has left to make.
            enriched = [
                (_with_rules(belief, self.memory.as_rules()), query)
                for _, belief, query in deferred
            ]
            for (i, _, _), answer in zip(deferred, self.fallback.answer(enriched)):
                out[i] = answer

        return [a for a in out if a is not None]


def _with_rules(belief: Belief, rules: tuple[str, ...]) -> Belief:
    from dataclasses import replace

    return replace(belief, rules=rules)


def learn_from(
    memory: RuleMemory,
    action: Action,
    before: Observation,
    after: Observation,
    event: str,
) -> None:
    """Fold one real transition into the memory, using only visible facts.

    Everything read here is on the agent's screen: whether the door opened,
    whether the inventory shrank, how many keys were carried onto the cracked
    tile. Nothing consults the world.
    """
    if event in (UNLOCK_SUCCESS, UNLOCK_FAILED):
        door_colour = _door_colour_toward(before, action.direction)
        if door_colour is not None and action.colour is not None:
            memory.record_unlock(
                key_colour=action.colour,
                door_colour=door_colour,
                opened=event == UNLOCK_SUCCESS,
                key_lost=len(after.inventory) < len(before.inventory),
            )
    elif event == COLLAPSED_EVENT:
        memory.record_floor(load=len(before.inventory), held=False)
    elif _stepped_onto_cracked(before, action, after):
        memory.record_floor(load=len(before.inventory), held=True)


def _door_colour_toward(observation: Observation, direction: str) -> str | None:
    from ..envs.base import COLOUR_GLYPH, DELTA

    view = observation.view
    centre = len(view) // 2
    dr, dc = DELTA[direction]
    glyph = view[centre + dr][centre + dc]
    if not glyph.isupper():
        return None
    return next((c for c, g in COLOUR_GLYPH.items() if g == glyph.lower()), None)


def _stepped_onto_cracked(before: Observation, action: Action, after: Observation) -> bool:
    from ..envs.base import DELTA, MOVE

    if action.verb != MOVE or after.position == before.position:
        return False
    view = before.view
    centre = len(view) // 2
    dr, dc = DELTA[action.direction]
    return view[centre + dr][centre + dc] == "~"
