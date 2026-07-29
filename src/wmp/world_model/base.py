"""What a world model is, and how a prediction is scored.

A world model answers one question: *if I take this action from what I currently
believe, what happens?* It never sees `VaultState`, never imports `Vault`, and
is constructed without an environment. Everything it knows arrives through
`Belief`, which is assembled only from observations the agent actually received.

Predictions are **structured, not prose**. A prediction that cannot be compared
to reality mechanically cannot be scored, cannot be detectably wrong, and
therefore cannot trigger a model update — the surprise-driven learning in Phase
5 exists only because `score()` below can say precisely which field missed.

The event vocabulary is closed and small on purpose. Asking a model to predict
the environment's exact wording would score paraphrase as error; asking it for a
free-text summary would need an LLM judge in the scoring loop, which is a second
source of noise sitting between the claim and the number.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field, replace
from typing import Sequence

from ..envs.base import (
    COLLAPSED,
    DELTA,
    DROP,
    ESCAPED,
    MOVE,
    RUNNING,
    TAKE,
    UNLOCK,
    Action,
    Observation,
)

# --- the closed vocabulary of things that can happen -------------------------

MOVED = "moved"
BLOCKED_WALL = "blocked_wall"
BLOCKED_DOOR = "blocked_door"
TOOK_KEY = "took_key"
DROPPED_KEY = "dropped_key"
UNLOCK_SUCCESS = "unlock_success"
UNLOCK_FAILED = "unlock_failed"
COLLAPSED_EVENT = "collapsed"
ESCAPED_EVENT = "escaped"
NOTHING = "nothing"

EVENTS: tuple[str, ...] = (
    MOVED,
    BLOCKED_WALL,
    BLOCKED_DOOR,
    TOOK_KEY,
    DROPPED_KEY,
    UNLOCK_SUCCESS,
    UNLOCK_FAILED,
    COLLAPSED_EVENT,
    ESCAPED_EVENT,
    NOTHING,
)


@dataclass(frozen=True)
class Belief:
    """Everything the agent legitimately knows, and the only input to a model.

    `rules` is the learned rule memory — natural-language statements the agent
    has induced from surprises ("the purple key opened the yellow door"). It
    starts empty. Phase 5 fills it, and the measurable claim is that prediction
    accuracy rises as it does.
    """

    observation: Observation
    rules: tuple[str, ...] = ()
    history: tuple[str, ...] = ()

    @property
    def position(self) -> tuple[int, int]:
        return self.observation.position

    @property
    def inventory(self) -> tuple[str, ...]:
        return self.observation.inventory

    def remember(self, rule: str) -> "Belief":
        if rule in self.rules:
            return self
        return replace(self, rules=self.rules + (rule,))


@dataclass(frozen=True)
class Prediction:
    """A world model's guess at the consequence of one action.

    `confidence` is carried so the planner can discount branches the model is
    unsure about rather than treating every imagined transition as fact. A
    planner that trusts a 30%-confident prediction as much as a certain one is
    not doing model-based reasoning, it is doing wishful thinking.
    """

    position: tuple[int, int]
    inventory: tuple[str, ...]
    event: str
    done: bool
    confidence: float = 1.0
    raw: str = ""

    def __post_init__(self) -> None:
        if self.event not in EVENTS:
            raise ValueError(f"unknown event {self.event!r}; expected one of {EVENTS}")

    @property
    def fatal(self) -> bool:
        """Did the model expect this action to end the episode badly?"""
        return self.event == COLLAPSED_EVENT

    def to_dict(self) -> dict:
        return {
            "position": list(self.position),
            "inventory": list(self.inventory),
            "event": self.event,
            "done": self.done,
            "confidence": self.confidence,
        }


class WorldModel(ABC):
    """Predicts the consequence of an action from a belief.

    Implementations must not accept, store, or import an `Environment`. The one
    deliberate exception is `OracleWorldModel`, which wraps the real dynamics to
    measure the planning ceiling and is excluded from headline numbers.
    """

    name: str = "base"

    @abstractmethod
    def predict(self, belief: Belief, action: Action) -> Prediction:
        """Imagine one transition."""

    def predict_batch(
        self, items: Sequence[tuple[Belief, Action]]
    ) -> list[Prediction]:
        """Imagine many transitions at once.

        The default is a loop, which is correct but leaves a GPU mostly idle.
        Backed implementations override it so a planner can hand over a whole
        beam in one call — the difference between a planner that is expensive
        and one that is unusable.
        """
        return [self.predict(b, a) for b, a in items]


# --- ground truth and scoring ------------------------------------------------


def event_of(before, action: Action, after, info: dict) -> str:
    """Label what actually happened, from the two real states around an action.

    Scoring-side only: it reads full states, which is fine because the scorer is
    not the thing under test. Derived structurally rather than by matching the
    environment's message strings, so rewording a message cannot silently change
    what the benchmark measures.
    """
    if after.outcome == ESCAPED:
        return ESCAPED_EVENT
    if after.outcome == COLLAPSED:
        return COLLAPSED_EVENT

    if action.verb == MOVE:
        if after.pos != before.pos:
            return MOVED
        dr, dc = DELTA[action.direction]
        target = (before.pos[0] + dr, before.pos[1] + dc)
        if target in before.world.doors and target not in before.opened:
            return BLOCKED_DOOR
        return BLOCKED_WALL

    if action.verb == TAKE:
        return TOOK_KEY if len(after.inventory) > len(before.inventory) else NOTHING

    if action.verb == DROP:
        return DROPPED_KEY if len(after.inventory) < len(before.inventory) else NOTHING

    if action.verb == UNLOCK:
        if "unlock_fit" not in info:
            return NOTHING  # no door there, or no such key held
        return UNLOCK_SUCCESS if info["unlock_fit"] else UNLOCK_FAILED

    return NOTHING  # pragma: no cover - Action rejects unknown verbs


@dataclass
class Score:
    """Field-level accuracy over a set of predictions.

    Reported per field rather than as one number because the fields fail for
    different reasons and only some of them matter to a planner. Getting
    `position` wrong means the model cannot navigate; getting `event` wrong on
    an unlock means it has not learned the key mapping; getting `done` wrong
    means it will walk the agent into an irreversible failure it never saw
    coming. A single averaged accuracy hides which of those is happening.
    """

    n: int = 0
    position: int = 0
    inventory: int = 0
    event: int = 0
    done: int = 0
    exact: int = 0
    unparseable: int = 0
    by_event: dict[str, list[int]] = field(default_factory=dict)

    def add(self, truth: Prediction, guess: Prediction | None) -> None:
        self.n += 1
        bucket = self.by_event.setdefault(truth.event, [0, 0])
        bucket[1] += 1
        if guess is None:
            self.unparseable += 1
            return
        pos_ok = guess.position == truth.position
        inv_ok = tuple(sorted(guess.inventory)) == tuple(sorted(truth.inventory))
        evt_ok = guess.event == truth.event
        done_ok = guess.done == truth.done
        self.position += pos_ok
        self.inventory += inv_ok
        self.event += evt_ok
        self.done += done_ok
        if pos_ok and inv_ok and evt_ok and done_ok:
            self.exact += 1
            bucket[0] += 1

    def rate(self, field_name: str) -> float:
        return getattr(self, field_name) / self.n if self.n else 0.0

    def to_dict(self) -> dict:
        return {
            "n": self.n,
            "position": self.rate("position"),
            "inventory": self.rate("inventory"),
            "event": self.rate("event"),
            "done": self.rate("done"),
            "exact": self.rate("exact"),
            "unparseable": self.rate("unparseable"),
            "exact_by_event": {
                k: {"n": v[1], "exact": v[0] / v[1] if v[1] else 0.0}
                for k, v in sorted(self.by_event.items())
            },
        }


def truth_of(before, action: Action, transition_result) -> Prediction:
    """The ground-truth `Prediction` for a real transition, for scoring against."""
    after = transition_result.state
    return Prediction(
        position=after.pos,
        inventory=after.inventory,
        event=event_of(before, action, after, transition_result.info),
        done=after.outcome != RUNNING,
        confidence=1.0,
    )
