"""What an agent is, and how it works out what just happened to it.

Agents see `Observation` and nothing else. They never receive `VaultState`, the
`Transition.info` dict, or the environment — so an agent cannot read the key
mapping, the load limit, or whether a key was consumed except by noticing it in
its own inventory.

That last point is why `observed_event` exists. The scorer labels transitions
with `event_of`, which reads full states; an agent cannot use that, and giving
it the label would hand it a supervision signal the real task does not provide.
So the agent re-derives the event from the two observations either side of its
action. The two functions agree wherever the agent has enough information to
tell — and where they disagree, the agent is genuinely uncertain, which is a
fact about the task rather than a bug.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from ..envs.base import (
    COLLAPSED,
    DELTA,
    DIRECTIONS,
    DROP,
    ESCAPED,
    MOVE,
    TAKE,
    UNLOCK,
    Action,
    Observation,
    dedupe_actions,
)
from ..world_model.base import (
    BLOCKED_DOOR,
    BLOCKED_WALL,
    COLLAPSED_EVENT,
    DROPPED_KEY,
    ESCAPED_EVENT,
    MOVED,
    NOTHING,
    TOOK_KEY,
    UNLOCK_FAILED,
    UNLOCK_SUCCESS,
)


def _glyph_toward(observation: Observation, direction: str) -> str:
    view = observation.view
    centre = len(view) // 2
    dr, dc = DELTA[direction]
    return view[centre + dr][centre + dc]


def agent_actions(observation: Observation) -> list[Action]:
    """The actions worth considering, derived from the observation alone.

    Deliberately a separate function from the environment's `legal_actions`,
    which reads full state. An agent that called that one would be choosing from
    a menu built with knowledge it does not have — a small leak that would be
    invisible in results and would quietly flatter every agent equally.

    "Worth considering" means well-formed and not obviously pointless: only
    colours actually carried are offered for `drop` and `unlock`, and `unlock`
    only toward a tile that looks like a locked door. It does **not** filter out
    actions that will fail — finding out which key fits is the agent's job.
    """
    actions = [Action(MOVE, direction=d) for d in DIRECTIONS]

    if observation.here is not None:
        actions.append(Action(TAKE))

    held = sorted(set(observation.inventory))
    actions.extend(Action(DROP, colour=colour) for colour in held)

    for direction in DIRECTIONS:
        glyph = _glyph_toward(observation, direction)
        if glyph.isupper() and glyph not in ("#", "E"):
            actions.extend(
                Action(UNLOCK, direction=direction, colour=colour) for colour in held
            )
    return dedupe_actions(actions)


def observed_event(before: Observation, action: Action, after: Observation) -> str:
    """Work out what happened, using only what the agent can see."""
    if after.outcome == ESCAPED:
        return ESCAPED_EVENT
    if after.outcome == COLLAPSED:
        return COLLAPSED_EVENT

    if action.verb == MOVE:
        if after.position != before.position:
            return MOVED
        glyph = _glyph_toward(before, action.direction)
        return BLOCKED_DOOR if glyph.isupper() and glyph not in "#E" else BLOCKED_WALL

    if action.verb == TAKE:
        return TOOK_KEY if len(after.inventory) > len(before.inventory) else NOTHING

    if action.verb == DROP:
        return DROPPED_KEY if len(after.inventory) < len(before.inventory) else NOTHING

    if action.verb == UNLOCK:
        # The door opening is visible: its glyph changes from a colour letter to
        # `/`. Inventory shrinking is visible too, and is how the agent finds out
        # that keys are consumed — a rule it is never told.
        was = _glyph_toward(before, action.direction)
        now = _glyph_toward(after, action.direction)
        if not (was.isupper() and was not in "#E"):
            return NOTHING
        return UNLOCK_SUCCESS if now == "/" else UNLOCK_FAILED

    return NOTHING


@dataclass
class Step:
    """One real interaction, kept for the trajectory log."""

    action: Action
    observation: Observation
    event: str
    predicted: str | None = None
    surprised: bool = False


class Agent(ABC):
    """A policy over observations.

    The interface is deliberately narrow. `act` takes nothing: the agent is
    expected to carry its own belief, because an agent that could be handed a
    fresh view of the world each turn would not need memory, and memory is half
    of what is being compared here.
    """

    name: str = "agent"

    @abstractmethod
    def reset(self, observation: Observation) -> None:
        """Begin a new episode."""

    @abstractmethod
    def act(self) -> Action:
        """Choose the next action."""

    def observe(self, action: Action, observation: Observation) -> None:
        """Learn from what actually happened. Reactive agents may ignore this."""

    @property
    def stats(self) -> dict:
        """Per-episode diagnostics to fold into the trajectory log."""
        return {}
