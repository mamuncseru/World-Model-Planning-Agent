"""The environment interface, and the action/observation vocabulary shared by
every agent, every world model, and the report.

Two design choices carry weight here.

*Dynamics are a pure function, not a method.* `Environment` is a thin stateful
wrapper over `transition(state, action) -> Transition`. That inversion is what
makes the oracle world model trustworthy: it is not a re-implementation of the
rules that might drift out of sync with the real ones, it is a call to the
*same function* the environment calls. A ceiling measured against a
re-implementation would be measuring the re-implementation.

*Observations are structured, not prose.* The world model has to predict what
the agent will see, and a prediction that cannot be mechanically compared to
reality cannot be scored, cannot be wrong in a detectable way, and therefore
cannot drive a model update. The text rendering exists for the LLM prompt and
is derived from the structure — never the other way round.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Iterable

# --- vocabulary --------------------------------------------------------------

NORTH, SOUTH, EAST, WEST = "north", "south", "east", "west"
DIRECTIONS: tuple[str, ...] = (NORTH, SOUTH, EAST, WEST)

# (row, col) deltas. Row 0 is the top, so north decreases the row.
DELTA: dict[str, tuple[int, int]] = {
    NORTH: (-1, 0),
    SOUTH: (1, 0),
    EAST: (0, 1),
    WEST: (0, -1),
}

# Colours are single letters in the rendered grid, spelled out in prose. Five is
# enough to make a random key guess unattractive (p=0.2) without making the
# hidden permutation impossible to learn in a handful of episodes.
COLOURS: tuple[str, ...] = ("red", "green", "blue", "yellow", "purple")
COLOUR_GLYPH: dict[str, str] = {c: c[0] for c in COLOURS}

MOVE, TAKE, DROP, UNLOCK = "move", "take", "drop", "unlock"

# Terminal outcomes. "" means the episode is still running.
RUNNING = ""
ESCAPED = "escaped"
COLLAPSED = "collapsed"
OUT_OF_STEPS = "out_of_steps"


@dataclass(frozen=True)
class Action:
    """One agent action.

    Kept as a small closed vocabulary rather than free text: the point of this
    project is dynamics learning, and a parser that fails on phrasing would
    contribute failures that look exactly like a bad world model.
    """

    verb: str
    direction: str | None = None
    colour: str | None = None

    def __post_init__(self) -> None:
        if self.verb not in (MOVE, TAKE, DROP, UNLOCK):
            raise ValueError(f"unknown verb: {self.verb!r}")
        if self.verb in (MOVE, UNLOCK) and self.direction not in DIRECTIONS:
            raise ValueError(f"{self.verb} needs a direction, got {self.direction!r}")
        if self.verb in (DROP, UNLOCK) and self.colour not in COLOURS:
            raise ValueError(f"{self.verb} needs a colour, got {self.colour!r}")

    def __str__(self) -> str:
        if self.verb == MOVE:
            return f"move {self.direction}"
        if self.verb == TAKE:
            return "take"
        if self.verb == DROP:
            return f"drop {self.colour} key"
        return f"unlock {self.direction} with {self.colour} key"

    @staticmethod
    def parse(text: str) -> "Action":
        """Read an action back from its rendered form.

        Deliberately forgiving about surrounding punctuation and filler words,
        because this parses LLM output, but strict about the vocabulary itself:
        an unrecognised verb or colour is an error the caller must handle, not
        something to silently coerce into a legal action.
        """
        s = text.strip().strip(".!\"'` ").lower()
        s = re.sub(r"^(action|i will|i'll|let me)\s*[:\-]?\s*", "", s).strip()
        s = re.sub(r"\bkeys?\b", " ", s)
        s = re.sub(r"\bdoor\b", " ", s)
        s = re.sub(r"\s+", " ", s).strip()

        words = s.split()
        if not words:
            raise ValueError(f"empty action: {text!r}")
        verb = words[0]
        direction = next((w for w in words if w in DIRECTIONS), None)
        colour = next((w for w in words if w in COLOURS), None)

        if verb in ("move", "go", "walk", "step", "head") or (
            verb in DIRECTIONS and len(words) == 1
        ):
            direction = direction or (verb if verb in DIRECTIONS else None)
            return Action(MOVE, direction=direction)
        if verb in ("take", "pick", "grab", "get"):
            return Action(TAKE)
        if verb in ("drop", "put", "place"):
            return Action(DROP, colour=colour)
        if verb in ("unlock", "open", "use", "try"):
            return Action(UNLOCK, direction=direction, colour=colour)
        raise ValueError(f"unparseable action: {text!r}")


@dataclass(frozen=True)
class Observation:
    """Everything the agent is allowed to know after an action.

    Note what is *absent*: the map beyond the view radius, the key→door
    mapping, and the load limit. Those are the hidden dynamics the world model
    has to learn, so leaking any of them here would quietly make the whole
    benchmark trivial.
    """

    step: int
    position: tuple[int, int]
    inventory: tuple[str, ...]
    view: tuple[tuple[str, ...], ...]
    message: str
    done: bool
    outcome: str = RUNNING
    # What is lying on the agent's own tile. The `@` glyph occludes the centre
    # of the view, so without this the agent cannot tell whether `take` would do
    # anything — and a world model would mispredict `take` for a reason that has
    # nothing to do with the dynamics under study.
    here: str | None = None

    @property
    def escaped(self) -> bool:
        return self.outcome == ESCAPED

    def render(self) -> str:
        """The canonical text form, and the only one the LLM ever sees."""
        grid = "\n".join("".join(row) for row in self.view)
        inv = ", ".join(f"{c} key" for c in self.inventory) if self.inventory else "empty"
        underfoot = f"a {self.here} key" if self.here else "nothing"
        return (
            f"Step {self.step}. You are at (row={self.position[0]}, col={self.position[1]}).\n"
            f"Carrying: {inv}\n"
            f"On your tile: {underfoot}\n"
            f"View (you are '@' at the centre):\n{grid}\n"
            f"{self.message}"
        )

    def to_dict(self) -> dict:
        return {
            "step": self.step,
            "position": list(self.position),
            "inventory": list(self.inventory),
            "view": ["".join(r) for r in self.view],
            "here": self.here,
            "message": self.message,
            "done": self.done,
            "outcome": self.outcome,
        }


@dataclass(frozen=True)
class Transition:
    """The result of applying one action to one state.

    `irreversible` is carried explicitly rather than inferred by the planner,
    because it is the quantity the whole benchmark turns on and every consumer
    — the risk penalty, the failure-rate metric, the report — has to agree on
    what it means. Here it means: this action destroyed something the agent
    cannot get back (a consumed key, or its own life).
    """

    state: "State"
    observation: Observation
    reward: float
    done: bool
    irreversible: bool = False
    info: dict = field(default_factory=dict)


class State(ABC):
    """Opaque handle on the full world state, including the parts the agent
    cannot see. Only the environment and the oracle may inspect it."""

    @abstractmethod
    def observe(self, message: str = "") -> Observation:
        """Project the full state down to what the agent is allowed to know."""

    @abstractmethod
    def key(self) -> tuple:
        """A hashable summary, for de-duplicating states during search."""


class Environment(ABC):
    """A stateful episode over a deterministic world.

    Agents talk to this. World models must not: see the isolation contract in
    ROADMAP.md. The one legitimate exception is `OracleWorldModel`, which
    exists to measure the planning ceiling and is excluded from headline
    numbers.
    """

    @abstractmethod
    def reset(self) -> Observation:
        """Start a fresh episode and return the first observation."""

    @abstractmethod
    def step(self, action: Action) -> Transition:
        """Apply one action. Calling this after `done` is an error."""

    @abstractmethod
    def legal_actions(self) -> list[Action]:
        """Every action worth considering from the current state.

        "Legal" here means *well-formed and plausibly useful* — e.g. only
        colours the agent is actually carrying are offered for `unlock`. It
        deliberately does **not** filter out actions that will fail, since
        discovering which ones fail is the agent's job, not the environment's.
        """

    @property
    @abstractmethod
    def state(self) -> State:
        """The current full state. Agents must not read this."""

    @abstractmethod
    def render(self) -> str:
        """Full-map debug view, for humans and tests only."""


def dedupe_actions(actions: Iterable[Action]) -> list[Action]:
    """Stable de-duplication, so action lists are deterministic across runs."""
    seen: set[tuple] = set()
    out: list[Action] = []
    for a in actions:
        k = (a.verb, a.direction, a.colour)
        if k not in seen:
            seen.add(k)
            out.append(a)
    return out
