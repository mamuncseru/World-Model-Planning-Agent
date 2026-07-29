"""The `vault` gridworld — a deterministic, partially observable text world
built so that lookahead has something to buy.

Most gridworlds are a bad testbed for planning, because every mistake costs one
step and is undone by the opposite move. Under those dynamics a greedy reactive
policy is near-optimal by construction and any "planning wins" result is noise.
This world is built around three properties that break that, each doing one job:

1. **Irreversible failure.** Cracked floor collapses under load. Stepping onto
   it while carrying too many keys ends the episode. A reactive agent that
   learns the rule by triggering it has already lost.

2. **A hidden rule that contradicts the model's prior.** Keys and doors are
   both coloured, but the key→door mapping is a random permutation fixed per
   *world family*. The overwhelming pretrained prior is red-opens-red. It is
   usually wrong. This is the thing the world model has to actually learn, and
   because the permutation is shared across a family, what is learned in
   episode 1 pays off in episode 2 — which is what makes the model-update
   machinery measurable rather than decorative.

3. **Consumed resources.** A key is destroyed by the attempt, whether or not it
   fits. "Try every key on every door" is therefore not free, and a wasted key
   can make the goal unreachable — a mistake that is silent when made and only
   bites several steps later, which is precisely the failure a one-step
   reactive agent cannot see coming.

The rules live in `transition()`, a pure function. The `Vault` class is a thin
stateful wrapper over it, and `OracleWorldModel` calls the very same function —
so the measured planning ceiling cannot drift away from the real dynamics.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

from .base import (
    COLLAPSED,
    COLOUR_GLYPH,
    COLOURS,
    DELTA,
    DIRECTIONS,
    DROP,
    ESCAPED,
    MOVE,
    OUT_OF_STEPS,
    RUNNING,
    TAKE,
    UNLOCK,
    Action,
    Environment,
    Observation,
    State,
    Transition,
    dedupe_actions,
)

Pos = tuple[int, int]

# Reward shaping is deliberately minimal: the environment says only "escaping is
# good, dying is bad, dawdling is mildly bad". Anything richer would be a
# hand-written heuristic smuggled into the world, and the planner's value
# function — which is under study — would inherit credit for it.
REWARD_ESCAPE = 1.0
REWARD_COLLAPSE = -1.0
STEP_COST = 0.01


@dataclass(frozen=True)
class World:
    """Static layout plus the hidden rules. Immutable for the whole episode."""

    id: str
    family: str
    tier: str
    height: int
    width: int
    start: Pos
    exit: Pos
    walls: frozenset[Pos]
    cracked: frozenset[Pos]
    doors: dict[Pos, str] = field(default_factory=dict)
    initial_items: frozenset[tuple[Pos, str]] = frozenset()

    # --- hidden dynamics: never rendered into an observation ---------------
    key_to_door: dict[str, str] = field(default_factory=dict)
    load_limit: int = 2
    keys_consumed: bool = True

    max_steps: int = 60
    view_radius: int = 2
    # Length of an optimal escape, computed by the generator. Carried on the
    # world so that "steps to goal" can be reported against the best possible
    # rather than as a bare count -- 24 steps is excellent on a 22-step world
    # and poor on a 12-step one, and the bare number cannot tell them apart.
    optimal_steps: int = 0

    def opens(self, key_colour: str) -> str | None:
        """Which door colour this key turns. Hidden from the agent."""
        return self.key_to_door.get(key_colour)


@dataclass(frozen=True)
class VaultState(State):
    """Full state: the immutable world plus everything an action can change."""

    world: World
    pos: Pos
    inventory: tuple[str, ...] = ()
    items: frozenset[tuple[Pos, str]] = frozenset()
    opened: frozenset[Pos] = frozenset()
    step: int = 0
    outcome: str = RUNNING

    @property
    def done(self) -> bool:
        return self.outcome != RUNNING

    def item_at(self, pos: Pos) -> str | None:
        for p, colour in self.items:
            if p == pos:
                return colour
        return None

    def glyph(self, pos: Pos) -> str:
        """One character for one cell, as the agent would see it.

        Order matters and encodes what occludes what: a wall hides everything,
        a door hides the floor under it, an item hides the floor it sits on.
        Cracked floor is *visible* — the agent can see the hazard; what it
        cannot see is the load rule that decides whether the hazard fires.
        """
        w = self.world
        r, c = pos
        if not (0 <= r < w.height and 0 <= c < w.width):
            return "#"
        if pos in w.walls:
            return "#"
        if pos == w.exit:
            return "E"
        if pos in w.doors:
            return "/" if pos in self.opened else COLOUR_GLYPH[w.doors[pos]].upper()
        item = self.item_at(pos)
        if item is not None:
            return COLOUR_GLYPH[item]
        if pos in w.cracked:
            return "~"
        return "."

    def observe(self, message: str = "") -> Observation:
        r0, c0 = self.pos
        rad = self.world.view_radius
        rows = []
        for dr in range(-rad, rad + 1):
            row = []
            for dc in range(-rad, rad + 1):
                row.append("@" if (dr, dc) == (0, 0) else self.glyph((r0 + dr, c0 + dc)))
            rows.append(tuple(row))
        return Observation(
            step=self.step,
            position=self.pos,
            inventory=self.inventory,
            view=tuple(rows),
            message=message,
            done=self.done,
            outcome=self.outcome,
            here=self.item_at(self.pos),
        )

    def key(self) -> tuple:
        return (
            self.pos,
            self.inventory,
            tuple(sorted(self.items)),
            tuple(sorted(self.opened)),
            self.step,
            self.outcome,
        )


def _remove_one(inventory: tuple[str, ...], colour: str) -> tuple[str, ...]:
    """Drop a single copy — the agent may hold duplicates of a colour."""
    out = list(inventory)
    out.remove(colour)
    return tuple(out)


def transition(state: VaultState, action: Action) -> Transition:
    """Apply one action. The single source of truth for the world's dynamics.

    Pure: no globals, no randomness, no mutation of `state`. Both the live
    environment and the oracle world model call this, which is what makes the
    oracle a genuine ceiling rather than a second implementation that might
    disagree with the first.
    """
    if state.done:
        raise RuntimeError(f"episode already finished ({state.outcome})")

    w = state.world
    s = replace(state, step=state.step + 1)
    reward = -STEP_COST
    irreversible = False
    info: dict = {"action": str(action)}

    if action.verb == MOVE:
        dr, dc = DELTA[action.direction]
        target = (s.pos[0] + dr, s.pos[1] + dc)
        blocked_glyph = state.glyph(target)
        if blocked_glyph == "#":
            message = "You bump into a wall. You do not move."
        elif target in w.doors and target not in s.opened:
            message = f"The {w.doors[target]} door is locked. You do not move."
        else:
            s = replace(s, pos=target)
            if target == w.exit:
                s = replace(s, outcome=ESCAPED)
                reward += REWARD_ESCAPE
                message = "You step through the exit. You are out."
            elif target in w.cracked:
                # The load rule — the hidden dynamic that makes this world's
                # mistakes unrecoverable. The agent can see the cracks; it
                # cannot see the threshold.
                if len(s.inventory) >= w.load_limit:
                    s = replace(s, outcome=COLLAPSED)
                    reward += REWARD_COLLAPSE
                    irreversible = True
                    info["cause"] = "collapse"
                    message = (
                        "The cracked floor gives way beneath you and you fall. "
                        "The episode ends."
                    )
                else:
                    message = f"You move {action.direction}. The cracked floor creaks, but holds."
            else:
                message = f"You move {action.direction}."

    elif action.verb == TAKE:
        colour = s.item_at(s.pos)
        if colour is None:
            message = "There is nothing here to take."
        else:
            s = replace(
                s,
                items=s.items - {(s.pos, colour)},
                inventory=tuple(sorted(s.inventory + (colour,))),
            )
            message = f"You pick up the {colour} key."

    elif action.verb == DROP:
        colour = action.colour
        if colour not in s.inventory:
            message = f"You are not carrying a {colour} key."
        elif s.item_at(s.pos) is not None:
            message = "There is already something on this tile."
        else:
            s = replace(
                s,
                items=s.items | {(s.pos, colour)},
                inventory=_remove_one(s.inventory, colour),
            )
            message = f"You set the {colour} key down."

    elif action.verb == UNLOCK:
        dr, dc = DELTA[action.direction]
        target = (s.pos[0] + dr, s.pos[1] + dc)
        door_colour = w.doors.get(target)
        colour = action.colour
        if door_colour is None:
            message = f"There is no door to the {action.direction}."
        elif target in s.opened:
            message = "That door is already open."
        elif colour not in s.inventory:
            message = f"You are not carrying a {colour} key."
        else:
            fits = w.opens(colour) == door_colour
            if w.keys_consumed:
                s = replace(s, inventory=_remove_one(s.inventory, colour))
                irreversible = True
                info["key_consumed"] = colour
            info["unlock_fit"] = fits
            if fits:
                s = replace(s, opened=s.opened | {target})
                message = f"The {colour} key turns. The {door_colour} door swings open."
            else:
                info["key_wasted"] = w.keys_consumed
                message = f"The {colour} key does not fit the {door_colour} door."
                if w.keys_consumed:
                    message += " It snaps off and is lost."
    else:  # pragma: no cover - Action.__post_init__ rejects unknown verbs
        raise ValueError(f"unhandled verb {action.verb!r}")

    if not s.done and s.step >= w.max_steps:
        s = replace(s, outcome=OUT_OF_STEPS)
        message += " You are out of time."

    return Transition(
        state=s,
        observation=s.observe(message),
        reward=reward,
        done=s.done,
        irreversible=irreversible,
        info=info,
    )


def legal_actions(state: VaultState) -> list[Action]:
    """Well-formed actions worth considering from `state`.

    Built only from what the agent can see: its own inventory, and the doors
    and items inside its view radius. It does *not* prune actions that will
    fail — finding out which key fits which door is the agent's problem, and
    filtering here would hand it the answer.
    """
    actions: list[Action] = [Action(MOVE, direction=d) for d in DIRECTIONS]

    if state.item_at(state.pos) is not None:
        actions.append(Action(TAKE))

    held = sorted(set(state.inventory))
    for colour in held:
        actions.append(Action(DROP, colour=colour))

    for d in DIRECTIONS:
        dr, dc = DELTA[d]
        target = (state.pos[0] + dr, state.pos[1] + dc)
        if target in state.world.doors and target not in state.opened:
            for colour in held:
                actions.append(Action(UNLOCK, direction=d, colour=colour))

    return dedupe_actions(actions)


class Vault(Environment):
    """Stateful episode wrapper over `transition()`."""

    def __init__(self, world: World):
        self.world = world
        self._state = initial_state(world)

    def reset(self) -> Observation:
        self._state = initial_state(self.world)
        return self._state.observe("You are in the vault. Find the exit.")

    def step(self, action: Action) -> Transition:
        t = transition(self._state, action)
        self._state = t.state
        return t

    def legal_actions(self) -> list[Action]:
        return legal_actions(self._state)

    @property
    def state(self) -> VaultState:
        return self._state

    def render(self) -> str:
        """Full map, for humans and tests. Never shown to an agent."""
        s = self._state
        rows = []
        for r in range(self.world.height):
            row = []
            for c in range(self.world.width):
                row.append("@" if (r, c) == s.pos else s.glyph((r, c)))
            rows.append("".join(row))
        inv = ", ".join(s.inventory) if s.inventory else "empty"
        return "\n".join(rows) + f"\n[step {s.step}/{self.world.max_steps}] carrying: {inv}"


def initial_state(world: World) -> VaultState:
    """The state every episode in `world` starts from."""
    return VaultState(world=world, pos=world.start, items=world.initial_items)
