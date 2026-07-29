"""Procedural generation of `vault` worlds, and the optimal solver that gates
them.

Worlds are built from a solution outwards rather than sampled and filtered, so
solvability is a property of the construction rather than a hope. The layout is
a chain of rooms joined by locked doors, with the exit behind a strip of cracked
floor in the final room.

**Every required key is placed in the first room.** This is the single most
important generation decision and it is what creates the failure mode the whole
benchmark is about: the agent picks up a handful of keys, and the key it will
need at the *fourth* door can be burned on the *first* one. The mistake is
silent when it is made, produces a perfectly ordinary-looking observation, and
only becomes fatal several rooms later. A one-step reactive agent has no
mechanism that could catch it; a planner simulating the rest of the episode
does. If the keys were instead placed just before the door they open, that
mistake would be unreachable and the tiers would collapse into a walking test.

Difficulty is a set of switches on the hidden rules, not on the layout, so the
tiers differ in *what must be learned* rather than in how far you have to walk:

| Tier     | Key mapping | Keys consumed | Cracked floor |
| -------- | ----------- | ------------- | ------------- |
| `easy`   | identity    | no            | none          |
| `medium` | permuted    | yes           | none          |
| `hard`   | permuted    | yes           | yes           |

`easy` exists to be a negative control. Its dynamics are exactly the ones an
LLM already assumes, nothing is irreversible, and a reactive agent should be
near-optimal. A planner that "wins" on `easy` is measuring something other than
planning, and that is worth being able to detect.
"""

from __future__ import annotations

import hashlib
import random
from collections import deque
from dataclasses import dataclass, replace

from .base import COLOURS, DELTA, DROP, ESCAPED, Action
from .vault import Pos, VaultState, World, initial_state, legal_actions, transition

TIERS: tuple[str, ...] = ("easy", "medium", "hard")

# Seed ranges for the three splits. Fixed here rather than passed in, so the
# split cannot drift between a hyperparameter sweep and the final report — the
# classic way a held-out set stops being held out.
SPLIT_SEEDS: dict[str, range] = {
    "train": range(0, 400),
    "val": range(1_000, 1_200),
    "test": range(10_000, 10_400),
}

# `max_steps` is set to this multiple of the optimal solution, per tier. The
# optimum assumes the key mapping is already known, so the slack is the entire
# budget an agent has for *discovering* it. `hard` gets more because recovering
# from a wrong guess there means walking back across the cracked strip to swap
# keys — a legitimate part of the solution, not dithering. Too tight a budget
# would report "out of steps" for agents that were solving the world correctly.
STEP_SLACK: dict[str, float] = {"easy": 2.5, "medium": 3.0, "hard": 4.0}


@dataclass(frozen=True)
class Family:
    """The hidden rules, shared by every world in the family.

    A family is the unit across which learning is supposed to transfer: the
    key→door permutation is constant within it, so a model that has worked the
    mapping out in episode 1 should escape faster in episode 2. If per-episode
    performance is flat across a family, the model-update machinery is not
    doing anything, and that is exactly the null result Phase 5 has to be able
    to report.
    """

    name: str
    key_to_door: dict[str, str]
    load_limit: int
    keys_consumed: bool

    @property
    def is_identity(self) -> bool:
        return all(k == v for k, v in self.key_to_door.items())


def _rng(*parts: object) -> random.Random:
    """A Random seeded by content, so worlds are reproducible from their ids."""
    key = "|".join(str(p) for p in parts).encode()
    return random.Random(int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "big"))


def make_family(name: str, tier: str, load_limit: int = 2) -> Family:
    """Draw the hidden rules for a family.

    On `medium` and `hard` the permutation is drawn with **no fixed points**:
    every key opens a door of a different colour. A permutation that happened to
    leave red→red intact would let an agent succeed on that door by prior alone,
    turning the measured "learning" into luck about which colours were drawn.
    """
    if tier not in TIERS:
        raise ValueError(f"unknown tier {tier!r}, expected one of {TIERS}")

    if tier == "easy":
        mapping = {c: c for c in COLOURS}
        return Family(name=name, key_to_door=mapping, load_limit=load_limit, keys_consumed=False)

    rng = _rng("family", name, tier)
    targets = list(COLOURS)
    for _ in range(1000):
        rng.shuffle(targets)
        if all(k != v for k, v in zip(COLOURS, targets)):
            break
    else:  # pragma: no cover - a derangement of 5 items is found in a few draws
        raise RuntimeError("failed to draw a derangement")

    return Family(
        name=name,
        key_to_door=dict(zip(COLOURS, targets)),
        load_limit=load_limit,
        keys_consumed=True,
    )


def generate(
    seed: int,
    tier: str = "medium",
    family: Family | None = None,
    n_rooms: int = 3,
    room_h: int = 3,
    room_w: int = 4,
    n_decoys: int = 2,
    view_radius: int = 2,
    step_slack: float | None = None,
) -> World:
    """Build one world.

    `step_slack` sets `max_steps` as a multiple of the optimal solution length,
    so the step budget scales with the instance instead of being a flat constant
    that is generous for small worlds and impossible for large ones. A fixed
    budget would make "out of steps" mean different things at different sizes.
    Defaults per tier, from `STEP_SLACK`.
    """
    if tier not in TIERS:
        raise ValueError(f"unknown tier {tier!r}, expected one of {TIERS}")
    fam = family if family is not None else make_family(f"{tier}-default", tier)
    rng = _rng("world", fam.name, tier, seed)

    height = room_h + 2
    width = n_rooms * room_w + (n_rooms - 1) + 2

    def room_cols(i: int) -> range:
        left = 1 + i * (room_w + 1)
        return range(left, left + room_w)

    walls: set[Pos] = set()
    for r in range(height):
        for c in range(width):
            if r in (0, height - 1) or c in (0, width - 1):
                walls.add((r, c))
    # Separator wall between consecutive rooms; one cell of it becomes a door.
    separators = [room_cols(i).stop for i in range(n_rooms - 1)]
    for c in separators:
        for r in range(height):
            walls.add((r, c))

    # --- doors: one per separator, at a random interior row -----------------
    door_colours = rng.sample(COLOURS, k=n_rooms - 1)
    doors: dict[Pos, str] = {}
    for c, colour in zip(separators, door_colours):
        r = rng.randrange(1, height - 1)
        doors[(r, c)] = colour
        walls.discard((r, c))

    # --- exit and the cracked strip guarding it -----------------------------
    last = room_cols(n_rooms - 1)
    exit_col = last.stop - 1
    exit_row = rng.randrange(1, height - 1)
    exit_pos = (exit_row, exit_col)

    cracked: set[Pos] = set()
    if tier == "hard":
        # A full-height column splitting the second-to-last room, so it lies
        # *between* the agent and the final door rather than after every door.
        #
        # Placement is the whole point. Put the strip after the last door and an
        # optimal agent arrives empty-handed — every key already spent — and the
        # load rule never fires. Put it before the last door and the agent is
        # forced to cross carrying exactly the key that door needs, which means
        # shedding everything else first. That ties the irreversible hazard to
        # the hidden key mapping: to survive you must know which single key to
        # keep. Full height, so it cannot be walked around.
        guard = room_cols(n_rooms - 2)
        crack_col = guard.start + room_w // 2
        cracked = {(r, crack_col) for r in range(1, height - 1)}

    # --- keys: every required one in room 0, plus decoys ---------------------
    required = [k for k, d in fam.key_to_door.items() if d in door_colours]
    decoys = [c for c in COLOURS if c not in required]
    chosen_decoys = [rng.choice(decoys) for _ in range(n_decoys)] if decoys else []

    first = room_cols(0)
    start = (rng.randrange(1, height - 1), first.start)
    free_first = [
        (r, c)
        for r in range(1, height - 1)
        for c in first
        if (r, c) != start and (r, c) not in walls
    ]
    rng.shuffle(free_first)
    key_colours = required + chosen_decoys
    if len(key_colours) > len(free_first):
        raise ValueError(
            f"room 0 has {len(free_first)} free cells but {len(key_colours)} keys to place; "
            "increase room_h/room_w or lower n_decoys"
        )
    items = frozenset(zip(free_first[: len(key_colours)], key_colours))

    world = World(
        id=f"{fam.name}/{tier}/{seed}",
        family=fam.name,
        tier=tier,
        height=height,
        width=width,
        start=start,
        exit=exit_pos,
        walls=frozenset(walls),
        cracked=frozenset(cracked),
        doors=doors,
        initial_items=items,
        key_to_door=dict(fam.key_to_door),
        load_limit=fam.load_limit,
        keys_consumed=fam.keys_consumed,
        max_steps=10_000,  # provisional; replaced once the optimum is known
        view_radius=view_radius,
    )

    plan = shortest_solution(world)
    if plan is None:
        raise RuntimeError(f"generated an unsolvable world: {world.id}")
    slack = STEP_SLACK[tier] if step_slack is None else step_slack
    return replace(
        world,
        max_steps=max(12, int(round(len(plan) * slack))),
        optimal_steps=len(plan),
    )


def shortest_solution(world: World, max_expansions: int = 400_000) -> list[Action] | None:
    """An optimal escape plan, or None if the world cannot be escaped.

    Generator-only. Agents must never call this — it reads `world.key_to_door`
    and `world.load_limit`, the two facts the whole benchmark is about not
    knowing.

    Breadth-first, with the step limit disabled: the question is whether a
    solution exists at all, not whether it fits a budget that is about to be
    derived from the answer.

    Two restrictions keep the search tractable without costing optimality. Both
    are about `drop`, which is the only action that can *create* world state and
    would otherwise multiply the state space by every arrangement of keys on
    every floor tile:

    Dropping is the only action that *creates* world state, so left unrestricted
    it multiplies the search by every arrangement of keys over every floor tile.
    It is therefore only considered **on a tile adjacent to cracked floor**.
    Shedding load is the only thing dropping accomplishes in this world, and
    doing it at the last moment costs exactly as many actions as doing it early,
    so no shorter plan is excluded — while the set of tiles a key can ever rest
    on shrinks from the whole map to the handful flanking the strip.

    Picking dropped keys back up stays legal, because it is part of the intended
    solution: cross with one key, find it does not fit, come back and swap.
    """
    unbounded = replace(world, max_steps=10**9)
    start = initial_state(unbounded)

    def signature(s: VaultState) -> tuple:
        return (s.pos, s.inventory, tuple(sorted(s.items)), tuple(sorted(s.opened)))

    def useful(s: VaultState, action: Action) -> bool:
        if action.verb == DROP:
            return any(
                (s.pos[0] + dr, s.pos[1] + dc) in unbounded.cracked for dr, dc in DELTA.values()
            )
        return True

    queue: deque[tuple[VaultState, list[Action]]] = deque([(start, [])])
    seen = {signature(start)}
    expansions = 0

    while queue:
        state, path = queue.popleft()
        expansions += 1
        if expansions > max_expansions:
            return None
        for action in legal_actions(state):
            if not useful(state, action):
                continue
            nxt = transition(state, action).state
            if nxt.outcome == ESCAPED:
                return path + [action]
            if nxt.done:
                continue
            sig = signature(nxt)
            if sig not in seen:
                seen.add(sig)
                queue.append((nxt, path + [action]))
    return None


def world_set(
    split: str,
    tier: str = "medium",
    family: Family | None = None,
    n: int | None = None,
    **kwargs,
) -> list[World]:
    """The worlds for one split, in a fixed order.

    Seeds come from `SPLIT_SEEDS`, so `world_set("test", ...)` is the same list
    on every machine and in every run — a benchmark whose test set depends on
    call order is not held out in any meaningful sense.
    """
    if split not in SPLIT_SEEDS:
        raise ValueError(f"unknown split {split!r}, expected one of {sorted(SPLIT_SEEDS)}")
    fam = family if family is not None else make_family(f"{tier}-default", tier)
    seeds = list(SPLIT_SEEDS[split])[: n if n is not None else None]
    return [generate(seed=s, tier=tier, family=fam, **kwargs) for s in seeds]
