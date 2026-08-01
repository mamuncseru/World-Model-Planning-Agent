"""A world model that computes what it can and learns only what it must.

The Phase 0b probe killed the monolithic design. Asked to predict a whole
transition, Qwen2.5-7B got the *event* right about two thirds of the time but
the resulting position right only 17% of the time — and only 23% when the
prompt literally handed it the destination coordinate. The failures were
concentrated in bookkeeping the agent can already derive, not in the hidden
rules, while the same model was fine (0.85–0.90) on take and drop. Scaling to
14B moved the number without changing the shape.

So this model splits the transition in two:

- **Derived exactly**, in code, from the observation and the agent's own map:
  which tile a move lands on, what a wall or a locked door blocks, what leaves
  the inventory on a take or a drop. None of it involves a hidden rule; all of
  it is a deterministic function of what the agent has already seen. Asking a
  language model to re-derive it adds error and nothing else.
- **Predicted**, by a `RulePredictor`: does this key open that door, is it
  destroyed by trying, does the cracked floor hold under this load. These are
  the rules the world actually hides, and the only part that has to be learned.

This is not a retreat from the project's claim, it sharpens it. The learned
component is now precisely the component that must be learned, and the rule
memory in Phase 5 feeds exactly it. It also makes the model's question a binary
one, which is what the probe showed these models can actually answer.

The honest cost is stated in ROADMAP.md's limitations: the derivable half is
hand-written for this environment, so the result speaks to *learning hidden
rules by planning*, not to end-to-end dynamics learning from pixels of text.
"""

from __future__ import annotations

from typing import Sequence

from ..envs.base import COLOUR_GLYPH, DELTA, DROP, MOVE, TAKE, UNLOCK, Action
from .base import (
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
    UNSEEN,
    Belief,
    Prediction,
    WorldModel,
)
from .rules import FloorQuery, PriorRules, RulePredictor, UnlockAnswer, UnlockQuery

# Keyed by the lowercase glyph; doors render uppercase, so always fold case
# before looking one up. Keying this by case was a silent bug: locked doors
# simply stopped existing, and the model predicted walking through them.
_GLYPH_COLOUR = {glyph: colour for colour, glyph in COLOUR_GLYPH.items()}


def _door_colour(glyph: str) -> str | None:
    """The door colour a glyph denotes, or None if it is not a locked door."""
    return _GLYPH_COLOUR.get(glyph.lower()) if glyph.isupper() else None

# How much to discount a step onto a tile the agent has never seen. Not a
# failure — moving into the unknown is normal and usually fine — but the planner
# should prefer a route it has evidence for when the two are otherwise equal.
UNKNOWN_TILE_CONFIDENCE = 0.6


class FactoredWorldModel(WorldModel):
    """Exact bookkeeping, with a learned predictor for the hidden rules."""

    def __init__(self, rules: RulePredictor | None = None):
        self.rules = rules if rules is not None else PriorRules()
        self.name = f"factored:{self.rules.name}"

    def predict(self, belief: Belief, action: Action) -> Prediction:
        return self.predict_batch([(belief, action)])[0]

    def predict_batch(self, items: Sequence[tuple[Belief, Action]]) -> list[Prediction]:
        # Two passes so every hidden question in the batch is asked at once. A
        # planner expanding a beam otherwise issues them one at a time, which on
        # a GPU is most of the wall clock.
        settled: list[Prediction | None] = []
        pending: list[tuple[int, Belief, Action, object]] = []

        for index, (belief, action) in enumerate(items):
            done, query = self._derive(belief, action)
            settled.append(done)
            if query is not None:
                pending.append((index, belief, action, query))

        if pending:
            answers = self.rules.answer([(b, q) for _, b, _, q in pending])
            for (index, belief, action, query), answer in zip(pending, answers):
                settled[index] = self._apply(belief, action, query, answer)

        return [p for p in settled if p is not None]

    def useful_keys(self, belief: Belief, door_colours: set) -> set:
        held = sorted(set(belief.observation.inventory))
        doors = sorted(door_colours)
        if not held or not doors:
            return set()
        pairs = [(k, d) for k in held for d in doors]
        answers = self.rules.answer(
            [(belief, UnlockQuery(key_colour=k, door_colour=d)) for k, d in pairs]
        )
        return {k for (k, _), answer in zip(pairs, answers) if getattr(answer, "fits", False)}

    # --- the derivable half --------------------------------------------------

    def _derive(self, belief: Belief, action: Action):
        """Return a finished prediction, or the hidden question that blocks one."""
        obs = belief.observation
        pos, inventory = obs.position, obs.inventory

        if action.verb == TAKE:
            if obs.here is None:
                return _still(pos, inventory, NOTHING), None
            return (
                Prediction(pos, tuple(sorted(inventory + (obs.here,))), TOOK_KEY, False),
                None,
            )

        if action.verb == DROP:
            if action.colour not in inventory or obs.here is not None:
                return _still(pos, inventory, NOTHING), None
            remaining = list(inventory)
            remaining.remove(action.colour)
            return Prediction(pos, tuple(remaining), DROPPED_KEY, False), None

        if action.verb == UNLOCK:
            glyph = _adjacent(belief, action.direction)
            door_colour = _door_colour(glyph)
            if door_colour is None or action.colour not in inventory:
                return _still(pos, inventory, NOTHING), None
            return None, UnlockQuery(key_colour=action.colour, door_colour=door_colour)

        # --- move ---
        glyph = _adjacent(belief, action.direction)
        if glyph == "#":
            return _still(pos, inventory, BLOCKED_WALL), None
        if _door_colour(glyph) is not None:
            return _still(pos, inventory, BLOCKED_DOOR), None

        dr, dc = DELTA[action.direction]
        target = (pos[0] + dr, pos[1] + dc)
        if glyph == "E":
            return Prediction(target, inventory, ESCAPED_EVENT, True), None
        if glyph == "~":
            # The one hidden rule on the movement path, and the one that ends
            # episodes. Everything else about a move is arithmetic.
            return None, FloorQuery(load=len(inventory))
        confidence = UNKNOWN_TILE_CONFIDENCE if glyph == UNSEEN else 1.0
        return Prediction(target, inventory, MOVED, False, confidence=confidence), None

    # --- folding a hidden answer back into a full transition -----------------

    def _apply(self, belief: Belief, action: Action, query, answer) -> Prediction:
        obs = belief.observation
        pos, inventory = obs.position, obs.inventory

        if isinstance(query, UnlockQuery):
            assert isinstance(answer, UnlockAnswer)
            remaining = list(inventory)
            if answer.key_lost and action.colour in remaining:
                remaining.remove(action.colour)
            return Prediction(
                position=pos,
                inventory=tuple(remaining),
                event=UNLOCK_SUCCESS if answer.fits else UNLOCK_FAILED,
                done=False,
                confidence=answer.confidence,
            )

        dr, dc = DELTA[action.direction]
        target = (pos[0] + dr, pos[1] + dc)
        if answer.holds:
            return Prediction(target, inventory, MOVED, False, confidence=answer.confidence)
        return Prediction(
            target, inventory, COLLAPSED_EVENT, True, confidence=answer.confidence
        )


def _still(pos, inventory, event) -> Prediction:
    return Prediction(position=pos, inventory=inventory, event=event, done=False)


def _adjacent(belief: Belief, direction: str) -> str:
    """The glyph one tile away, read out of the agent's own view."""
    view = belief.observation.view
    centre = len(view) // 2
    dr, dc = DELTA[direction]
    r, c = centre + dr, centre + dc
    if 0 <= r < len(view) and 0 <= c < len(view[0]):
        return view[r][c]
    return UNSEEN
