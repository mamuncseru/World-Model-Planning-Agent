"""The pretrained-prior baseline: what you get with no LLM and no learning.

This is the control that decides whether the LLM world model is worth anything.
It hard-codes the assumptions any competent reader of the legend would make, and
which a language model has absorbed from a thousand adventure games:

- Walls block you; open floor does not.
- A red key opens a red door. (**Wrong** on `medium` and `hard`, where the
  mapping is a derangement — no colour ever opens its own colour.)
- Keys are reusable. (**Wrong** wherever `keys_consumed` is set.)
- Cracked floor is scenery you can walk across. (**Wrong** under load.)

Every one of those is right on `easy` and wrong on the harder tiers, which is
what makes it the correct floor to measure against. If the LLM cannot beat this,
it has contributed nothing over a dozen lines of if-statements. If the LLM
matches it but no more, the LLM has the priors and has learned nothing. Only a
model that beats it is doing the thing this project claims.

Note what it does *not* use: no `World`, no `VaultState`, no environment. It
reads the same `Belief` the LLM does, so the comparison is like for like.
"""

from __future__ import annotations

from ..envs.base import COLOUR_GLYPH, COLOURS, DELTA, DROP, MOVE, TAKE, UNLOCK, Action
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
    Belief,
    Prediction,
    WorldModel,
)

_GLYPH_TO_COLOUR = {g.upper(): c for c, g in COLOUR_GLYPH.items()}


class NaiveWorldModel(WorldModel):
    """Applies the obvious rules, confidently and sometimes wrongly."""

    name = "naive"

    def predict(self, belief: Belief, action: Action) -> Prediction:
        obs = belief.observation
        pos, inventory = obs.position, obs.inventory

        if action.verb == MOVE:
            return self._move(belief, action, pos, inventory)
        if action.verb == TAKE:
            if obs.here is None:
                return self._still(pos, inventory, NOTHING)
            return Prediction(
                position=pos,
                inventory=tuple(sorted(inventory + (obs.here,))),
                event=TOOK_KEY,
                done=False,
            )
        if action.verb == DROP:
            # A tile holds one thing, and the agent can see what is under its
            # feet, so refusing to drop onto an occupied tile is visible
            # information rather than a hidden rule. The baseline has to know
            # everything the observation shows it, or the LLM gets credit for
            # reading the screen rather than for modelling the dynamics.
            if action.colour not in inventory or obs.here is not None:
                return self._still(pos, inventory, NOTHING)
            remaining = list(inventory)
            remaining.remove(action.colour)
            return Prediction(
                position=pos, inventory=tuple(remaining), event=DROPPED_KEY, done=False
            )
        return self._unlock(belief, action, pos, inventory)

    # --- the individual priors ---------------------------------------------

    def _move(self, belief, action, pos, inventory) -> Prediction:
        glyph = self._adjacent(belief, action.direction)
        if glyph == "#":
            return self._still(pos, inventory, BLOCKED_WALL)
        if glyph in _GLYPH_TO_COLOUR:
            return self._still(pos, inventory, BLOCKED_DOOR)

        dr, dc = DELTA[action.direction]
        target = (pos[0] + dr, pos[1] + dc)
        if glyph == "E":
            return Prediction(target, inventory, ESCAPED_EVENT, done=True)
        # The cracked-floor prior: it looks alarming and is assumed harmless.
        # This is the assumption that gets an agent killed on `hard`.
        return Prediction(target, inventory, MOVED, done=False)

    def _unlock(self, belief, action, pos, inventory) -> Prediction:
        glyph = self._adjacent(belief, action.direction)
        door_colour = _GLYPH_TO_COLOUR.get(glyph)
        if door_colour is None or action.colour not in inventory:
            return self._still(pos, inventory, NOTHING)
        # The colour-matching prior, and the reusable-key prior with it.
        fits = action.colour == door_colour
        return Prediction(
            position=pos,
            inventory=inventory,
            event=UNLOCK_SUCCESS if fits else UNLOCK_FAILED,
            done=False,
        )

    @staticmethod
    def _still(pos, inventory, event) -> Prediction:
        return Prediction(position=pos, inventory=inventory, event=event, done=False)

    @staticmethod
    def _adjacent(belief: Belief, direction: str) -> str:
        """The glyph one tile away, read out of the agent's own view."""
        view = belief.observation.view
        centre = len(view) // 2
        dr, dc = DELTA[direction]
        r, c = centre + dr, centre + dc
        if 0 <= r < len(view) and 0 <= c < len(view[0]):
            return view[r][c]
        return "#"  # beyond the view radius; assume blocked


class StaticWorldModel(WorldModel):
    """Predicts that nothing ever changes. The trivial floor.

    Present so that every accuracy figure has a zero point. Some fields are
    surprisingly hard to beat with this — most actions leave the inventory
    untouched — and a model reported at 70% "inventory accuracy" means nothing
    until you know this one scores 68%.
    """

    name = "static"

    def predict(self, belief: Belief, action: Action) -> Prediction:
        return Prediction(
            position=belief.observation.position,
            inventory=belief.observation.inventory,
            event=NOTHING,
            done=False,
        )
