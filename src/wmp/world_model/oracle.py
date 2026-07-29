"""The sanctioned exception to the isolation contract.

Everything else under `world_model/` is forbidden from touching the real
dynamics, and a test enforces it by parsing the imports. This module is exempt
**on purpose**: it wraps the true rules so the benchmark can measure a ceiling.

Why a ceiling is worth cheating for: when a planner fails, the success rate
alone cannot say whether planning is a bad fit for the problem or whether the
world model was simply too inaccurate to plan against. Those are opposite
conclusions and they look identical in the headline number. Running the same
planner over an oracle model separates them — the gap between oracle and learned
is model error, and whatever the oracle itself fails to solve is planner error.

Nothing here may appear in a headline result. Its outputs are labelled `oracle`
everywhere they are reported.
"""

from __future__ import annotations

from typing import Sequence

from ..envs.vault import World
from .base import Belief
from .factored import FactoredWorldModel
from .rules import FloorAnswer, FloorQuery, RulePredictor, UnlockAnswer, UnlockQuery


class OracleRules(RulePredictor):
    """Answers the hidden questions by reading the world's actual rules."""

    name = "oracle"

    def __init__(self, world: World):
        self.world = world

    def answer(
        self, items: Sequence[tuple[Belief, UnlockQuery | FloorQuery]]
    ) -> list[UnlockAnswer | FloorAnswer]:
        out: list[UnlockAnswer | FloorAnswer] = []
        for _, query in items:
            if isinstance(query, UnlockQuery):
                out.append(
                    UnlockAnswer(
                        fits=self.world.opens(query.key_colour) == query.door_colour,
                        key_lost=self.world.keys_consumed,
                    )
                )
            else:
                out.append(FloorAnswer(holds=query.load < self.world.load_limit))
        return out


def oracle_world_model(world: World) -> FactoredWorldModel:
    """A model that predicts this world perfectly. The planning ceiling."""
    model = FactoredWorldModel(OracleRules(world))
    model.name = "oracle"
    return model
