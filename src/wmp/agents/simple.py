"""Floor agents: the lines every real agent has to clear.

`RandomAgent` is the zero point. On `easy` it will occasionally stumble to the
exit; on `hard` it should almost never survive, and a planner that fails to beat
it by a wide margin has not earned its inference budget.

`ScriptedAgent` replays a fixed action list. It exists for tests and for
replaying the exact optimal plan through the same runner every other agent uses,
which is how "steps to goal" gets a trustworthy denominator.
"""

from __future__ import annotations

import random
from typing import Sequence

from ..envs.base import MOVE, Action, Observation
from .base import Agent, agent_actions


class RandomAgent(Agent):
    """Uniform over the actions that are well-formed from what it can see.

    Note it chooses from `agent_actions`, not the environment's `legal_actions`:
    even the floor agent has to play by the observation-only rule, or the floor
    is measured under conditions no real agent gets.
    """

    name = "random"

    def __init__(self, seed: int = 0):
        self._rng = random.Random(seed)
        self._observation: Observation | None = None

    def reset(self, observation: Observation) -> None:
        self._observation = observation

    def act(self) -> Action:
        options = agent_actions(self._observation) if self._observation else []
        return self._rng.choice(options) if options else Action(MOVE, direction="north")

    def observe(self, action: Action, observation: Observation) -> None:
        self._observation = observation


class ScriptedAgent(Agent):
    """Replays a fixed plan, then idles."""

    name = "scripted"

    def __init__(self, plan: Sequence[Action], name: str | None = None):
        self.plan = list(plan)
        self._i = 0
        if name:
            self.name = name

    def reset(self, observation: Observation) -> None:
        self._i = 0

    def act(self) -> Action:
        if self._i < len(self.plan):
            action = self.plan[self._i]
            self._i += 1
            return action
        return Action(MOVE, direction="north")
