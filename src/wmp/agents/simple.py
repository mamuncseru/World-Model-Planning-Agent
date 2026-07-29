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
from ..envs.vault import World, legal_actions
from .base import Agent


class RandomAgent(Agent):
    """Uniform over the actions that are well-formed from what it can see."""

    name = "random"

    def __init__(self, world: World, seed: int = 0):
        # The world is used only to rebuild the *visible* action set; the agent
        # never reads its hidden fields. Keeping the reference here rather than
        # threading a state through is the pragmatic choice for a floor agent.
        self._world = world
        self._rng = random.Random(seed)
        self._observation: Observation | None = None
        self._state = None

    def reset(self, observation: Observation) -> None:
        from ..envs.vault import initial_state

        self._observation = observation
        self._state = initial_state(self._world)

    def act(self) -> Action:
        options = legal_actions(self._state) if self._state is not None else []
        return self._rng.choice(options) if options else Action(MOVE, direction="north")

    def observe(self, action: Action, observation: Observation) -> None:
        from ..envs.vault import transition

        self._observation = observation
        if self._state is not None and not self._state.done:
            self._state = transition(self._state, action).state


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
