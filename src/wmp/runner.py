"""Running episodes and recording what happened.

One loop, used by every agent, so a comparison between them cannot be an
artefact of two different loops. The runner also owns the metric definitions:
if each agent computed its own success rate, "success" would quietly come to
mean slightly different things in different rows of the results table.

Failure is recorded by *kind*, not just as "not a success". An agent that dies
on cracked floor, one that burns the key it needed three rooms later, and one
that simply wanders until the clock runs out have all failed, and they have
failed for reasons that call for completely different fixes. Collapsing them
into one number would hide exactly the effect this project is trying to measure.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

from .agents.base import Agent, Step, observed_event
from .envs.base import COLLAPSED, ESCAPED, OUT_OF_STEPS, Environment
from .envs.vault import Vault, World
from .ledger import CallLedger


@dataclass
class EpisodeResult:
    """Everything one episode is worth reporting."""

    world_id: str
    tier: str
    family: str
    agent: str
    outcome: str
    steps: int
    optimal_steps: int
    reward: float
    keys_wasted: int
    llm_calls: int
    llm_tokens: int
    agent_stats: dict = field(default_factory=dict)
    trajectory: list[dict] = field(default_factory=list)

    @property
    def success(self) -> bool:
        return self.outcome == ESCAPED

    @property
    def died(self) -> bool:
        return self.outcome == COLLAPSED

    @property
    def timed_out(self) -> bool:
        return self.outcome == OUT_OF_STEPS

    @property
    def excess_steps(self) -> int | None:
        """Steps beyond optimal, on successes only.

        `None` on failure rather than a large number: a run that died at step 4
        did not take "4 steps to the goal", and averaging it in as if it did
        would make a lethal agent look fast. Steps-to-goal is only defined where
        the goal was reached, and the success rate is always reported next to it.
        """
        return self.steps - self.optimal_steps if self.success else None

    def to_dict(self, with_trajectory: bool = True) -> dict:
        blob = asdict(self)
        blob["success"] = self.success
        blob["died"] = self.died
        blob["timed_out"] = self.timed_out
        blob["excess_steps"] = self.excess_steps
        if not with_trajectory:
            blob.pop("trajectory")
        return blob


def run_episode(
    env: Environment,
    agent: Agent,
    world: World,
    *,
    ledger: CallLedger | None = None,
    keep_trajectory: bool = True,
) -> EpisodeResult:
    """Play one episode to termination."""
    mark = ledger.mark() if ledger is not None else 0
    observation = env.reset()
    agent.reset(observation)

    steps: list[Step] = []
    total_reward = 0.0
    keys_wasted = 0

    while not observation.done:
        action = agent.act()
        before = observation
        result = env.step(action)
        observation = result.observation
        total_reward += result.reward
        if result.info.get("key_wasted"):
            keys_wasted += 1

        agent.observe(action, observation)
        if keep_trajectory:
            steps.append(
                Step(
                    action=action,
                    observation=observation,
                    event=observed_event(before, action, observation),
                )
            )

    spend = ledger.since(mark) if ledger is not None else CallLedger()
    return EpisodeResult(
        world_id=world.id,
        tier=world.tier,
        family=world.family,
        agent=agent.name,
        outcome=observation.outcome,
        steps=observation.step,
        optimal_steps=world.optimal_steps,
        reward=round(total_reward, 4),
        keys_wasted=keys_wasted,
        llm_calls=spend.calls,
        llm_tokens=spend.total_tokens,
        agent_stats=dict(agent.stats),
        trajectory=[
            {"action": str(s.action), "event": s.event, **s.observation.to_dict()} for s in steps
        ],
    )


def run_suite(
    worlds: Sequence[World],
    make_agent,
    *,
    ledger: CallLedger | None = None,
    log_path: Path | None = None,
    keep_trajectory: bool = False,
    on_result=None,
) -> list[EpisodeResult]:
    """Play every world in order, appending one JSON line per episode.

    Worlds are played **in the order given**, and for a family that order is the
    episode order. That matters: the hidden rules are constant within a family,
    so an agent that learns is supposed to do better on the later worlds, and
    shuffling would average that curve away into a single flat number.

    `make_agent` is a factory rather than an agent so that per-episode state is
    genuinely fresh while anything meant to persist across episodes — the rule
    memory — is carried deliberately by the caller rather than by accident.
    """
    results: list[EpisodeResult] = []
    handle = None
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        handle = log_path.open("w")

    try:
        for index, world in enumerate(worlds):
            agent = make_agent(world, index)
            result = run_episode(
                Vault(world), agent, world, ledger=ledger, keep_trajectory=keep_trajectory
            )
            results.append(result)
            if handle is not None:
                handle.write(json.dumps(result.to_dict(keep_trajectory)) + "\n")
                handle.flush()
            if on_result is not None:
                on_result(index, result)
    finally:
        if handle is not None:
            handle.close()
    return results


def summarise(results: Iterable[EpisodeResult]) -> dict:
    """Headline metrics over a set of episodes.

    Steps are averaged over successes only, and the count of successes is
    reported alongside so the average can never be read without it.
    """
    rows = list(results)
    if not rows:
        return {"episodes": 0}

    wins = [r for r in rows if r.success]
    return {
        "episodes": len(rows),
        "success_rate": len(wins) / len(rows),
        "died_rate": sum(r.died for r in rows) / len(rows),
        "timeout_rate": sum(r.timed_out for r in rows) / len(rows),
        "keys_wasted_per_episode": sum(r.keys_wasted for r in rows) / len(rows),
        "steps_mean_on_success": (sum(r.steps for r in wins) / len(wins)) if wins else None,
        "excess_steps_mean_on_success": (
            (sum(r.excess_steps for r in wins) / len(wins)) if wins else None
        ),
        "llm_calls_per_episode": sum(r.llm_calls for r in rows) / len(rows),
        "llm_tokens_per_episode": sum(r.llm_tokens for r in rows) / len(rows),
    }
