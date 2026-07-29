"""Tests for the episode runner, the metric definitions, and agent-side event
derivation.

The metrics are asserted here rather than trusted because every headline number
in this project is computed by `summarise`. A subtly wrong definition — steps
averaged over failures, say — would not crash anything; it would just quietly
produce a flattering table.
"""

from __future__ import annotations

import json

import pytest

from wmp.agents import RandomAgent, ScriptedAgent, observed_event
from wmp.agents.base import Agent
from wmp.envs import MOVE, TAKE, UNLOCK, Action, Vault, generate, make_family
from wmp.envs.base import COLLAPSED, ESCAPED, OUT_OF_STEPS
from wmp.envs.generator import shortest_solution
from wmp.ledger import WORLD_MODEL, CallLedger
from wmp.runner import run_episode, run_suite, summarise
from wmp.world_model.base import (
    BLOCKED_DOOR,
    BLOCKED_WALL,
    ESCAPED_EVENT,
    MOVED,
    TOOK_KEY,
    UNLOCK_FAILED,
    UNLOCK_SUCCESS,
)


def build(tier="hard", seed=5):
    return generate(seed=seed, tier=tier, family=make_family("r", tier))


def optimal_agent(world):
    return ScriptedAgent(shortest_solution(world), name="optimal")


# --- episodes -----------------------------------------------------------------


@pytest.mark.parametrize("tier", ["easy", "medium", "hard"])
def test_the_optimal_plan_scores_a_success_with_no_excess_steps(tier):
    world = build(tier)
    result = run_episode(Vault(world), optimal_agent(world), world)
    assert result.success and result.outcome == ESCAPED
    assert result.steps == world.optimal_steps
    assert result.excess_steps == 0
    assert result.keys_wasted == 0


def test_a_failed_episode_reports_no_steps_to_goal():
    """Steps-to-goal is undefined on a failure and must not be reported as 0.

    Averaging a death at step 4 in as "4 steps to the goal" would make a lethal
    agent look like a fast one — the single easiest way to produce a flattering
    table by accident.
    """
    world = build("hard")
    walk_into_wall = ScriptedAgent(
        [Action(MOVE, direction="west")] * world.max_steps, name="stuck"
    )
    result = run_episode(Vault(world), walk_into_wall, world)
    assert not result.success
    assert result.outcome == OUT_OF_STEPS
    assert result.excess_steps is None


def test_hoarding_keys_and_crossing_the_cracked_strip_is_recorded_as_a_death():
    world = build("hard")
    plan = []
    taken = 0
    state_plan = shortest_solution(world)
    from wmp.envs.vault import initial_state, transition

    state = initial_state(world)
    for action in state_plan:
        if state.item_at(state.pos) is not None:
            plan.append(Action(TAKE))
            state = transition(state, Action(TAKE)).state
            taken += 1
        if action.verb == "drop":
            continue
        plan.append(action)
        state = transition(state, action).state
        if state.done:
            break
    assert taken > 0

    result = run_episode(Vault(world), ScriptedAgent(plan, name="hoarder"), world)
    assert result.outcome == COLLAPSED and result.died and not result.success


def test_wasted_keys_are_counted():
    world = build("medium")
    door_pos, door_colour = next(iter(world.doors.items()))
    wrong = next(k for k, d in world.key_to_door.items() if d != door_colour)
    key_pos = next(p for p, c in world.initial_items if c == wrong)

    # Walk to the wrong key, take it, walk to the door, and try it.
    from wmp.envs.vault import initial_state

    start = initial_state(world).pos
    plan: list[Action] = []
    plan += _walk(start, key_pos)
    plan.append(Action(TAKE))
    plan += _walk(key_pos, (door_pos[0], door_pos[1] - 1))
    plan.append(Action(UNLOCK, direction="east", colour=wrong))

    result = run_episode(Vault(world), ScriptedAgent(plan, name="waster"), world)
    assert result.keys_wasted == 1


def _walk(start, end):
    """Manhattan path: rows first, then columns. Only used inside room 0."""
    actions = []
    r, c = start
    while r != end[0]:
        actions.append(Action(MOVE, direction="south" if end[0] > r else "north"))
        r += 1 if end[0] > r else -1
    while c != end[1]:
        actions.append(Action(MOVE, direction="east" if end[1] > c else "west"))
        c += 1 if end[1] > c else -1
    return actions


# --- metrics ------------------------------------------------------------------


def test_summarise_averages_steps_over_successes_only():
    world = build("easy")
    results = [
        run_episode(Vault(world), optimal_agent(world), world),
        run_episode(
            Vault(world),
            ScriptedAgent([Action(MOVE, direction="west")] * world.max_steps, name="stuck"),
            world,
        ),
    ]
    stats = summarise(results)
    assert stats["episodes"] == 2
    assert stats["success_rate"] == 0.5
    assert stats["timeout_rate"] == 0.5
    # The failure contributed 60-odd steps but must not drag the average.
    assert stats["steps_mean_on_success"] == world.optimal_steps
    assert stats["excess_steps_mean_on_success"] == 0


def test_summarise_handles_a_run_with_no_successes():
    world = build("easy")
    stuck = run_episode(
        Vault(world),
        ScriptedAgent([Action(MOVE, direction="west")] * world.max_steps, name="stuck"),
        world,
    )
    stats = summarise([stuck])
    assert stats["success_rate"] == 0.0
    assert stats["steps_mean_on_success"] is None


def test_summarise_of_nothing_is_not_a_crash():
    assert summarise([]) == {"episodes": 0}


def test_the_ledger_attributes_spend_to_the_episode_that_caused_it():
    world = build("easy")
    ledger = CallLedger()

    class Spender(ScriptedAgent):
        def act(self):
            ledger.charge(WORLD_MODEL, prompt_tokens=10, completion_tokens=5, calls=1)
            return super().act()

    result = run_episode(
        Vault(world), Spender(shortest_solution(world), name="spender"), world, ledger=ledger
    )
    assert result.llm_calls == world.optimal_steps
    assert result.llm_tokens == world.optimal_steps * 15


# --- suites -------------------------------------------------------------------


def test_run_suite_writes_one_json_line_per_episode(tmp_path):
    worlds = [build("medium", seed=s) for s in range(3)]
    log = tmp_path / "run.jsonl"
    results = run_suite(worlds, lambda w, i: optimal_agent(w), log_path=log)

    lines = [json.loads(line) for line in log.read_text().splitlines()]
    assert len(lines) == len(results) == 3
    assert [line["world_id"] for line in lines] == [w.id for w in worlds]
    assert all(line["success"] for line in lines)


def test_run_suite_plays_worlds_in_the_given_order():
    """Order is the episode order within a family, and learning shows up in it.

    Shuffling would average a learning curve into a flat number.
    """
    worlds = [build("medium", seed=s) for s in range(4)]
    seen: list[str] = []
    run_suite(worlds, lambda w, i: optimal_agent(w), on_result=lambda i, r: seen.append(r.world_id))
    assert seen == [w.id for w in worlds]


def test_the_random_agent_is_a_floor_not_a_contender():
    world = build("hard")
    results = [
        run_episode(Vault(world), RandomAgent(world, seed=s), world) for s in range(10)
    ]
    assert summarise(results)["success_rate"] < 0.2


# --- agent-side event derivation ---------------------------------------------


def test_the_agent_derives_events_from_observations_alone():
    """The agent must not need the scorer's privileged label.

    Handing it `event_of` would give it a supervision signal the real task does
    not provide, and every learning result after that would be measuring the
    handout rather than the learning.
    """
    world = build("hard")
    env = Vault(world)
    before = env.reset()

    result = env.step(Action(MOVE, direction="west"))
    assert observed_event(before, Action(MOVE, direction="west"), result.observation) in (
        BLOCKED_WALL,
        MOVED,
    )

    env2 = Vault(world)
    before = env2.reset()
    seen = set()
    for action in shortest_solution(world):
        result = env2.step(action)
        seen.add(observed_event(before, action, result.observation))
        before = result.observation
    assert {MOVED, TOOK_KEY, UNLOCK_SUCCESS, ESCAPED_EVENT} <= seen


def test_the_agent_can_tell_a_failed_unlock_from_a_successful_one():
    from dataclasses import replace

    from wmp.envs.vault import initial_state, transition

    world = build("medium")
    door_pos, door_colour = next(iter(world.doors.items()))
    right = next(k for k, d in world.key_to_door.items() if d == door_colour)
    wrong = next(k for k, d in world.key_to_door.items() if d != door_colour)

    state = replace(
        initial_state(world),
        pos=(door_pos[0], door_pos[1] - 1),
        inventory=tuple(sorted((right, wrong))),
    )
    before = state.observe("")

    good = Action(UNLOCK, direction="east", colour=right)
    assert observed_event(before, good, transition(state, good).observation) == UNLOCK_SUCCESS

    bad = Action(UNLOCK, direction="east", colour=wrong)
    assert observed_event(before, bad, transition(state, bad).observation) == UNLOCK_FAILED


def test_the_agent_can_tell_a_wall_from_a_locked_door():
    from dataclasses import replace

    from wmp.envs.vault import initial_state, transition

    world = build("medium")
    door_pos = next(iter(world.doors))
    state = replace(initial_state(world), pos=(door_pos[0], door_pos[1] - 1))
    before = state.observe("")
    action = Action(MOVE, direction="east")
    assert observed_event(before, action, transition(state, action).observation) == BLOCKED_DOOR
