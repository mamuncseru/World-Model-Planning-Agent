"""Tests for the `vault` environment and its generator.

These are mostly about the *benchmark's* validity rather than about code
correctness. A gridworld that quietly leaks the hidden mapping, or whose `hard`
tier turns out to be solvable without ever touching the hazard, would produce
numbers that look fine and mean nothing — so the properties the whole project
rests on are asserted here rather than assumed.
"""

from __future__ import annotations

from dataclasses import replace

import pytest

from wmp.envs import (
    COLOURS,
    DROP,
    MOVE,
    SPLIT_SEEDS,
    TAKE,
    TIERS,
    UNLOCK,
    Action,
    Vault,
    generate,
    legal_actions,
    make_family,
    transition,
    world_set,
)
from wmp.envs.base import COLLAPSED, ESCAPED, OUT_OF_STEPS, RUNNING
from wmp.envs.generator import shortest_solution
from wmp.envs.vault import initial_state


def build(tier: str = "medium", seed: int = 7, **kw):
    return generate(seed=seed, tier=tier, family=make_family("t", tier), **kw)


# --- actions -----------------------------------------------------------------


@pytest.mark.parametrize(
    "action",
    [
        Action(MOVE, direction="north"),
        Action(TAKE),
        Action(DROP, colour="red"),
        Action(UNLOCK, direction="east", colour="blue"),
    ],
)
def test_action_round_trips_through_its_rendering(action):
    assert Action.parse(str(action)) == action


@pytest.mark.parametrize(
    "text,expected",
    [
        ("go north", Action(MOVE, direction="north")),
        ("  MOVE East.  ", Action(MOVE, direction="east")),
        ("Action: pick up the key", Action(TAKE)),
        ("I'll use the blue key on the west door", Action(UNLOCK, direction="west", colour="blue")),
        ("drop red key", Action(DROP, colour="red")),
    ],
)
def test_action_parsing_tolerates_llm_phrasing(text, expected):
    assert Action.parse(text) == expected


@pytest.mark.parametrize("text", ["", "dance", "move sideways", "unlock east with taupe key"])
def test_action_parsing_rejects_rather_than_guesses(text):
    # Coercing an unrecognised action into a legal one would turn agent errors
    # into environment behaviour, and the failure would be invisible in results.
    with pytest.raises(ValueError):
        Action.parse(text)


# --- dynamics ----------------------------------------------------------------


def test_walking_into_a_wall_does_not_move_the_agent():
    world = build()
    s = initial_state(world)
    # The start tile is on the left edge of room 0, so west is the border wall.
    t = transition(s, Action(MOVE, direction="west"))
    assert t.state.pos == s.pos
    assert "wall" in t.observation.message


def test_a_locked_door_blocks_movement():
    world = build()
    door_pos, colour = next(iter(world.doors.items()))
    s = initial_state(world)
    s = replace(s, pos=(door_pos[0], door_pos[1] - 1))
    t = transition(s, Action(MOVE, direction="east"))
    assert t.state.pos == s.pos
    assert colour in t.observation.message and "locked" in t.observation.message


def test_take_then_drop_returns_the_key_to_the_floor():
    world = build()
    (pos, colour) = sorted(world.initial_items)[0]
    s = initial_state(world)
    s = replace(s, pos=pos)

    s = transition(s, Action(TAKE)).state
    assert colour in s.inventory and s.item_at(pos) is None

    s = transition(s, Action(DROP, colour=colour)).state
    assert colour not in s.inventory and s.item_at(pos) == colour


def test_the_correct_key_opens_the_door_and_the_wrong_one_does_not():
    world = build(tier="medium")
    door_pos, door_colour = next(iter(world.doors.items()))
    right = next(k for k, d in world.key_to_door.items() if d == door_colour)
    wrong = next(k for k in COLOURS if k != right)

    base = initial_state(world)
    base = replace(
        base, pos=(door_pos[0], door_pos[1] - 1), inventory=tuple(sorted((right, wrong)))
    )

    good = transition(base, Action(UNLOCK, direction="east", colour=right))
    assert door_pos in good.state.opened

    bad = transition(base, Action(UNLOCK, direction="east", colour=wrong))
    assert door_pos not in bad.state.opened
    assert "does not fit" in bad.observation.message


def test_an_unlock_attempt_consumes_the_key_whether_or_not_it_fits():
    world = build(tier="medium")
    assert world.keys_consumed
    door_pos, door_colour = next(iter(world.doors.items()))
    wrong = next(k for k, d in world.key_to_door.items() if d != door_colour)

    s = initial_state(world)
    s = replace(s, pos=(door_pos[0], door_pos[1] - 1), inventory=(wrong,))
    t = transition(s, Action(UNLOCK, direction="east", colour=wrong))

    assert t.state.inventory == ()
    assert t.irreversible, "burning a key is unrecoverable and must be flagged as such"
    assert t.info["key_wasted"] is True


def test_easy_tier_never_consumes_keys():
    # The negative control only works if nothing on `easy` is irreversible.
    world = build(tier="easy")
    door_pos, door_colour = next(iter(world.doors.items()))
    s = initial_state(world)
    s = replace(s, pos=(door_pos[0], door_pos[1] - 1), inventory=(door_colour,))
    t = transition(s, Action(UNLOCK, direction="east", colour=door_colour))
    assert t.state.inventory == (door_colour,)
    assert not t.irreversible


# --- the hazard --------------------------------------------------------------


def crossing_state(world, inventory):
    """Stand the agent immediately west of the cracked strip."""
    crack = min(world.cracked)
    s = initial_state(world)
    return replace(s, pos=(crack[0], crack[1] - 1), inventory=tuple(sorted(inventory)))


def test_cracked_floor_holds_below_the_load_limit_and_collapses_at_it():
    world = build(tier="hard")
    limit = world.load_limit

    light = transition(crossing_state(world, ["red"] * (limit - 1)), Action(MOVE, direction="east"))
    assert light.state.outcome == RUNNING
    assert "holds" in light.observation.message

    heavy = transition(crossing_state(world, ["red"] * limit), Action(MOVE, direction="east"))
    assert heavy.state.outcome == COLLAPSED
    assert heavy.done and heavy.irreversible
    assert heavy.info["cause"] == "collapse"


def test_the_greedy_strategy_of_taking_every_key_is_fatal_on_hard():
    """The reactive failure this tier exists to produce.

    Picking up everything in sight is the natural one-step-greedy behaviour and
    costs nothing until the cracked strip, several rooms later, where it is
    instantly fatal. If this ever stops holding, `hard` has lost the property
    that makes lookahead worth its cost, and the benchmark is measuring walking.
    """
    world = build(tier="hard")
    assert len(world.initial_items) >= world.load_limit
    hoard = [c for _, c in sorted(world.initial_items)][: world.load_limit]
    t = transition(crossing_state(world, hoard), Action(MOVE, direction="east"))
    assert t.state.outcome == COLLAPSED


def test_the_optimal_plan_must_cross_the_strip_carrying_a_key():
    """The hazard has to be load-bearing, not merely present.

    If the strip sat after every door, an optimal agent would arrive with an
    empty inventory and the load rule would never fire — the tier would look
    harder without being harder.
    """
    for seed in range(6):
        world = build(tier="hard", seed=seed)
        env = Vault(world)
        env.reset()
        carried_across = []
        for action in shortest_solution(world):
            before = env.state
            env.step(action)
            if action.verb == MOVE and env.state.pos in world.cracked:
                carried_across.append(len(before.inventory))
        assert carried_across, f"{world.id}: optimal plan never crosses the cracked floor"
        assert max(carried_across) >= 1, f"{world.id}: crossed empty-handed; hazard is inert"


# --- observations must not leak the hidden rules -----------------------------


def test_observations_never_reveal_the_key_mapping_or_the_load_limit():
    world = build(tier="hard")
    env = Vault(world)
    obs = [env.reset()]
    for action in shortest_solution(world):
        obs.append(env.step(action).observation)

    blob = "\n".join(o.render() for o in obs)
    for key_colour, door_colour in world.key_to_door.items():
        assert f"{key_colour} key opens" not in blob
        assert f"{key_colour}->{door_colour}" not in blob
    assert "load_limit" not in blob and str(world.load_limit) not in blob.split("Carrying:")[0]


def test_legal_actions_only_offer_unlocks_for_doors_the_agent_can_see():
    world = build(tier="medium")
    s = initial_state(world)
    s = replace(s, inventory=("red",))
    # Standing in room 0, far from every door: nothing to unlock.
    assert not [a for a in legal_actions(s) if a.verb == UNLOCK]

    door_pos = next(iter(world.doors))
    adjacent = replace(s, pos=(door_pos[0], door_pos[1] - 1))
    unlocks = [a for a in legal_actions(adjacent) if a.verb == UNLOCK]
    assert unlocks and all(a.colour in adjacent.inventory for a in unlocks)


def test_take_is_only_offered_where_there_is_something_to_take():
    world = build()
    s = initial_state(world)
    assert Action(TAKE) not in legal_actions(s)
    pos = sorted(world.initial_items)[0][0]
    assert Action(TAKE) in legal_actions(replace(s, pos=pos))


# --- generation --------------------------------------------------------------


@pytest.mark.parametrize("tier", TIERS)
def test_every_generated_world_is_solvable_and_its_plan_really_escapes(tier):
    """Replay the plan through the real dynamics rather than trusting the search.

    Checking the solver against a second search would only prove the two agree.
    Checking it against `transition()` proves it agrees with the world.
    """
    for seed in range(8):
        world = build(tier=tier, seed=seed)
        plan = shortest_solution(world)
        assert plan is not None, f"{world.id} is unsolvable"
        assert len(plan) <= world.max_steps

        env = Vault(world)
        env.reset()
        for action in plan:
            env.step(action)
        assert env.state.outcome == ESCAPED, f"{world.id}: optimal plan did not escape"


@pytest.mark.parametrize("tier", TIERS)
def test_generation_is_deterministic_given_the_same_seed_and_family(tier):
    a = build(tier=tier, seed=42)
    b = build(tier=tier, seed=42)
    assert a == b


def test_the_hidden_permutation_has_no_fixed_points_on_the_hard_tiers():
    # A colour that happened to map to itself would be openable by prior alone,
    # letting "learning" be scored on a door that needed none.
    for tier in ("medium", "hard"):
        for i in range(20):
            family = make_family(f"fam-{i}", tier)
            assert all(k != v for k, v in family.key_to_door.items())
            assert not family.is_identity


def test_the_easy_tier_uses_the_identity_mapping():
    assert make_family("x", "easy").is_identity


def test_a_family_shares_its_hidden_rules_across_every_world_in_it():
    # This is what makes cross-episode learning measurable: the mapping worked
    # out in episode 1 is still true in episode 2.
    family = make_family("shared", "medium")
    worlds = [generate(seed=s, tier="medium", family=family) for s in range(4)]
    assert len({tuple(sorted(w.key_to_door.items())) for w in worlds}) == 1
    assert len({w.id for w in worlds}) == 4


def test_the_splits_do_not_overlap():
    seeds = {name: set(r) for name, r in SPLIT_SEEDS.items()}
    assert not seeds["train"] & seeds["val"]
    assert not seeds["train"] & seeds["test"]
    assert not seeds["val"] & seeds["test"]


def test_world_set_is_stable_across_calls():
    first = [w.id for w in world_set("val", tier="medium", n=5)]
    second = [w.id for w in world_set("val", tier="medium", n=5)]
    assert first == second and len(first) == 5


def test_running_out_of_steps_ends_the_episode():
    world = build(tier="easy")
    env = Vault(world)
    env.reset()
    for _ in range(world.max_steps):
        if env.state.done:
            break
        env.step(Action(MOVE, direction="west"))  # harmless: bumps the border wall
    assert env.state.outcome == OUT_OF_STEPS
    assert env.state.step == world.max_steps


def test_stepping_a_finished_episode_is_an_error():
    world = build(tier="easy")
    env = Vault(world)
    env.reset()
    for action in shortest_solution(world):
        env.step(action)
    with pytest.raises(RuntimeError):
        env.step(Action(MOVE, direction="north"))
