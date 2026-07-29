"""Tests for map memory and imagined belief updates.

These matter because multi-step lookahead is only sound if imagined steps use
nothing the agent did not already know. `Belief.imagine` is where that could
quietly break — it would be easy, and invisible in the results, for an imagined
rollout to start reading tiles the agent has never seen.
"""

from __future__ import annotations

from dataclasses import replace

from wmp.envs import MOVE, TAKE, UNLOCK, Action, Vault, generate, make_family
from wmp.envs.generator import shortest_solution
from wmp.envs.vault import initial_state
from wmp.world_model.base import (
    DROPPED_KEY,
    MOVED,
    TOOK_KEY,
    UNLOCK_SUCCESS,
    UNSEEN,
    Belief,
    MapMemory,
    Prediction,
)


def world(tier="hard", seed=11):
    return generate(seed=seed, tier=tier, family=make_family("b", tier))


def fresh_belief(w, **changes):
    state = replace(initial_state(w), **changes)
    obs = state.observe("You are in the vault.")
    return Belief(observation=obs, map=MapMemory().updated(obs)), state


# --- map memory ---------------------------------------------------------------


def test_the_map_records_what_the_view_showed():
    w = world()
    belief, state = fresh_belief(w)
    radius = w.view_radius
    r0, c0 = state.pos
    for dr in range(-radius, radius + 1):
        for dc in range(-radius, radius + 1):
            pos = (r0 + dr, c0 + dc)
            if (dr, dc) == (0, 0):
                continue
            assert belief.map.glyph(pos) == state.glyph(pos)


def test_the_agents_own_tile_is_recorded_from_what_it_knows_is_underfoot():
    # `@` occludes the centre of the view, so without this the agent forgets
    # every tile it has ever stood on — including keys it walked over.
    w = world()
    key_pos, key_colour = sorted(w.initial_items)[0]
    belief, _ = fresh_belief(w, pos=key_pos)
    assert belief.map.glyph(key_pos) == key_colour[0]


def test_tiles_never_seen_read_as_unknown():
    w = world()
    belief, _ = fresh_belief(w)
    assert belief.map.glyph((0, w.width - 1)) == UNSEEN


def test_view_at_reconstructs_a_window_from_memory():
    w = world()
    belief, state = fresh_belief(w)
    view = belief.map.view_at(state.pos, w.view_radius)
    assert view[w.view_radius][w.view_radius] == "@"
    assert len(view) == 2 * w.view_radius + 1


def test_walking_the_optimal_plan_builds_a_map_that_agrees_with_the_world():
    """End-to-end: memory must never contradict what was actually on screen."""
    w = world()
    env = Vault(w)
    obs = env.reset()
    belief = Belief(observation=obs, map=MapMemory().updated(obs))
    for action in shortest_solution(w):
        result = env.step(action)
        belief = belief.observed(result.observation)

    for pos, glyph in belief.map.cells:
        if glyph == UNSEEN:
            continue
        # Doors the agent opened read as `/` in memory and in the world alike.
        assert glyph == env.state.glyph(pos) or pos in env.state.opened


def test_history_is_trimmed_so_the_prompt_cannot_grow_without_bound():
    from wmp.world_model.base import HISTORY_LIMIT

    w = world()
    belief, state = fresh_belief(w)
    for i in range(HISTORY_LIMIT * 2):
        belief = belief.observed(state.observe(f"step {i}"), note=f"note {i}")
    assert len(belief.history) == HISTORY_LIMIT
    assert belief.history[-1] == f"note {HISTORY_LIMIT * 2 - 1}"


# --- imagined steps -----------------------------------------------------------


def test_imagining_a_take_empties_the_tile_so_it_cannot_be_taken_twice():
    w = world()
    key_pos, key_colour = sorted(w.initial_items)[0]
    belief, _ = fresh_belief(w, pos=key_pos)
    assert belief.observation.here == key_colour

    after = belief.imagine(
        Action(TAKE),
        Prediction(position=key_pos, inventory=(key_colour,), event=TOOK_KEY, done=False),
    )
    assert after.observation.here is None
    assert after.map.glyph(key_pos) == "."


def test_imagining_a_drop_puts_the_key_back_on_the_map():
    w = world()
    belief, state = fresh_belief(w, inventory=("red",))
    after = belief.imagine(
        Action("drop", colour="red"),
        Prediction(position=state.pos, inventory=(), event=DROPPED_KEY, done=False),
    )
    assert after.observation.here == "red"
    assert after.map.glyph(state.pos) == "r"


def test_imagining_a_successful_unlock_opens_the_door_in_memory():
    w = world()
    door_pos, _ = next(iter(w.doors.items()))
    belief, _ = fresh_belief(w, pos=(door_pos[0], door_pos[1] - 1), inventory=("red",))
    after = belief.imagine(
        Action(UNLOCK, direction="east", colour="red"),
        Prediction(position=belief.position, inventory=(), event=UNLOCK_SUCCESS, done=False),
    )
    assert after.map.glyph(door_pos) == "/"


def test_imagining_a_move_onto_a_remembered_key_notices_it_underfoot():
    w = world()
    key_pos, key_colour = sorted(w.initial_items)[0]
    neighbour = (key_pos[0], key_pos[1] - 1)
    belief, _ = fresh_belief(w, pos=neighbour)
    after = belief.imagine(
        Action(MOVE, direction="east"),
        Prediction(position=key_pos, inventory=(), event=MOVED, done=False),
    )
    assert after.observation.here == key_colour
    assert after.position == key_pos


def test_an_imagined_rollout_only_ever_sees_tiles_the_agent_had_already_seen():
    """The isolation contract, applied to depth rather than breadth.

    A planner that imagines three steps ahead must not learn anything about the
    world in the process. If it could, deep rollouts would silently become free
    exploration and the whole comparison against a reactive agent would be
    measuring cheating.
    """
    w = world()
    belief, _ = fresh_belief(w)
    known_at_start = set(belief.map.as_dict())

    for step in range(4):
        prediction = Prediction(
            position=(belief.position[0], belief.position[1] + 1),
            inventory=belief.inventory,
            event=MOVED,
            done=False,
        )
        belief = belief.imagine(Action(MOVE, direction="east"), prediction)
        # Imagining may *edit* known tiles, but must never add new ones.
        assert set(belief.map.as_dict()) == known_at_start, f"map grew at imagined step {step}"


def test_imagining_past_the_edge_of_memory_reports_unknown_rather_than_guessing():
    w = world()
    belief, _ = fresh_belief(w)
    far = (belief.position[0], belief.position[1] + 6)
    after = belief.imagine(
        Action(MOVE, direction="east"),
        Prediction(position=far, inventory=(), event=MOVED, done=False),
    )
    glyphs = {g for row in after.observation.view for g in row}
    assert UNSEEN in glyphs, "beyond what it has seen, the agent must admit ignorance"
