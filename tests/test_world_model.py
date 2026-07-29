"""Tests for prediction, parsing, scoring, and the isolation contract."""

from __future__ import annotations

import ast
import pathlib

import pytest

from wmp.backends import MockBackend
from wmp.envs import DROP, MOVE, TAKE, UNLOCK, Action, generate, make_family, transition
from wmp.envs.vault import initial_state
from wmp.ledger import WORLD_MODEL, CallLedger
from wmp.world_model import Belief, Prediction, Score
from wmp.world_model.base import (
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
    event_of,
    truth_of,
)
from wmp.world_model.llm import LLMWorldModel
from wmp.world_model.naive import NaiveWorldModel, StaticWorldModel
from wmp.world_model.prompts import build_prompt, parse_prediction


def belief_at(world, pos=None, inventory=(), message=""):
    from dataclasses import replace

    state = initial_state(world)
    if pos is not None:
        state = replace(state, pos=pos)
    state = replace(state, inventory=tuple(sorted(inventory)))
    return Belief(observation=state.observe(message)), state


# --- predictions and parsing -------------------------------------------------


def test_prediction_rejects_an_event_outside_the_vocabulary():
    # The closed vocabulary is what makes predictions mechanically scoreable;
    # letting a free-text event through would silently disable that.
    with pytest.raises(ValueError):
        Prediction(position=(1, 1), inventory=(), event="teleported", done=False)


@pytest.mark.parametrize(
    "text",
    [
        '{"position": [2, 3], "inventory": ["red"], "event": "moved", "done": false}',
        'Sure! Here is the result:\n```json\n{"position": [2,3], "inventory": ["red"],'
        ' "event": "moved", "done": false}\n```',
        '{"position": {"row": 2, "col": 3}, "inventory": ["a red key"], "event": "Moved",'
        ' "done": false}',
    ],
)
def test_parsing_survives_the_ways_models_actually_reply(text):
    world = generate(seed=1, tier="medium", family=make_family("t", "medium"))
    belief, _ = belief_at(world)
    guess = parse_prediction(text, belief, Action(MOVE, direction="north"))
    assert guess is not None
    assert guess.position == (2, 3)
    assert guess.inventory == ("red",)
    assert guess.event == MOVED


@pytest.mark.parametrize(
    "text",
    [
        "I think you would move north.",  # no JSON at all
        '{"position": [1, 2], "event": "wandered", "done": false}',  # event off-vocabulary
        '{"inventory": [], "event": "moved"}',  # no position to score
        "{not json at all}",
    ],
)
def test_unreadable_replies_return_none_rather_than_a_guess(text):
    # Substituting a fallback here would fold a formatting failure into the
    # accuracy number instead of reporting it as the separate rate it is.
    world = generate(seed=1, tier="medium", family=make_family("t", "medium"))
    belief, _ = belief_at(world)
    assert parse_prediction(text, belief, Action(MOVE, direction="north")) is None


def test_done_is_inferred_when_a_terminal_event_is_reported_without_it():
    world = generate(seed=1, tier="medium", family=make_family("t", "medium"))
    belief, _ = belief_at(world)
    guess = parse_prediction(
        '{"position": [1, 1], "inventory": [], "event": "escaped"}',
        belief,
        Action(MOVE, direction="north"),
    )
    assert guess is not None and guess.done is True


# --- the prompt must not leak the hidden rules -------------------------------


def test_the_cold_prompt_never_states_the_key_mapping_or_the_load_limit():
    """The line the whole experiment sits on.

    A prompt that mentions either would make the benchmark measure reading
    comprehension instead of dynamics learning.
    """
    world = generate(seed=2, tier="hard", family=make_family("t", "hard"))
    belief, state = belief_at(world, inventory=("red",))
    prompt = build_prompt(belief, Action(UNLOCK, direction="east", colour="red"))

    for key_colour, door_colour in world.key_to_door.items():
        assert f"{key_colour} key opens {door_colour}" not in prompt
    assert "load_limit" not in prompt
    assert f"carrying {world.load_limit}" not in prompt


def test_learned_rules_appear_in_the_prompt_when_the_belief_holds_them():
    world = generate(seed=2, tier="hard", family=make_family("t", "hard"))
    belief, _ = belief_at(world)
    informed = belief.remember("the red key opens blue doors")
    assert "the red key opens blue doors" in build_prompt(
        informed, Action(MOVE, direction="north")
    )


# --- ground-truth labelling ---------------------------------------------------


def test_event_of_labels_each_kind_of_transition():
    from dataclasses import replace

    world = generate(seed=3, tier="hard", family=make_family("t", "hard"))
    door_pos, door_colour = next(iter(world.doors.items()))
    right = next(k for k, d in world.key_to_door.items() if d == door_colour)
    wrong = next(k for k, d in world.key_to_door.items() if d != door_colour)

    def label(state, action):
        result = transition(state, action)
        return event_of(state, action, result.state, result.info)

    start = initial_state(world)
    assert label(start, Action(MOVE, direction="west")) == BLOCKED_WALL

    at_door = replace(start, pos=(door_pos[0], door_pos[1] - 1), inventory=(right, wrong))
    assert label(at_door, Action(MOVE, direction="east")) == BLOCKED_DOOR
    assert label(at_door, Action(UNLOCK, direction="east", colour=right)) == UNLOCK_SUCCESS
    assert label(at_door, Action(UNLOCK, direction="east", colour=wrong)) == UNLOCK_FAILED

    key_pos, key_colour = sorted(world.initial_items)[0]
    on_key = replace(start, pos=key_pos)
    assert label(on_key, Action(TAKE)) == TOOK_KEY
    assert label(replace(start, inventory=(right,)), Action(DROP, colour=right)) == DROPPED_KEY

    crack = min(world.cracked)
    loaded = replace(start, pos=(crack[0], crack[1] - 1), inventory=("red",) * world.load_limit)
    assert label(loaded, Action(MOVE, direction="east")) == COLLAPSED_EVENT

    light = replace(loaded, inventory=())
    assert label(light, Action(MOVE, direction="east")) == MOVED

    at_exit = replace(start, pos=(world.exit[0], world.exit[1] - 1))
    assert label(at_exit, Action(MOVE, direction="east")) == ESCAPED_EVENT


# --- the baselines ------------------------------------------------------------


def test_the_naive_prior_is_right_on_easy_unlocks_and_wrong_on_deranged_ones():
    """The control's whole value is that it is right for the right reason.

    If it were wrong on `easy` too, beating it would prove nothing about
    learning the mapping.
    """
    from dataclasses import replace

    model = NaiveWorldModel()
    for tier, expect_correct in (("easy", True), ("medium", False)):
        world = generate(seed=4, tier=tier, family=make_family("t", tier))
        door_pos, door_colour = next(iter(world.doors.items()))
        right = next(k for k, d in world.key_to_door.items() if d == door_colour)

        state = replace(
            initial_state(world), pos=(door_pos[0], door_pos[1] - 1), inventory=(right,)
        )
        belief = Belief(observation=state.observe(""))
        guess = model.predict(belief, Action(UNLOCK, direction="east", colour=right))
        assert (guess.event == UNLOCK_SUCCESS) is expect_correct


def test_the_naive_prior_walks_onto_cracked_floor_expecting_to_survive():
    # This is the assumption that gets a reactive agent killed on `hard`, and
    # the reason the LLM has headroom to beat the baseline at all.
    from dataclasses import replace

    world = generate(seed=4, tier="hard", family=make_family("t", "hard"))
    crack = min(world.cracked)
    state = replace(
        initial_state(world), pos=(crack[0], crack[1] - 1), inventory=("red",) * world.load_limit
    )
    guess = NaiveWorldModel().predict(
        Belief(observation=state.observe("")), Action(MOVE, direction="east")
    )
    assert guess.event == MOVED and guess.done is False


def test_the_naive_prior_knows_a_tile_holds_only_one_thing():
    # Visible from the observation, so the baseline must use it; otherwise the
    # LLM gets credit for reading the screen rather than modelling dynamics.
    from dataclasses import replace

    world = generate(seed=4, tier="medium", family=make_family("t", "medium"))
    key_pos, key_colour = sorted(world.initial_items)[0]
    other = next(c for c in ("red", "green", "blue") if c != key_colour)
    state = replace(initial_state(world), pos=key_pos, inventory=(other,))
    guess = NaiveWorldModel().predict(
        Belief(observation=state.observe("")), Action(DROP, colour=other)
    )
    assert guess.event == NOTHING


def test_the_static_model_predicts_that_nothing_ever_changes():
    world = generate(seed=4, tier="medium", family=make_family("t", "medium"))
    belief, state = belief_at(world, inventory=("red",))
    guess = StaticWorldModel().predict(belief, Action(MOVE, direction="east"))
    assert guess.position == state.pos and guess.inventory == ("red",) and guess.event == NOTHING


# --- the LLM model ------------------------------------------------------------


def test_the_llm_model_parses_replies_and_charges_the_ledger():
    ledger = CallLedger()
    backend = MockBackend(
        lambda p: '{"position": [1, 2], "inventory": [], "event": "moved", "done": false}',
        ledger=ledger,
    )
    model = LLMWorldModel(backend)
    world = generate(seed=5, tier="medium", family=make_family("t", "medium"))
    belief, _ = belief_at(world)

    guesses = model.predict_batch([(belief, Action(MOVE, direction="north"))] * 3)
    assert len(guesses) == 3 and all(g.position == (1, 2) for g in guesses)
    assert ledger.calls == 3
    assert ledger.by_stage()[WORLD_MODEL]["calls"] == 3


def test_an_unreadable_reply_becomes_a_zero_confidence_no_op_and_is_counted():
    """A planner cannot hold a hole, but the failure must stay visible.

    Zero confidence is what lets the planner discount the branch instead of
    trusting a fabricated one, and the counter is what keeps the failure out of
    the accuracy number and in its own column.
    """
    backend = MockBackend(lambda p: "I'm not sure what happens.")
    model = LLMWorldModel(backend)
    world = generate(seed=5, tier="medium", family=make_family("t", "medium"))
    belief, state = belief_at(world)

    guess = model.predict(belief, Action(MOVE, direction="north"))
    assert guess.confidence == 0.0
    assert guess.position == state.pos and guess.event == NOTHING
    assert model.unparseable == 1


# --- scoring ------------------------------------------------------------------


def test_score_counts_fields_independently_and_tracks_exact_match():
    truth = Prediction(position=(1, 1), inventory=("red",), event=MOVED, done=False)
    score = Score()
    score.add(truth, truth)
    score.add(truth, Prediction(position=(9, 9), inventory=("red",), event=MOVED, done=False))
    score.add(truth, None)

    assert score.n == 3
    assert score.exact == 1
    assert score.position == 1  # one right, one wrong position, one unparseable
    assert score.inventory == 2
    assert score.unparseable == 1
    assert score.by_event[MOVED] == [1, 3]


def test_inventory_comparison_ignores_ordering():
    truth = Prediction(position=(1, 1), inventory=("blue", "red"), event=MOVED, done=False)
    guess = Prediction(position=(1, 1), inventory=("red", "blue"), event=MOVED, done=False)
    score = Score()
    score.add(truth, guess)
    assert score.exact == 1


def test_truth_of_reads_the_real_transition():
    world = generate(seed=6, tier="medium", family=make_family("t", "medium"))
    state = initial_state(world)
    action = Action(MOVE, direction="west")
    truth = truth_of(state, action, transition(state, action))
    assert truth.position == state.pos and truth.event == BLOCKED_WALL and truth.done is False


# --- the isolation contract, enforced structurally ---------------------------

FORBIDDEN = {"Vault", "VaultState", "World", "transition", "Environment", "initial_state"}


def test_no_world_model_can_import_the_environments_dynamics():
    """The contract that makes every result in this project mean anything.

    A world model that can reach the true transition function is not a world
    model, and the failure is invisible in the numbers — it just looks like a
    very good model. Reviewing for it by eye does not scale past the first
    refactor, so it is checked mechanically here.

    `oracle.py` is the deliberate exception: it wraps the real dynamics to
    measure the planning ceiling, and is excluded from headline numbers.
    """
    package = pathlib.Path(__file__).resolve().parents[1] / "src" / "wmp" / "world_model"
    offenders: list[str] = []

    for path in sorted(package.glob("*.py")):
        if path.name == "oracle.py":
            continue
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                module = node.module or ""
                if module.endswith("envs.vault") or module.endswith("vault"):
                    offenders.append(f"{path.name}: from {module}")
                for alias in node.names:
                    if alias.name in FORBIDDEN:
                        offenders.append(f"{path.name}: imports {alias.name}")
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if "vault" in alias.name:
                        offenders.append(f"{path.name}: imports {alias.name}")

    assert not offenders, "world models must not reach the real dynamics: " + "; ".join(offenders)


def test_a_world_model_can_be_built_without_an_environment_in_scope():
    # The structural guard above is about imports; this one is about
    # construction. Neither model is handed a world, only a belief.
    world = generate(seed=7, tier="hard", family=make_family("t", "hard"))
    belief, _ = belief_at(world)
    for model in (NaiveWorldModel(), StaticWorldModel(), LLMWorldModel(MockBackend())):
        assert model.predict(belief, Action(MOVE, direction="north")) is not None
