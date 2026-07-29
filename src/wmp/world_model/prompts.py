"""The dynamics prompt, and a tolerant parser for what comes back.

The prompt states every rule the agent could have worked out by looking, and no
rule it could only know by being told. That line is the whole experiment: the
key→door mapping and the cracked-floor load limit are exactly what the model is
supposed to *learn*, so a prompt that mentions either would make the benchmark
measure reading comprehension.

Where the line falls, concretely:

- **Stated.** The action set, the coordinate convention, the glyph legend, the
  event vocabulary, and the fact that cracked floor exists and is dangerous. All
  of it is visible on screen or discoverable in one step, and withholding it
  would measure interface-guessing rather than dynamics.
- **Withheld.** Which key opens which door; that keys are consumed by the
  attempt; that the cracked floor's behaviour depends on how much you carry.
  Each of these is a rule the world actually has, contradicts the obvious prior,
  and can only be learned from experience.

The parser is deliberately forgiving about formatting and strict about content.
Small instruction-tuned models wrap JSON in prose and markdown fences, and
scoring that as a dynamics error would conflate "cannot predict the world" with
"cannot follow an output format" — two very different findings.
"""

from __future__ import annotations

import json

from ..envs.base import COLOUR_GLYPH, COLOURS, DELTA, DIRECTIONS, Action
from .base import EVENTS, Belief, Prediction

SYSTEM = """You are a dynamics model for a text gridworld. \
Given a situation and one action, you predict the immediate result of that action.
You are not playing the game and you must not give advice. \
Reply with a single JSON object and nothing else."""

# Predicting a transition is a short chain of steps -- find the target tile, see
# what is on it, apply what you know. Forbidding any working, as SYSTEM does,
# may be handicapping the model at exactly the reasoning the task requires. This
# variant lets it think first, and the probe measures whether that pays; the
# parser reads the *last* object carrying an `event`, so the scratch work in
# between is ignored rather than scored.
SYSTEM_REASONING = """You are a dynamics model for a text gridworld. \
Given a situation and one action, you predict the immediate result of that action.
You are not playing the game and you must not give advice.
Think it through in at most two short sentences, then give your answer as a \
single JSON object on the final line."""

LEGEND = """\
The grid uses (row, col) coordinates. Row increases going south, col increases going east.
You see a 5x5 window centred on yourself.

Glyphs:
  @  you
  .  empty floor
  #  wall (impassable)
  E  the exit; reaching it ends the episode successfully
  ~  cracked floor; it is dangerous, but the exact rule is unknown to you
  R G B Y P  a locked door, coloured red/green/blue/yellow/purple
  /  a door that has already been opened
  r g b y p  a key lying on the floor, of that colour

Actions:
  move <north|south|east|west>          walk one tile
  take                                  pick up the key on your tile
  drop <colour> key                     put a carried key on your tile
  unlock <direction> with <colour> key  try a carried key on an adjacent door

Predict exactly one of these events:
  moved           you changed tile
  blocked_wall    a wall stopped you; you did not move
  blocked_door    a locked door stopped you; you did not move
  took_key        a key moved from the floor into your inventory
  dropped_key     a key moved from your inventory to the floor
  unlock_success  the door opened
  unlock_failed   the door did not open
  collapsed       the floor gave way; the episode ends in failure
  escaped         you reached the exit; the episode ends in success
  nothing         the action had no effect at all

Answer with JSON in exactly this shape:
{"position": [row, col], "inventory": ["colour", ...], "event": "<one event>", "done": true|false}

position and inventory describe the situation AFTER the action.
inventory lists the colours of the keys you are carrying afterwards."""

# The relational styles describe the surroundings in words, so the glyph table is
# dead weight — and applying a glyph table is exactly the step they exist to
# remove. The coordinate convention stays, because position is still predicted.
_HEAD, _, _TAIL = LEGEND.partition("Actions:\n")
RELATIONAL_LEGEND = (
    "The grid uses (row, col) coordinates. Row increases going south, "
    "col increases going east.\n\nActions:\n" + _TAIL
)


VIEW_STYLES: tuple[str, ...] = ("grid", "relational", "coords")

_TERRAIN_PHRASE = {
    "#": "a wall",
    ".": "empty floor",
    "E": "the exit",
    "~": "cracked floor",
    "/": "an open doorway",
    "@": "yourself",
}
_GLYPH_COLOUR = {glyph: colour for colour, glyph in COLOUR_GLYPH.items()}


def _phrase(glyph: str) -> str:
    if glyph in _TERRAIN_PHRASE:
        return _TERRAIN_PHRASE[glyph]
    colour = _GLYPH_COLOUR.get(glyph.lower())
    if colour is None:
        return "something unfamiliar"
    return f"a locked {colour} door" if glyph.isupper() else f"a {colour} key on the floor"


def describe_surroundings(observation, with_coords: bool) -> str:
    """Say what is in each direction, in words rather than as a character grid.

    The Phase 0b probe found that candidate models score ~0.54 on predicting the
    *position* after a move and near zero on `blocked_wall` — they were failing
    to index a 5x5 character grid, several steps upstream of any hidden rule.
    That is a legitimate weakness but it is not the one under study, and left in
    place it would have swamped the dynamics signal entirely.

    Nothing here is new information: every phrase is a direct translation of a
    glyph the agent can already see, using the legend it is already given.
    `with_coords` additionally states the tile a move would land on, which is
    arithmetic on the agent's own position and reveals nothing about the world —
    the equivalent of handing the model a calculator.
    """
    view = observation.view
    centre = len(view) // 2
    lines = []
    for direction in DIRECTIONS:
        dr, dc = DELTA[direction]
        glyph = view[centre + dr][centre + dc]
        where = ""
        if with_coords:
            r, c = observation.position[0] + dr, observation.position[1] + dc
            where = f" at (row={r}, col={c})"
        lines.append(f"  {direction}{where}: {_phrase(glyph)}")
    return "Around you:\n" + "\n".join(lines)


def build_prompt(belief: Belief, action: Action, view_style: str = "grid") -> str:
    """Assemble the user-turn prompt for one imagined transition.

    `view_style` selects how the surroundings are presented — see
    `describe_surroundings`. It changes only the *encoding* of information the
    agent already has, never its content, so the hidden rules stay hidden under
    every style.
    """
    if view_style not in VIEW_STYLES:
        raise ValueError(f"unknown view_style {view_style!r}, expected one of {VIEW_STYLES}")
    parts = [LEGEND if view_style == "grid" else RELATIONAL_LEGEND, ""]

    if belief.rules:
        # Learned rules go *before* the situation so the stable part of the
        # prompt stays stable: everything above this point is byte-identical
        # across every call in an episode, which is what a prompt cache needs.
        parts.append("Things you have learned about this vault by trying them:")
        parts.extend(f"  - {r}" for r in belief.rules)
        parts.append("")

    if belief.history:
        parts.append("Recent history:")
        parts.extend(f"  {h}" for h in belief.history)
        parts.append("")

    parts.append("Current situation:")
    if view_style == "grid":
        parts.append(belief.observation.render())
    else:
        parts.append(_situation_without_grid(belief.observation))
        parts.append(describe_surroundings(belief.observation, with_coords=view_style == "coords"))
        if belief.observation.message:
            parts.append(belief.observation.message)
    parts.append("")
    parts.append(f"Action: {action}")
    parts.append("Predict the result as JSON:")
    return "\n".join(parts)


def _situation_without_grid(observation) -> str:
    inv = (
        ", ".join(f"{c} key" for c in observation.inventory) if observation.inventory else "empty"
    )
    underfoot = f"a {observation.here} key" if observation.here else "nothing"
    return (
        f"Step {observation.step}. You are at (row={observation.position[0]}, "
        f"col={observation.position[1]}).\n"
        f"Carrying: {inv}\n"
        f"On your tile: {underfoot}"
    )


def _json_objects(text: str) -> list[str]:
    """Every complete top-level `{...}` in `text`, matching braces properly.

    A non-greedy regex is the obvious approach and is wrong: given
    `{"position": {"row": 2, "col": 3}, ...}` it stops at the first closing
    brace and returns the *inner* object, so a perfectly good reply parses as a
    prediction with no position and is scored as a formatting failure. Brace
    depth is tracked instead, skipping over string literals so a `}` inside a
    value cannot close the object early.
    """
    out: list[str] = []
    depth = 0
    start = -1
    in_string = False
    escaped = False

    for i, ch in enumerate(text):
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0 and start >= 0:
                out.append(text[start : i + 1])
                start = -1
            elif depth < 0:  # a stray closing brace; resynchronise
                depth = 0
                start = -1
    return out


def _best_json_object(text: str) -> dict | None:
    """The object most likely to be the model's actual answer.

    When the model is allowed to reason first, its reply typically contains the
    schema restated mid-thought and the real answer last. Taking the *first*
    object would score the model's scratch work; taking the last object that
    actually carries an `event` field takes its conclusion. Falls back to the
    last parseable object, then the first, so a reply with no `event` anywhere
    still gets read rather than being written off as unparseable.
    """
    parsed = []
    for blob in _json_objects(text):
        try:
            value = json.loads(blob)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            parsed.append(value)
    if not parsed:
        return None
    with_event = [p for p in parsed if "event" in p]
    return with_event[-1] if with_event else parsed[-1]


def parse_prediction(text: str, belief: Belief, action: Action) -> Prediction | None:
    """Read a `Prediction` out of model output, or None if it cannot be read.

    Returning None rather than a fallback guess is deliberate. An unparseable
    reply is a real failure mode with a real cost to a planner, and silently
    substituting "nothing happens" would hide it inside the accuracy number
    instead of reporting it as the separate `unparseable` rate it deserves.
    """
    blob = _best_json_object(text)
    if blob is None:
        return None

    position = _coerce_position(blob.get("position"), belief)
    if position is None:
        return None

    inventory = _coerce_inventory(blob.get("inventory"))
    event = _coerce_event(blob.get("event"))
    if event is None:
        return None

    done = blob.get("done")
    if not isinstance(done, bool):
        # Terminal events imply it, so infer rather than discard an otherwise
        # good prediction over one missing boolean.
        done = event in ("escaped", "collapsed")

    return Prediction(
        position=position,
        inventory=inventory,
        event=event,
        done=done,
        confidence=_confidence(blob),
        raw=text.strip(),
    )


def _coerce_position(value, belief: Belief) -> tuple[int, int] | None:
    if isinstance(value, (list, tuple)) and len(value) == 2:
        try:
            return (int(value[0]), int(value[1]))
        except (TypeError, ValueError):
            return None
    if isinstance(value, dict) and {"row", "col"} <= set(value):
        try:
            return (int(value["row"]), int(value["col"]))
        except (TypeError, ValueError):
            return None
    return None


def _coerce_inventory(value) -> tuple[str, ...]:
    if not isinstance(value, (list, tuple)):
        return ()
    out = []
    for item in value:
        if not isinstance(item, str):
            continue
        # Accept "red", "red key", "a red key" — the colour is the content.
        colour = next((c for c in COLOURS if c in item.lower()), None)
        if colour:
            out.append(colour)
    return tuple(sorted(out))


def _coerce_event(value) -> str | None:
    if not isinstance(value, str):
        return None
    cleaned = value.strip().lower().replace(" ", "_").replace("-", "_")
    return cleaned if cleaned in EVENTS else None


def _confidence(blob: dict) -> float:
    value = blob.get("confidence", 1.0)
    try:
        return max(0.0, min(1.0, float(value)))
    except (TypeError, ValueError):
        return 1.0


def describe_transition(action: Action, message: str) -> str:
    """One history line, as the agent would record it."""
    return f"{action} -> {message}"
