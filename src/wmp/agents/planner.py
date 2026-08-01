"""The world-model planning agent: imagine, score, commit to one action.

Each turn it expands a beam of imagined action sequences through its world
model, scores where each one ends up, plays the **first action of the best
sequence**, and then throws the rest away and re-plans from what actually
happened. That last part is the point — a plan built on a model that is 86%
accurate per step is worth very little by step five, so the plan is treated as a
way of choosing *this* action rather than as a commitment.

Three things in the scoring do real work:

**Distance is measured over the agent's own map**, by breadth-first search
across tiles it has actually seen. Straight-line distance would route the agent
confidently through walls, and a heuristic that consulted the real layout would
be the isolation contract leaking in through the value function rather than
through the model.

**One goal is fixed per turn, not recomputed per leaf.** Until the exit has been
seen the agent heads for the frontier, and the frontier moves with it — so
"distance to the nearest unknown tile" is flat in every direction and the
planner has nothing to prefer. Fixing a target at the root gives the rollout a
gradient to descend; re-choosing it each turn keeps it responsive.

**Keys are valued by variety collected, never by how many are in hand.** The
agent has to be able to put keys down — the cracked strip cannot be crossed
otherwise — so anything that prices the current inventory deadlocks it one tile
short of the hazard. Counting distinct colours ever held rewards collection,
makes shedding free, and cannot be farmed by any sequence of actions.

**Risk is priced, not forbidden.** An imagined step that ends the episode badly
is penalised far more heavily than a wasted turn, and the penalty is scaled by
how confident the model was. A planner that treated a 30%-confident prediction
of disaster the same as a certain one would be paralysed; one that ignored
confidence entirely would walk into the hazard the model warned it about.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field, replace

from ..envs.base import COLOUR_GLYPH, DROP, Action, Observation
from ..world_model.base import (
    BLOCKED_DOOR,
    BLOCKED_WALL,
    COLLAPSED_EVENT,
    NOTHING,
    ESCAPED_EVENT,
    TOOK_KEY,
    UNLOCK_SUCCESS,
    UNSEEN,
    Belief,
    MapMemory,
    Prediction,
    WorldModel,
)
from .base import Agent, agent_actions

# Scoring weights. Escaping dominates everything, dying is worse than any
# recoverable mistake, and the rest are tie-breakers that only matter between
# branches that are otherwise equal.
W_ESCAPE = 100.0
W_COLLAPSE = -120.0
# Must exceed W_USEFUL_KEY. Opening a door consumes the key that opened it, so
# if holding a useful key were worth more than using it, the planner would carry
# it around admiring it -- which is exactly what happened at 12 against 18.
W_DOOR_OPENED = 25.0
W_KEY_COLOUR = 5.0
# A wasted turn is cheap but never free. Without this the planner is indifferent
# between bumping a wall and doing something, so whenever the value function
# goes flat it stalls in place rather than drifting somewhere new.
W_NOOP = -1.5
# A small standing cost per key *currently* carried, distinct from the reward
# for having collected a colour. Collecting is what the agent wants; carrying is
# what the cracked strip punishes. Without this the two are indistinguishable
# and putting a key down is never worth a step, so an agent that must shed load
# to cross shuffles in place instead. Kept small so it only breaks ties.
W_KEY_CARRIED = -0.75
# Retired in favour of an action rule (see `_droppable`). As a value term this
# has to outweigh everything else to change which key gets dropped, and at that
# size it also outweighs *using* the key -- the planner carried a useful key
# around rather than spending it on the door. A val sweep put the workable band
# at zero; the decision it was meant to inform is made in the action set instead.
W_USEFUL_KEY = 0.0
W_DISTANCE = -2.0
W_STEP = -0.2
# Future value is discounted so that reaching the same state sooner scores
# higher. Without it, "take the key then walk" and "walk then take the key" are
# exactly tied — both reach the same state in the same number of moves — and the
# planner flips between them every turn, walking back and forth over a key it
# never picks up. Discounting is what makes "sooner" mean something.
GAMMA = 0.9
# Losing the goal must be worse than being far from it. A small flat penalty is
# exploitable: at a distance of 4 or more, "goal unreachable" scores better than
# "goal reachable", so a deeper search learns to strand its own target rather
# than walk to it. Larger beams and horizons then make results *worse*, which is
# the signature of a value function the search can game.
W_GOAL_UNREACHABLE = -60.0

PASSABLE = {".", "~", "/", "E"}


@dataclass
class Node:
    """One imagined trajectory.

    `score` accumulates along the path (step costs and terminal bonuses);
    `estimate` is that plus the value of where the path currently stands. The
    beam must be ranked on `estimate`, not `score`: every non-terminal line of
    the same length carries the same accumulated cost, so ranking on `score`
    alone makes pruning arbitrary — it keeps whichever nodes happened to be
    generated first, and good deep lines are dropped by luck.
    """

    belief: Belief
    first_action: Action | None
    score: float = 0.0
    value: float = 0.0
    depth: int = 0
    dead: bool = False

    @property
    def estimate(self) -> float:
        return self.score


def reachable_distances(memory: MapMemory, start: tuple[int, int]) -> dict:
    """Steps from `start` to every tile the agent believes it can reach.

    Walks only over tiles known to be passable. Unseen tiles are *entered* — so
    they get a distance and can be aimed at — but not *passed through*, since
    the agent has no evidence about what lies beyond them.
    """
    known = memory.as_dict()
    distances = {start: 0}
    queue = deque([start])
    while queue:
        pos = queue.popleft()
        if known.get(pos, UNSEEN) == UNSEEN and pos != start:
            continue  # reachable, but nothing can be assumed past it
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nxt = (pos[0] + dr, pos[1] + dc)
            if nxt in distances:
                continue
            glyph = known.get(nxt, UNSEEN)
            if glyph in PASSABLE or glyph == UNSEEN or glyph.islower():
                distances[nxt] = distances[pos] + 1
                queue.append(nxt)
    return distances


GOAL_SWITCH_MARGIN = 6.0


def choose_goal(
    belief: Belief,
    previous: tuple[int, int] | None = None,
    margin: float = GOAL_SWITCH_MARGIN,
) -> tuple[int, int] | None:
    """Pick one tile to head for, and hold it for the whole search.

    Recomputing this at every imagined leaf is the obvious approach and does not
    work: as the agent walks toward the edge of what it has mapped, the frontier
    walks with it, so "distance to the nearest unknown tile" stays around the
    view radius no matter which way it goes. The value function is then flat, the
    planner has nothing to prefer, and it oscillates on the spot — which is
    exactly what the first version of this did, even with a perfect world model.

    Fixing one target at the root gives the rollout a gradient it can actually
    descend. The target is re-chosen every turn, so it still adapts as fast as
    the map does.

    Interest is a navigation heuristic and nothing more. It says *go and look at
    that*; it has no opinion on which key opens which door or whether the floor
    will hold — those are the hidden rules, and they stay the world model's job.
    That division is what keeps the comparison between world models meaningful:
    every planner variant navigates identically and differs only in what it
    believes about the rules.

    **`previous` gives the choice hysteresis, and it is not optional.** Worth is
    interest minus distance, so stepping toward one target makes it one point
    better and every other target one point worse — and when two are within a
    point of each other the winner alternates every turn. The agent then walks
    one step toward A, changes its mind, walks back toward B, and repeats until
    the clock runs out. That single effect accounted for essentially every
    non-success this planner had, *with a perfect world model*. Keeping the
    current target unless a rival beats it by a clear margin removes it.
    """
    known = belief.map.as_dict()
    distances = reachable_distances(belief.map, belief.observation.position)
    if not distances:
        return None

    holding = belief.observation.inventory
    here = belief.observation.position
    # A key is only worth a detour while some door is still known to be shut.
    # Once every door the agent has found is open, walking back for a key it has
    # no lock left to try beats exploring forward on raw interest alone — which
    # is how an agent that had just opened the last door on its route turned
    # round and went back across the cracked strip for a key it did not need.
    # Below the frontier's own interest, so in that state it presses on instead.
    locked_door_known = any(
        glyph.isupper() and glyph not in ("#", "E", UNSEEN) for glyph in known.values()
    )
    # ...but "no locked door known" also describes the opening seconds, before
    # any door has been seen at all. Demoting keys then makes the agent walk
    # straight past the ones at its feet to go sightseeing, and it has to come
    # all the way back once it finds the first door. Only demote them once a
    # door has actually been seen and every one of them is already open.
    any_door_seen = any(
        glyph == "/" or (glyph.isupper() and glyph not in ("#", "E", UNSEEN))
        for glyph in known.values()
    )
    key_interest = 25.0 if (locked_door_known or not any_door_seen) else 8.0

    best, best_worth = None, float("-inf")
    previous_worth = float("-inf")
    for pos, distance in distances.items():
        if pos == here:
            # Never target the tile already occupied. A goal at distance zero is
            # trivially optimal, so the planner would stand on it forever --
            # which is precisely what happened after a drop, when the key it had
            # just put down became the most attractive tile on the map.
            continue
        glyph = known.get(pos, UNSEEN)

        # Interest is the *maximum* over every category a tile qualifies for,
        # not the first one an if/elif chain happens to reach. A tile can be two
        # things at once, and the case that matters is the common one: the tile
        # beside the final door is also where the agent put a key down. Under a
        # chain it is classified as a key, rejected as one it has already held,
        # and never considered as a doorway at all -- so the only tile that could
        # advance the episode becomes invisible and the planner runs out of goals
        # entirely.
        interests = []
        if glyph == "E":
            interests.append(1000.0)
        if glyph == UNSEEN:
            interests.append(10.0)
        if glyph.islower() and glyph != "/":
            # New keys always pull; already-handled ones only once empty-handed,
            # so shedding load does not immediately re-attract the agent to what
            # it just put down.
            colour = next((c for c, g in COLOUR_GLYPH.items() if g == glyph), None)
            if colour is not None and colour not in holding:
                if not (holding and colour in belief.colours_ever_held):
                    interests.append(key_interest)
        if holding and _next_to_locked_door(known, pos):
            # Worth approaching only with something to try in hand.
            interests.append(40.0)
        if not interests:
            continue
        interest = max(interests)
        worth = interest - distance
        if pos == previous:
            previous_worth = worth
        if worth > best_worth:
            best, best_worth = pos, worth

    if previous_worth > float("-inf") and best_worth <= previous_worth + margin:
        return previous
    return best


def _next_to_locked_door(known: dict, pos: tuple[int, int]) -> bool:
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        glyph = known.get((pos[0] + dr, pos[1] + dc), UNSEEN)
        if glyph.isupper() and glyph not in ("#", "E", UNSEEN):
            return True
    return False


def value_of(
    belief: Belief,
    goal: tuple[int, int] | None,
    useful: frozenset = frozenset(),
) -> float:
    """How good this situation looks, using only what the agent knows."""
    known = belief.map.as_dict()
    score = W_KEY_COLOUR * len(belief.colours_ever_held)
    score += W_KEY_CARRIED * len(belief.observation.inventory)
    score += W_DOOR_OPENED * sum(1 for g in known.values() if g == "/")
    if useful & set(belief.observation.inventory):
        score += W_USEFUL_KEY

    if goal is None:
        return score
    distances = reachable_distances(belief.map, belief.observation.position)
    if goal not in distances:
        # The goal has become unreachable in imagination — usually because a
        # door the agent was heading for is now behind it. Treat it as neutral
        # rather than catastrophic; the next replan will pick a new target.
        return score + W_GOAL_UNREACHABLE
    return score + W_DISTANCE * distances[goal]


STALLED = (BLOCKED_WALL, BLOCKED_DOOR, NOTHING)


def terminal_bonus(prediction: Prediction) -> float:
    """Score the two outcomes that end the episode, and nothing else.

    Only terminal events belong here. Everything non-terminal — a key picked up,
    a door opened — changes the *state*, and `value_of` already prices that
    state. Rewarding both is not merely redundant, it is exploitable: an earlier
    version paid `W_KEY_HELD` for `took_key` while `value_of` was also counting
    the key in the inventory, which made drop-then-take a free loop. The planner
    duly found it and farmed the same key for the entire episode, with a
    *perfect* world model. Terminal events are the exception because a finished
    episode has no successor state for `value_of` to score.
    """
    if prediction.event == ESCAPED_EVENT:
        return W_ESCAPE
    if prediction.event == COLLAPSED_EVENT:
        # Scaled by confidence: a model that is unsure disaster awaits should
        # discourage the branch without vetoing it outright.
        return W_COLLAPSE * max(prediction.confidence, 0.25)
    if prediction.event in STALLED:
        # Not a state change, so `value_of` cannot price it -- a bumped wall
        # leaves the agent exactly where it was. Without an explicit cost the
        # planner is indifferent between doing nothing and doing something, and
        # whenever the value landscape goes flat it stands still until the clock
        # runs out. This is the one non-terminal event that has to be scored
        # here, precisely because it changes nothing.
        return W_NOOP
    return 0.0


class PlannerAgent(Agent):
    """Chooses actions by lookahead through a world model."""

    def __init__(
        self,
        model: WorldModel,
        *,
        beam: int = 5,
        horizon: int = 4,
        name: str | None = None,
    ):
        self.model = model
        self.beam = beam
        self.horizon = horizon
        self.name = name or f"planner(b={beam},h={horizon})"
        self.belief: Belief | None = None
        self._goal: tuple[int, int] | None = None
        self._expansions = 0
        self._predictions: list[Prediction] = []
        self._last_prediction: Prediction | None = None

    # --- agent interface -----------------------------------------------
    def reset(self, observation: Observation) -> None:
        self.belief = Belief(observation=observation, map=MapMemory().updated(observation))
        self._goal = None
        self._expansions = 0
        self._predictions = []
        self._last_prediction = None

    def act(self) -> Action:
        assert self.belief is not None
        action, prediction = self.plan(self.belief)
        self._last_prediction = prediction
        return action

    def observe(self, action: Action, observation: Observation) -> None:
        assert self.belief is not None
        self.belief = self.belief.observed(observation, note=f"{action} -> {observation.message}")

    @property
    def stats(self) -> dict:
        return {"expansions": self._expansions, "beam": self.beam, "horizon": self.horizon}

    # --- search ----------------------------------------------------------
    def plan(self, belief: Belief) -> tuple[Action, Prediction | None]:
        """Search forward and return the first action of the best sequence."""
        root_actions = agent_actions(belief.observation)
        if not root_actions:  # pragma: no cover - the action set is never empty
            from ..envs.base import MOVE

            return Action(MOVE, direction="north"), None

        goal = choose_goal(belief, previous=self._goal)
        self._goal = goal
        useful = frozenset(self.model.useful_keys(belief, _locked_door_colours(belief)))
        frontier = [Node(belief=belief, first_action=None, value=value_of(belief, goal, useful))]
        # Best total score of any imagined line that *starts* with a given
        # action, and the model's prediction for that opening step. Only the
        # opening step is kept, because it is the only one that will actually be
        # executed and therefore the only one worth checking against reality.
        best_score: dict[tuple, float] = {}
        opening_prediction: dict[tuple, Prediction] = {}

        for depth in range(self.horizon):
            requests: list[tuple[Node, Action]] = []
            for node in frontier:
                if node.dead:
                    continue
                for action in agent_actions(node.belief.observation):
                    if not _droppable(node.belief, action, useful):
                        continue
                    requests.append((node, action))
            if not requests:
                break

            predictions = self.model.predict_batch(
                [(node.belief, action) for node, action in requests]
            )
            self._expansions += len(requests)

            children: list[Node] = []
            for (node, action), prediction in zip(requests, predictions):
                first = node.first_action or action
                key = _key(first)
                if depth == 0:
                    opening_prediction[key] = prediction

                immediate = (
                    terminal_bonus(prediction)
                    + W_STEP
                    # An unconfident prediction makes the whole line less
                    # trustworthy, not just this step.
                    + (0.0 if prediction.confidence >= 0.5 else -2.0)
                )

                if prediction.done:
                    # A finished episode has no successor to hold value, so the
                    # potential drops to zero.
                    reward = immediate - node.value
                    total = node.score + (GAMMA**depth) * reward
                    children.append(Node(node.belief, first, total, 0.0, depth + 1, dead=True))
                else:
                    imagined = node.belief.imagine(action, prediction)
                    child_value = value_of(imagined, goal, useful)
                    # Potential-based shaping: the reward for a step is what it
                    # *changed*, not where it ended up. Scoring the leaf value
                    # directly makes every route to the same state score alike.
                    reward = immediate + (child_value - node.value)
                    total = node.score + (GAMMA**depth) * reward
                    children.append(Node(imagined, first, total, child_value, depth + 1))

                if total > best_score.get(key, float("-inf")):
                    best_score[key] = total

            # Keep the best few, but never let one promising opening crowd out
            # every alternative: a beam that collapses onto a single first move
            # stops being a search over choices at all.
            frontier = _prune(children, self.beam)

        chosen_key = max(best_score, key=best_score.get)
        chosen = next(a for a in root_actions if _key(a) == chosen_key)
        return chosen, opening_prediction.get(chosen_key)


def _droppable(belief: Belief, action: Action, useful: frozenset) -> bool:
    """Refuse to put down the last key that opens a door the agent has seen.

    Shedding load is otherwise colour-blind, and the payoff for having kept the
    right key lies past any horizon worth paying for: raising the horizon from
    four to eight changed the `hard` success rate not at all, because the search
    was not short-sighted, it was indifferent. The agent would cross the hazard
    perfectly, arrive at the final door, and be holding the wrong key.

    Expressed as an action rule rather than a value term on purpose. As a value
    term it has to outweigh every alternative to change the choice, and at that
    weight it also outweighs spending the key on the door it fits.
    """
    if action.verb != DROP or not useful:
        return True
    held_useful = useful & set(belief.observation.inventory)
    return not (action.colour in held_useful and len(held_useful) == 1)


def _locked_door_colours(belief: Belief) -> set:
    """Colours of every locked door the agent has seen and not yet opened."""
    out = set()
    for glyph in belief.map.as_dict().values():
        if glyph.isupper() and glyph not in ("#", "E", UNSEEN):
            colour = next((c for c, g in COLOUR_GLYPH.items() if g == glyph.lower()), None)
            if colour:
                out.add(colour)
    return out


def _key(action: Action) -> tuple:
    return (action.verb, action.direction, action.colour)


def _prune(children: list[Node], beam: int) -> list[Node]:
    """Best-first, with a *bounded* reservation for opening-move diversity.

    The reservation exists so one attractive opening cannot crowd every
    alternative out of the beam. But it has to be bounded, and an earlier
    version was not: it kept the best node per distinct opening and stopped,
    which — with as many distinct openings as beam slots — left exactly one
    surviving line per opening. That is not a beam search, it is a greedy
    rollout per opening move, and it cannot find any plan whose first step looks
    bad on its own.

    That is precisely the plan `hard` requires: drop a key, drop another, cross
    the cracked strip, then unlock. Every prefix of it looks worse than doing
    nothing, so only a real beam ever reaches the payoff.
    """
    alive = sorted((c for c in children if not c.dead), key=lambda n: n.estimate, reverse=True)

    reserved = max(1, beam // 2)
    kept: list[Node] = []
    taken: set[int] = set()
    seen_first: set[tuple] = set()

    for node in alive:
        if len(kept) >= reserved:
            break
        key = _key(node.first_action)
        if key not in seen_first:
            seen_first.add(key)
            taken.add(id(node))
            kept.append(node)

    for node in alive:
        if len(kept) >= beam:
            break
        if id(node) not in taken:
            kept.append(node)
    return kept
