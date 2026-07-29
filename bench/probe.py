"""Phase 0b probe: can any candidate LLM predict this world well enough to plan?

The whole project rests on one assumption, and this script exists to test it
before anything is built on top. A planner's quality is bounded by its model's
accuracy, so a model that cannot predict a transition is not a slow planner, it
is a broken premise — and that is much cheaper to discover now than in Phase 6.

Four conditions are measured on identical data, and the interesting numbers are
the *gaps* between them, not any one of them alone:

  static    predicts nothing ever changes. The zero point. Without it, "70%
            inventory accuracy" is unreadable, because most actions leave the
            inventory alone and the trivial answer already scores well.
  naive     the pretrained prior, hard-coded: walls block, red opens red, keys
            are reusable, cracked floor is scenery. Right on `easy`, wrong on
            the rest. **The bar that matters** — an LLM that cannot beat a dozen
            if-statements has contributed nothing.
  cold      the LLM with an empty rule memory. Its actual prior.
  informed  the LLM *told* the hidden rules outright. The ceiling on what any
            amount of learning could reach, since Phase 5 can at best discover
            what this condition is handed.

Two gaps carry the result. `cold` − `naive` says whether the language model adds
anything over hard-coded priors. `informed` − `cold` is the headroom learning
has to work with: if it is near zero, the model cannot use what it learns and
Phase 5 is dead on arrival regardless of how good the rule induction is.

Usage:
    python bench/probe.py --backend mock                       # offline sanity check
    python bench/probe.py --backend hf --models Qwen/Qwen2.5-7B-Instruct
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from wmp.envs import DROP, TAKE, TIERS, Action, generate, legal_actions, make_family, transition
from wmp.envs.base import RUNNING
from wmp.envs.generator import shortest_solution
from wmp.envs.vault import World, initial_state
from wmp.ledger import CallLedger
from wmp.world_model import Belief, Prediction, Score, WorldModel, truth_of
from wmp.world_model.factored import FactoredWorldModel
from wmp.world_model.naive import NaiveWorldModel, StaticWorldModel
from wmp.world_model.oracle import OracleRules
from wmp.world_model.rules import PriorRules, RulePredictor


# How many opportunistic-pickup variants of the optimal route to walk. Level 0
# is the optimal plan itself; each further level hoards one more key, so the
# cracked strip is approached under a spread of loads spanning both sides of the
# limit rather than only the one an optimal agent happens to arrive with.
HOARD_LEVELS = 4


class PerWorldOracleRules(RulePredictor):
    """Routes each hidden question to the rules of the world it came from.

    The probe mixes samples from 60 worlds across three tiers, each with its own
    permutation and load limit, so a single-world oracle would be wrong for
    almost every sample. Beliefs do not carry a world id -- deliberately, since
    that is not something an agent knows -- so the mapping is stashed alongside
    the sample and looked up by identity here.

    Probe-only scaffolding. The planner uses the plain per-episode oracle.
    """

    name = "oracle"

    def __init__(self, by_belief: dict[int, OracleRules]):
        self.by_belief = by_belief

    def answer(self, items):
        out = []
        for belief, query in items:
            out.extend(self.by_belief[id(belief)].answer([(belief, query)]))
        return out


@dataclass(frozen=True)
class Sample:
    """One (situation, action) pair with the transition that really followed."""

    world_id: str
    tier: str
    belief: Belief
    action: Action
    truth: Prediction


def informed_rules(world: World) -> tuple[str, ...]:
    """State the hidden rules in plain language, for the ceiling condition.

    Only rules that are actually *in play* in this world are listed. Reciting
    the mapping for a colour whose door does not appear would pad the prompt
    with irrelevant text and make the ceiling look worse than it is for reasons
    that have nothing to do with dynamics.
    """
    present = set(world.doors.values())
    rules = [
        f"the {key} key opens {door} doors"
        for key, door in world.key_to_door.items()
        if door in present
    ]
    if world.keys_consumed:
        rules.append("an unlock attempt destroys the key, whether or not it fitted")
    else:
        rules.append("keys are not used up; you keep them after unlocking")
    if world.cracked:
        rules.append(
            f"stepping onto cracked floor (~) while carrying {world.load_limit} or more "
            "keys makes it collapse and ends the episode; carrying fewer is safe"
        )
    return tuple(rules)


def collect_states(world: World, rollouts: int, rng: random.Random):
    """Situations an agent could plausibly be in, with the message that led there.

    Three sources, because no one of them covers the events that matter.

    The **optimal plan** supplies competent play — successful unlocks, a safe
    crossing of the cracked strip — but never bumps a wall or burns a key.

    **Random rollouts** supply the mistakes, but they almost never get past the
    first door (that needs the right key by luck), so they only ever explore the
    opening room.

    **Hoarding trajectories** cover the gap, and they are the important ones.
    Each walks the optimal route while opportunistically picking up the first
    `k` keys it steps on and never dropping anything — the natural one-step
    behaviour. Sweeping `k` produces arrivals at the cracked strip under a range
    of loads, some of which collapse and some of which do not, so the dataset
    contains the hazard firing *and* not firing from otherwise identical
    positions. Without these the dataset holds no `collapsed` transitions at
    all, and the probe would report a confident accuracy for a model that was
    never asked about the single event the benchmark turns on.
    """
    states: list[tuple] = []

    def replay(actions, extra_takes: int = 0):
        state = initial_state(world)
        message = "You are in the vault. Find the exit."
        taken = 0
        for action in actions:
            if taken < extra_takes and state.item_at(state.pos) is not None:
                states.append((state, message))
                result = transition(state, Action(TAKE))
                state, message = result.state, result.observation.message
                taken += 1
            if extra_takes and action.verb == DROP:
                continue  # the whole point: a hoarding agent never sheds load
            states.append((state, message))
            result = transition(state, action)
            state, message = result.state, result.observation.message
            if state.outcome != RUNNING:
                break

    plan = shortest_solution(world) or []
    for extra in range(HOARD_LEVELS):
        replay(plan, extra_takes=extra)

    for _ in range(rollouts):
        state = initial_state(world)
        message = "You are in the vault. Find the exit."
        for _ in range(world.max_steps):
            states.append((state, message))
            result = transition(state, rng.choice(legal_actions(state)))
            if result.state.outcome != RUNNING:
                break
            state, message = result.state, result.observation.message

    return states


def build_dataset(
    worlds: list[World],
    *,
    rollouts: int = 3,
    per_event_cap: int = 40,
    seed: int = 0,
    with_rules: bool = False,
) -> list[Sample]:
    """Enumerate (state, action) pairs and stratify them by what really happened.

    Stratification is the point. Left alone, `moved` is the overwhelming
    majority of transitions and a headline accuracy would mostly be a test of
    whether the model can add one to a coordinate. The events a planner actually
    needs — `unlock_failed`, `collapsed`, `blocked_door` — are rare, and capping
    each event class to the same size stops the easy ones from setting the
    score. Per-event accuracy is reported separately regardless.
    """
    rng = random.Random(seed)
    buckets: dict[str, list[Sample]] = defaultdict(list)
    oracle_by_belief: dict[int, OracleRules] = {}

    for world in worlds:
        world_rules = OracleRules(world)
        rules = informed_rules(world) if with_rules else ()
        for state, message in collect_states(world, rollouts, rng):
            for action in legal_actions(state):
                result = transition(state, action)
                truth = truth_of(state, action, result)
                belief = Belief(observation=state.observe(message), rules=rules)
                oracle_by_belief[id(belief)] = world_rules
                buckets[truth.event].append(
                    Sample(
                        world_id=world.id,
                        tier=world.tier,
                        belief=belief,
                        action=action,
                        truth=truth,
                    )
                )

    dataset: list[Sample] = []
    for event, samples in sorted(buckets.items()):
        rng.shuffle(samples)
        dataset.extend(samples[:per_event_cap])
    rng.shuffle(dataset)
    return dataset, oracle_by_belief


def evaluate(model: WorldModel, dataset: list[Sample], batch: int = 16) -> tuple[Score, float]:
    score = Score()
    started = time.time()
    for i in range(0, len(dataset), batch):
        chunk = dataset[i : i + batch]
        guesses = model.predict_batch([(s.belief, s.action) for s in chunk])
        for sample, guess in zip(chunk, guesses):
            # Zero confidence is how `LLMWorldModel` reports an unreadable
            # reply; counting it as a wrong prediction rather than as no
            # prediction would fold a formatting failure into the accuracy.
            score.add(sample.truth, None if guess.confidence == 0.0 else guess)
    return score, time.time() - started


def report(rows: list[tuple[str, Score, float]]) -> None:
    header = f"{'model':<38}{'exact':>8}{'pos':>8}{'inv':>8}{'event':>8}{'done':>8}{'bad':>7}{'s':>8}"
    print("\n" + header)
    print("-" * len(header))
    for name, score, elapsed in rows:
        print(
            f"{name:<38}{score.rate('exact'):>8.3f}{score.rate('position'):>8.3f}"
            f"{score.rate('inventory'):>8.3f}{score.rate('event'):>8.3f}"
            f"{score.rate('done'):>8.3f}{score.rate('unparseable'):>7.3f}{elapsed:>8.1f}"
        )

    events = sorted({e for _, s, _ in rows for e in s.by_event})
    print(f"\nexact-match by event\n{'model':<38}" + "".join(f"{e[:11]:>13}" for e in events))
    print("-" * (38 + 13 * len(events)))
    for name, score, _ in rows:
        cells = []
        for event in events:
            hit, total = score.by_event.get(event, (0, 0))
            cells.append(f"{hit / total:>13.2f}" if total else f"{'-':>13}")
        print(f"{name:<38}" + "".join(cells))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("mock", "hf"), default="mock")
    parser.add_argument("--models", nargs="*", default=["Qwen/Qwen2.5-1.5B-Instruct"])
    parser.add_argument("--tiers", nargs="*", default=list(TIERS))
    parser.add_argument("--worlds", type=int, default=6, help="worlds per tier")
    parser.add_argument("--per-event-cap", type=int, default=30)
    parser.add_argument(
        "--view-styles",
        nargs="*",
        default=["grid"],
        help="how surroundings are shown to the model: grid | relational | coords",
    )
    parser.add_argument(
        "--reasoning",
        nargs="*",
        type=int,
        default=[0],
        help="0 = answer directly, 1 = think briefly first; pass both to compare",
    )
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("runs/probe.json"))
    args = parser.parse_args()

    worlds: list[World] = []
    for tier in args.tiers:
        family = make_family(f"{tier}-probe", tier)
        worlds += [generate(seed=s, tier=tier, family=family) for s in range(args.worlds)]
    print(f"{len(worlds)} worlds across {len(args.tiers)} tiers")

    cold, cold_oracle = build_dataset(
        worlds, per_event_cap=args.per_event_cap, seed=args.seed, with_rules=False
    )
    warm, _ = build_dataset(
        worlds, per_event_cap=args.per_event_cap, seed=args.seed, with_rules=True
    )
    print(f"{len(cold)} samples; event mix: {dict(Counter(s.truth.event for s in cold))}")

    rows: list[tuple[str, Score, float]] = []
    for name, model in (
        ("static", StaticWorldModel()),
        ("naive (prior)", NaiveWorldModel()),
        ("factored + prior rules", FactoredWorldModel(PriorRules())),
        ("factored + ORACLE rules", FactoredWorldModel(PerWorldOracleRules(cold_oracle))),
    ):
        score, elapsed = evaluate(model, cold, args.batch)
        rows.append((name, score, elapsed))

    payload = {
        "worlds": [w.id for w in worlds],
        "n_samples": len(cold),
        "event_mix": dict(Counter(s.truth.event for s in cold)),
        "results": {},
    }

    if args.backend == "hf":
        from wmp.backends.hf import HFBackend
        from wmp.world_model.llm import LLMWorldModel

        for model_id in args.models:
            print(f"\nloading {model_id} ...", flush=True)
            ledger = CallLedger()
            backend = HFBackend(model_id, ledger=ledger)
            short = model_id.split("/")[-1]
            from wmp.world_model.rules import LLMRules

            for label, data in (("cold", cold), ("informed", warm)):
                model = FactoredWorldModel(LLMRules(backend))
                mark = ledger.mark()
                score, elapsed = evaluate(model, data, args.batch)
                spend = ledger.since(mark)
                rows.append((f"{short} [factored/{label}]", score, elapsed))
                payload["results"][f"{model_id}:factored:{label}"] = {
                    **score.to_dict(),
                    "seconds": elapsed,
                    "ledger": spend.to_dict(),
                }

            for style in args.view_styles:
              for cot in args.reasoning:
                model = LLMWorldModel(
                    backend,
                    view_style=style,
                    reasoning=bool(cot),
                    max_tokens=args.max_tokens,
                )
                tag = f"{style}+cot" if cot else style
                for label, data in (("cold", cold), ("informed", warm)):
                    mark = ledger.mark()
                    score, elapsed = evaluate(model, data, args.batch)
                    spend = ledger.since(mark)
                    rows.append((f"{short} [{tag}/{label}]", score, elapsed))
                    payload["results"][f"{model_id}:{tag}:{label}"] = {
                        **score.to_dict(),
                        "seconds": elapsed,
                        "ledger": spend.to_dict(),
                        "tokens_per_second": spend.total_tokens / max(elapsed, 1e-9),
                    }
            del backend
    else:
        print("\nbackend=mock: only the non-LLM controls are meaningful here.")

    for name, score, elapsed in rows[:4]:
        payload["results"][name] = {**score.to_dict(), "seconds": elapsed}

    report(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2))
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
