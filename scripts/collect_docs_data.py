"""Gather every number and every episode the documentation site shows.

Nothing on the site is typed in by hand. This script re-runs the planner
benchmarks, re-reads the saved GPU probe results, and records real episodes
step by step, then writes one JSON file per figure. If a result changes, the
site changes with it — which is the only way a results page stays true after
the third round of edits.

    python scripts/collect_docs_data.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wmp.agents.planner import PlannerAgent  # noqa: E402
from wmp.agents.simple import RandomAgent, ScriptedAgent  # noqa: E402
from wmp.envs import Vault, generate, make_family  # noqa: E402
from wmp.envs.base import RUNNING, Action  # noqa: E402
from wmp.envs.generator import SPLIT_SEEDS, shortest_solution  # noqa: E402
from wmp.envs.vault import initial_state, transition  # noqa: E402
from wmp.runner import run_suite, summarise  # noqa: E402
from wmp.world_model.factored import FactoredWorldModel  # noqa: E402
from wmp.world_model.oracle import oracle_world_model  # noqa: E402
from wmp.world_model.rules import PriorRules  # noqa: E402

OUT = ROOT / "docs" / "data"
TIERS = ("easy", "medium", "hard")
N_VAL = 12


# --- the GPU probe -----------------------------------------------------------

# Which saved probe run each row comes from, and what to call it on the site.
PROBE_ROWS = [
    ("static (predicts nothing changes)", "probe_Qwen2.5-7B-Instruct_factored.json", "static", "floor"),
    ("hand-coded prior", "probe_Qwen2.5-7B-Instruct_factored.json", "naive (prior)", "floor"),
    ("1.5B · grid", "probe_Qwen2.5-1.5B-Instruct.json", "Qwen/Qwen2.5-1.5B-Instruct:cold", "monolithic"),
    ("7B · grid", "probe_Qwen2.5-7B-Instruct.json", "Qwen/Qwen2.5-7B-Instruct:cold", "monolithic"),
    ("7B · relational", "probe_Qwen2.5-7B-Instruct_views.json", "Qwen/Qwen2.5-7B-Instruct:relational:cold", "monolithic"),
    ("7B · coordinates", "probe_Qwen2.5-7B-Instruct_views.json", "Qwen/Qwen2.5-7B-Instruct:coords:cold", "monolithic"),
    ("14B · grid", "probe_Qwen2.5-14B-Instruct.json", "Qwen/Qwen2.5-14B-Instruct:cold", "monolithic"),
    ("14B · coordinates", "probe_Qwen2.5-14B-Instruct_coords_cot.json", "Qwen/Qwen2.5-14B-Instruct:coords:cold", "monolithic"),
    ("14B · coordinates, told the rules", "probe_Qwen2.5-14B-Instruct_coords_cot.json", "Qwen/Qwen2.5-14B-Instruct:coords:informed", "monolithic"),
    ("14B · factored", "probe_Qwen2.5-14B-Instruct_factored.json", "Qwen/Qwen2.5-14B-Instruct:factored:cold", "factored"),
    ("7B · factored", "probe_Qwen2.5-7B-Instruct_factored.json", "Qwen/Qwen2.5-7B-Instruct:factored:cold", "factored"),
    ("7B · factored, told the rules", "probe_Qwen2.5-7B-Instruct_factored.json", "Qwen/Qwen2.5-7B-Instruct:factored:informed", "factored"),
    ("oracle rules (ceiling)", "probe_Qwen2.5-7B-Instruct_factored.json", "factored + ORACLE rules", "ceiling"),
]

EVENT_ROWS = [
    ("hand-coded prior", "probe_Qwen2.5-7B-Instruct_factored.json", "naive (prior)"),
    ("7B · relational", "probe_Qwen2.5-7B-Instruct_factored.json", "Qwen/Qwen2.5-7B-Instruct:relational:cold"),
    ("7B · factored", "probe_Qwen2.5-7B-Instruct_factored.json", "Qwen/Qwen2.5-7B-Instruct:factored:cold"),
    ("7B · factored, told", "probe_Qwen2.5-7B-Instruct_factored.json", "Qwen/Qwen2.5-7B-Instruct:factored:informed"),
    ("oracle (ceiling)", "probe_Qwen2.5-7B-Instruct_factored.json", "factored + ORACLE rules"),
]

EVENT_ORDER = [
    "moved",
    "blocked_wall",
    "blocked_door",
    "took_key",
    "dropped_key",
    "unlock_success",
    "unlock_failed",
    "collapsed",
    "escaped",
]


def collect_probe() -> dict:
    cache: dict[str, dict] = {}

    def load(name: str) -> dict:
        if name not in cache:
            cache[name] = json.loads((ROOT / "runs" / name).read_text())
        return cache[name]

    rows = []
    for label, filename, key, group in PROBE_ROWS:
        blob = load(filename)["results"][key]
        rows.append(
            {
                "label": label,
                "group": group,
                "exact": blob["exact"],
                "position": blob["position"],
                "inventory": blob["inventory"],
                "event": blob["event"],
                "seconds": blob.get("seconds", 0.0),
            }
        )

    events = []
    for label, filename, key in EVENT_ROWS:
        by_event = load(filename)["results"][key]["exact_by_event"]
        events.append(
            {
                "label": label,
                "values": [by_event.get(e, {}).get("exact") for e in EVENT_ORDER],
            }
        )

    any_run = load(PROBE_ROWS[0][1])
    return {
        "n_samples": any_run["n_samples"],
        "n_worlds": len(any_run["worlds"]),
        "event_order": EVENT_ORDER,
        "rows": rows,
        "events": events,
    }


# --- the planner -------------------------------------------------------------


def val_worlds(tier: str, n: int = N_VAL):
    family = make_family(f"{tier}-default", tier)
    return [generate(seed=s, tier=tier, family=family) for s in list(SPLIT_SEEDS["val"])[:n]]


def collect_planner() -> dict:
    agents = {
        "planner + oracle rules": lambda w, i: PlannerAgent(oracle_world_model(w)),
        "planner + prior rules": lambda w, i: PlannerAgent(FactoredWorldModel(PriorRules())),
        "random": lambda w, i: RandomAgent(seed=i),
        "optimal plan": lambda w, i: ScriptedAgent(shortest_solution(w), name="optimal"),
    }
    out: dict[str, dict] = {}
    for tier in TIERS:
        worlds = val_worlds(tier)
        out[tier] = {}
        for name, factory in agents.items():
            results = run_suite(worlds, factory)
            stats = summarise(results)
            stats["optimal_steps_mean"] = sum(w.optimal_steps for w in worlds) / len(worlds)
            out[tier][name] = stats
            print(f"  {tier:7} {name:24} success={stats['success_rate']:.2f}", flush=True)
    return {"n_worlds": N_VAL, "split": "val", "tiers": list(TIERS), "results": out}


def collect_sweep() -> dict:
    """Does looking further ahead help? Measured, because the answer was no."""
    worlds = val_worlds("hard")
    rows = []
    for beam in (5, 10):
        for horizon in (4, 6, 8):
            started = time.time()
            results = run_suite(
                worlds,
                lambda w, i, b=beam, h=horizon: PlannerAgent(
                    oracle_world_model(w), beam=b, horizon=h
                ),
            )
            stats = summarise(results)
            rows.append(
                {
                    "beam": beam,
                    "horizon": horizon,
                    "success_rate": stats["success_rate"],
                    "expansions": sum(r.agent_stats.get("expansions", 0) for r in results)
                    / len(results),
                    "seconds": time.time() - started,
                }
            )
            print(f"  beam={beam} horizon={horizon} success={stats['success_rate']:.2f}", flush=True)
    return {"tier": "hard", "n_worlds": N_VAL, "rows": rows}


# --- episodes for the interactive demo ---------------------------------------


def static_grid(world) -> list[str]:
    """The true map, one row per string, with no agent drawn on it."""
    state = initial_state(world)
    return [
        "".join(state.glyph((r, c)) for c in range(world.width)) for r in range(world.height)
    ]


def record(world, agent, label: str, note: str) -> dict:
    """Play one episode, keeping enough per-step state for a replay."""
    env = Vault(world)
    observation = env.reset()
    agent.reset(observation)

    frames = [
        {
            "step": 0,
            "action": None,
            "pos": list(observation.position),
            "inventory": list(observation.inventory),
            "message": observation.message,
            "items": sorted([list(p), c] for p, c in env.state.items),
            "opened": sorted(list(p) for p in env.state.opened),
            "outcome": "",
        }
    ]
    while not observation.done:
        action = agent.act()
        result = env.step(action)
        observation = result.observation
        agent.observe(action, observation)
        frames.append(
            {
                "step": observation.step,
                "action": str(action),
                "pos": list(observation.position),
                "inventory": list(observation.inventory),
                "message": observation.message,
                "items": sorted([list(p), c] for p, c in env.state.items),
                "opened": sorted(list(p) for p in env.state.opened),
                "outcome": observation.outcome,
            }
        )

    return {
        "label": label,
        "note": note,
        "tier": world.tier,
        "outcome": observation.outcome,
        "steps": observation.step,
        "optimal_steps": world.optimal_steps,
        "max_steps": world.max_steps,
        "world": {
            "height": world.height,
            "width": world.width,
            "grid": static_grid(world),
            "exit": list(world.exit),
            "doors": [[list(p), c] for p, c in sorted(world.doors.items())],
            "cracked": sorted(list(p) for p in world.cracked),
            "key_to_door": world.key_to_door,
            "load_limit": world.load_limit,
            "keys_consumed": world.keys_consumed,
        },
        "frames": frames,
    }


def hoarder_plan(world) -> list[Action]:
    """Follow the optimal route but pick up everything and drop nothing.

    The natural one-step-greedy behaviour, and on `hard` a lethal one — this is
    the episode the site uses to show *why* the tier is hard.
    """
    plan: list[Action] = []
    state = initial_state(world)
    for action in shortest_solution(world):
        if state.item_at(state.pos) is not None:
            plan.append(Action("take"))
            state = transition(state, Action("take")).state
        if action.verb == "drop":
            continue
        plan.append(action)
        state = transition(state, action).state
        if state.outcome != RUNNING:
            break
    return plan


def first_hard_success(limit: int = 40):
    """A `hard` world the planner actually solves, found rather than assumed.

    The planner only clears a minority of this tier even with a correct model,
    so hard-coding a seed here means the demo silently turns into a timeout the
    next time the value function is touched — which is exactly what happened.
    """
    family = make_family("hard-p", "hard")
    for seed in range(limit):
        world = generate(seed=seed, tier="hard", family=family)
        env = Vault(world)
        observation = env.reset()
        agent = PlannerAgent(oracle_world_model(world))
        agent.reset(observation)
        while not observation.done:
            action = agent.act()
            observation = env.step(action).observation
            agent.observe(action, observation)
        if observation.escaped:
            return world
    raise RuntimeError("no hard world in range was solved; the demo needs one")


def collect_episodes() -> list[dict]:
    hard = first_hard_success()
    medium = generate(seed=2, tier="medium", family=make_family("medium-default", "medium"))

    episodes = [
        record(
            hard,
            PlannerAgent(oracle_world_model(hard)),
            "Planner with a correct world model",
            "Sheds keys before the cracked strip, keeps the one that opens the "
            "last door, and walks out.",
        ),
        record(
            hard,
            ScriptedAgent(hoarder_plan(hard), name="hoarder"),
            "Grab every key you see",
            "The natural one-step-greedy behaviour. Costs nothing for a dozen "
            "steps, then the cracked floor gives way.",
        ),
        record(
            medium,
            PlannerAgent(FactoredWorldModel(PriorRules())),
            "Planner that assumes red opens red",
            "Same planner, same navigation — only the belief about the key "
            "mapping is wrong. It never gets through the first door.",
        ),
        record(
            medium,
            PlannerAgent(oracle_world_model(medium)),
            "Planner that knows the mapping",
            "The identical agent, given the true key→door mapping.",
        ),
    ]
    for e in episodes:
        print(f"  {e['label']:42} {e['outcome']:12} {e['steps']} steps", flush=True)
    return episodes


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)

    print("probe results ...", flush=True)
    (OUT / "probe.json").write_text(json.dumps(collect_probe(), indent=1))

    print("planner benchmark ...", flush=True)
    (OUT / "planner.json").write_text(json.dumps(collect_planner(), indent=1))

    print("beam / horizon sweep ...", flush=True)
    (OUT / "sweep.json").write_text(json.dumps(collect_sweep(), indent=1))

    print("demo episodes ...", flush=True)
    (OUT / "episodes.json").write_text(json.dumps(collect_episodes(), indent=1))

    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
