# Roadmap

The full living plan (including design rationale and rejected alternatives) is
in [`ROADMAP.md`](https://github.com/mamuncseru/World-Model-Planning-Agent/blob/main/ROADMAP.md)
at the repository root. This page summarizes current phase status and the
evaluation protocol.

---

## Phase status

| Phase | Scope | State |
| --- | --- | --- |
| **0a — Scaffold & environment** | `vault` gridworld, procedural generator, exact BFS solver; 540 worlds validated with 0 unsolvable and flat median optimal length (21–22) | ✅ Done |
| **0b — Dynamics probe** | One-step transition accuracy on 377 stratified samples across 60 worlds on one A40 (`Qwen2.5-1.5B / 7B / 14B`). Motivated the factored architecture | ✅ Done |
| **1 — Core runtime** | `Environment` interface, `LLMBackend` (`mock` / `hf`), `CallLedger`, `run_episode` / `run_suite` with per-kind failure accounting, `RandomAgent`, `ScriptedAgent` | ✅ Done |
| **2 — Baselines** | Hand-written reactive floor, `ReActAgent` (thought → action → observation), and compute-matched ReAct (best-of-N / retries capped to planner spend) | ⏳ Not started |
| **3 — World model** | `FactoredWorldModel`, `PriorRules`, `LLMRules`, `OracleRules` (sanctioned ceiling), AST isolation test. Still to add: calibrated mock rule predictor | ✅ Done |
| **4 — Planner** | `PlannerAgent` receding-horizon beam search with BFS map distance, goal hysteresis, and confidence-weighted risk penalties. Solves `medium` (1.00 oracle); `hard` value function open (0.17) | 🚧 In progress |
| **5 — Model updates** | `RuleMemory` and `MemoryRules` implemented and unit-tested. Next: wire into multi-episode family runs and track prediction accuracy and surprise rate across episodes (target: 0.865 → 0.984) | 🚧 In progress |
| **6 — Benchmark** | Held-out `test` split (`SPLIT_SEEDS["test"]`), all agents, all tiers, paired bootstrap CIs, compute-matched ReAct comparison, TextWorld adapter for external validity | ⏳ Not started |
| **7 — Report** | Markdown + self-contained HTML + JSON report with findings derived directly from committed runs | ⏳ Not started |

---

## Evaluation protocol

Worlds are procedurally generated from content-hashed seeds and split three
ways with fixed ranges in `src/wmp/envs/generator.py`:

| Split | Seed range | Purpose |
| --- | --- | --- |
| `train` | `0 .. 399` | Prompt development, rule-memory format, mock calibration |
| `val` | `1000 .. 1199` | Hyperparameters (beam width, horizon, risk penalty, value function) |
| `test` | `10000 .. 10399` | Held out — read once, by the final benchmark report |

## Metrics tracked

Every benchmark run reports:

1. **Success rate** — fraction of episodes reaching the exit (`E`) within `max_steps`.
2. **Steps-to-goal (on successes only)** — always reported beside success rate so lethal agents do not look fast.
3. **Irreversible-failure rate** — `collapsed` deaths and wasted keys.
4. **LLM calls and tokens per episode** — from `CallLedger`, broken down by stage.
5. **World-model prediction accuracy & surprise rate** — per episode within a family, to test whether learning actually happens.
6. **Planner regret vs. oracle** — separates model error from planner error.
