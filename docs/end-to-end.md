# End-to-End Guide

The project is structured as a staged pipeline. Each completed stage leaves
committed JSON artifacts in `runs/` (for GPU runs) or `docs/data/` (for CPU
planner runs), so every number on the [results page](results.md) can be checked
without rerunning anything.

```mermaid
flowchart LR
  A["vault + generator<br/>Phase 0a"] --> B["bench/probe.py<br/>Phase 0b GPU probe"]
  B --> C["FactoredWorldModel<br/>Phase 3"]
  C --> D["PlannerAgent<br/>Phase 4"]
  C --> E["RuleMemory<br/>Phase 5"]
  D --> F["scripts/collect_docs_data.py<br/>val suite + sweep"]
  F --> G["scripts/make_figures.py<br/>light/dark charts"]
  E -.-> H["ReAct + held-out benchmark<br/>Phases 2 & 6, WIP"]
```

| Stage | Script / Module | Output | Needs |
| --- | --- | --- | --- |
| Environment & solver | `src/wmp/envs/{vault,generator}.py` | Verified by `pytest` (540 worlds validated) | CPU, seconds |
| One-step dynamics probe | `bench/probe.py` (+ `bench/probe.sh`) | `runs/probe_*.json` | Mock: CPU; `hf`: 1× A40 |
| Factored world model | `src/wmp/world_model/{factored,rules}.py` | Scored by `bench/probe.py` | CPU / GPU |
| Lookahead planner & sweep | `scripts/collect_docs_data.py` | `docs/data/{planner,sweep,episodes,probe}.json` | CPU, ~30 s |
| Rule memory | `src/wmp/world_model/memory.py` | Verified by `tests/test_belief.py` | CPU, seconds |
| Site figures | `scripts/make_figures.py` | `docs/assets/figures/*{.png,-dark.png}` | CPU, seconds |

---

## 1. Validate the environment (Phase 0a)

Before measuring any model, the environment has to guarantee that every
generated world is solvable and that difficulty tiers are matched on path
length.

`src/wmp/envs/generator.py` builds worlds from a solution outwards and gates
every world with an exact breadth-first solver (`shortest_solution`). Across
540 worlds (3 tiers × 3 splits × 60 seeds), zero were unsolvable and median
optimal length stayed flat at 21–22 steps across `easy`, `medium`, and `hard`.

## 2. Probe candidate world models before building a planner (Phase 0b)

A planner built on an unmeasured dynamics model is uninterpretable. Phase 0b
measures one-step transition accuracy on 377 stratified samples from 60 worlds
(20 per tier, capped at 40 samples per event class):

```bash
# Offline sanity check (non-LLM controls only)
python bench/probe.py --backend mock --worlds 6 --per-event-cap 30

# Real GPU probe (1x A40)
python bench/probe.py \
  --backend hf \
  --models Qwen/Qwen2.5-7B-Instruct \
  --view-styles grid relational coords \
  --worlds 20 --per-event-cap 40 --batch 16 \
  --out runs/probe_Qwen2.5-7B-Instruct_factored.json
```

On a Slurm cluster, `bench/probe.sh` runs each model in its own process with
offline Hugging Face cache flags (`HF_HUB_OFFLINE=1`,
`TRANSFORMERS_OFFLINE=1`). See the [cluster guide](guides/cluster.md).

The probe showed that every monolithic LLM lost to the 0.820 hard-coded prior
on coordinate arithmetic, while factoring the transition put `Qwen2.5-7B` at
0.865 cold and 0.984 when told the rules — beating 14B at half the wall clock.

## 3. Run the planner validation suite and horizon sweep (Phase 4)

```bash
python scripts/collect_docs_data.py
```

This runs four tasks and writes JSON files to `docs/data/`:

1. **`probe.json`**: aggregates the committed GPU probe runs in `runs/`.
2. **`planner.json`**: runs `PlannerAgent` (with oracle rules and with prior
   rules), `RandomAgent`, and the optimal `ScriptedAgent` across 12 validation
   worlds per tier (`SPLIT_SEEDS["val"]`).
3. **`sweep.json`**: sweeps `beam ∈ {5, 10}` × `horizon ∈ {4, 6, 8}` on the 12
   `hard` validation worlds with oracle rules to diagnose why `hard` stalls.
4. **`episodes.json`**: records four full step-by-step episodes (oracle vs.
   hoarder on `hard`; prior vs. oracle on `medium`).

## 4. Render light and dark figures

```bash
python scripts/make_figures.py
```

Generates five charts in both light (`*.png`) and dark (`*-dark.png`) variants
under `docs/assets/figures/`:

- `probe-exact` — exact-match accuracy across all 13 probe rows
- `probe-events` — per-event exact-match heatmap
- `planner-tiers` — planner success rate by tier (oracle vs. prior)
- `sweep-horizon` — `hard`-tier beam × horizon sweep
- `vault-map` — layout diagram of a `hard` vault

## 5. What comes next (Phases 2, 5, 6, 7)

The remaining pipeline stages are tracked on the [roadmap](roadmap.md):

- **Phase 2:** implement `ReActAgent` and a compute-matched ReAct baseline
  (best-of-N proposals / retries capped to the planner's `CallLedger` spend).
- **Phase 4 completion:** close the `hard`-tier oracle gap (currently 0.17) by
  fixing the value function's gradient loss after load-shedding.
- **Phase 5 integration:** wire `RuleMemory` / `MemoryRules` into `PlannerAgent`
  across multi-episode families and measure the per-episode learning curve.
- **Phases 6–7:** run all agents on the held-out `test` split
  (`SPLIT_SEEDS["test"]`), compute paired bootstrap confidence intervals, and
  add a TextWorld external-validity adapter.
