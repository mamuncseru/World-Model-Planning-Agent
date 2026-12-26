# Results

Every number below comes from a committed JSON file: `runs/probe_*.json` for
the Phase 0b GPU probe (377 stratified transitions across 60 worlds on one
A40), and `docs/data/{planner,sweep}.json` for the Phase 4 planner validation
runs (12 worlds per tier on CPU).

<div class="ag-verdict" markdown>

**Current finding.** Monolithic LLM world models fail at coordinate
bookkeeping and lose to a hard-coded prior (0.414–0.687 vs. 0.820). Factoring
out the observable bookkeeping puts **`Qwen2.5-7B-Instruct` at 0.865 cold and
0.984 when informed** — beating 14B at half the wall clock and cutting LLM
calls by nearly 4×. In the Phase 4 planner, identical navigation with oracle
vs. prior beliefs scores **1.00 vs. 0.00 on `medium`**, while `hard` remains an
open value-function bottleneck (0.17 even with oracle rules).

</div>

---

## Phase 0b: one-step transition probe

377 stratified transitions drawn from 60 worlds (20 per tier, capped at 40 per
event class), scored against ground truth. All LLM rows use
`Qwen2.5-*-Instruct`; monolithic variants make 377 LLM calls (~167K–211K
tokens) while factored variants make 97 calls (~16K–20K tokens). `exact`
requires position, inventory, event, and `done` to all match. `told`
(`informed`) supplies the world's hidden rules in the prompt to measure the
ceiling on what any learning algorithm could reach.

![Exact-match accuracy across all probe variants](assets/figures/probe-exact.png#only-light)
![Exact-match accuracy across all probe variants](assets/figures/probe-exact-dark.png#only-dark)

| Model | Exact | Pos | `collapsed` | `unlock_ok` | Sec |
| --- | --- | --- | --- | --- | --- |
| static (no change) | 0.103 | 0.743 | 0.00 | 0.00 | 0.0 |
| **hand-coded prior** | **0.820** | 1.000 | 0.00 | 0.40 | 0.0 |
| *factored + oracle* | *0.992* | *1.000* | *1.00* | *1.00* | *0.0* |
| 1.5B, grid, cold | 0.058 | 0.552 | 0.00 | 0.00 | 27.1 |
| 7B, grid, cold | 0.255 | 0.536 | 0.00 | 0.05 | 67.4 |
| 7B, coords, cold | 0.369 | 0.671 | 0.00 | 0.00 | 64.4 |
| 7B, relational, cold | 0.414 | 0.729 | 0.00 | 0.00 | 59.4 |
| 14B, grid, cold | 0.247 | 0.721 | 0.00 | 0.18 | 139.4 |
| 14B, coords, cold | 0.578 | 0.873 | 1.00 | 0.03 | 128.8 |
| 14B, coords, *told* | 0.687 | 0.878 | 1.00 | 0.68 | 146.4 |
| 14B, factored, cold | 0.844 | 1.000 | 1.00 | 0.00 | 36.6 |
| 14B, factored, *told* | 0.958 | 1.000 | 1.00 | 0.68 | 36.0 |
| **7B, factored, cold** | **0.865** | 1.000 | 1.00 | 0.40 | **19.4** |
| **7B, factored, *told*** | **0.984** | 1.000 | 1.00 | 0.93 | **18.4** |

### Per-event breakdown

![Per-event exact-match heatmap](assets/figures/probe-events.png#only-light)
![Per-event exact-match heatmap](assets/figures/probe-events-dark.png#only-dark)

Four things fall out of the probe:

1. **Monolithic LLMs fail on bookkeeping, not rules.** `Qwen2.5-7B`
   (relational) got `moved` right 17.5% of the time while getting `took_key`
   (0.90) and `dropped_key` (0.85) mostly right. Handing it explicit
   coordinates moved `moved` only to 23%.
2. **Factoring fixes accuracy and cuts spend 10× in tokens.** Consulting the
   LLM only on `UnlockQuery` and `FloorQuery` drops calls from 377 to 97 and
   tokens from ~167K–209K to ~16K–20K, cutting wall clock from 59 s to 19 s.
3. **7B beats 14B once the question is binary.** Cold, 14B leans toward
   "key does not fit" (`unlock_fail = 0.60`, `unlock_ok = 0.00`), whereas 7B
   reaches 0.865 cold and 0.984 informed at half the latency.
4. **Learning headroom is sharply defined.** Cold, factored 7B already gets
   `collapsed` right (1.00 vs. prior 0.00) and sits at prior level on unlocks
   (0.40). Learning the key mapping is worth **0.865 → 0.984**.

---

## Phase 0a: environment validation

540 worlds (3 tiers × 3 splits × 60 seeds) generated, solved by
`shortest_solution`, and replayed through `transition()`:

| Tier | Optimal steps (min / median / max) | Median `max_steps` | Unsolvable |
| --- | --- | --- | --- |
| `easy` | 18 / 21 / 25 | 53 | 0 / 180 |
| `medium` | 17 / 21 / 25 | 64 | 0 / 180 |
| `hard` | 18 / 22 / 25 | 87 | 0 / 180 |

Optimal path length is flat across tiers (median 21–22), so tier differences
measure hidden dynamics rather than distance.

---

## Phase 4: planner validation by tier

From `docs/data/planner.json`: 12 validation worlds per tier
(`SPLIT_SEEDS["val"][:12]`), `PlannerAgent(beam=5, horizon=4)`. Collapse death
rate was `0.00` across all rows.

![Planner success rate by tier](assets/figures/planner-tiers.png#only-light)
![Planner success rate by tier](assets/figures/planner-tiers-dark.png#only-dark)

| Tier | Agent | Success | Timeout | Wasted | Steps (opt) |
| --- | --- | --- | --- | --- | --- |
| `easy` | oracle rules | 0.92 | 0.08 | 0.00 | 26.8 (21.6) |
| `easy` | prior rules | 0.92 | 0.08 | 0.00 | 26.8 (21.6) |
| `easy` | random | 0.00 | 1.00 | 0.00 | — |
| `medium` | **oracle rules** | **1.00** | 0.00 | 0.00 | 27.8 (21.8) |
| `medium` | prior rules | 0.00 | 1.00 | 0.50 | — |
| `medium` | random | 0.00 | 1.00 | 0.08 | — |
| `hard` | oracle rules | 0.17 | 0.83 | 0.00 | 28.0 (22.2) |
| `hard` | prior rules | 0.00 | 1.00 | 0.25 | — |
| `hard` | random | 0.00 | 1.00 | 0.25 | — |

On `medium`, identical navigation with oracle vs. prior beliefs separates
**1.00 from 0.00**. On `easy`, oracle and prior tie at 0.92 as the negative
control requires.

### Diagnosing `hard`: beam × horizon sweep

From `docs/data/sweep.json`: 12 `hard` validation worlds with oracle rules.

![Beam and horizon sweep on the hard tier](assets/figures/sweep-horizon.png#only-light)
![Beam and horizon sweep on the hard tier](assets/figures/sweep-horizon-dark.png#only-dark)

| Beam | Horizon | Success rate | Mean expansions / ep | Wall clock (12 worlds) |
| --- | --- | --- | --- | --- |
| 5 | 4 | 0.17 | 6,535 | 2.7 s |
| 5 | 6 | 0.17 | 10,809 | 4.4 s |
| 5 | 8 | 0.17 | 15,025 | 6.1 s |
| 10 | 4 | 0.25 | 9,696 | 4.2 s |
| 10 | 6 | 0.25 | 18,308 | 7.5 s |
| 10 | 8 | 0.25 | 26,092 | 10.6 s |

Raising horizon from 4 to 8 changes success rate by **0.00** at both beam
widths. The remaining `hard` failures are timeouts (0.00 death rate) caused by
the value function losing its gradient, not short-sighted search.

---

## Known limitations

- **The derivable half of the world model is hand-written for `vault`.** The
  project measures planning against a model whose *hidden rules* are learned,
  not end-to-end dynamics learning from raw text.
- **The planner's navigation heuristic is hand-written too.** It is shared
  unchanged across all planner variants so model comparisons stay like-for-like,
  and the oracle row separates planner error from model error.
- **`hard` is not yet solved even with oracle rules (0.17).** Until that gap
  closes, `hard` cannot carry a claim about planning versus reacting.
- **ReAct baselines and the held-out `test` benchmark are not yet run.** All
  planner numbers above are on the `val` split.
