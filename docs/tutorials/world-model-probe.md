# 02 · Running the world-model probe

Before writing a planner, Phase 0b tested whether a world model can predict
one-step transitions accurately enough to plan against. In this tutorial you
will run `bench/probe.py` offline on the non-LLM controls and see how the
stratified dataset and per-event table work.

## Run the probe offline

Pass `--backend mock` and write to `/tmp` so you do not overwrite the
committed `runs/probe.json`:

```bash
PYTHONPATH=src python3 bench/probe.py \
  --backend mock \
  --worlds 4 \
  --per-event-cap 20 \
  --out /tmp/wmp_probe_demo.json
```

Output:

```text
12 worlds across 3 tiers
184 samples; event mix: {'blocked_door': 20, 'unlock_success': 20, 'took_key': 20, 'unlock_failed': 20, 'nothing': 20, 'escaped': 20, 'blocked_wall': 20, 'dropped_key': 20, 'moved': 20, 'collapsed': 4}

backend=mock: only the non-LLM controls are meaningful here.

model                                    exact     pos     inv   event    done    bad       s
---------------------------------------------------------------------------------------------
static                                   0.109   0.761   0.630   0.109   0.870  0.000     0.0
naive (prior)                            0.826   1.000   0.848   0.875   0.978  0.000     0.0
factored + prior rules                   0.826   1.000   0.848   0.875   0.978  0.000     0.0
factored + ORACLE rules                  1.000   1.000   1.000   1.000   1.000  0.000     0.0

exact-match by event
model                                   blocked_doo  blocked_wal    collapsed  dropped_key      escaped        moved      nothing     took_key  unlock_fail  unlock_succ
------------------------------------------------------------------------------------------------------------------------------------------------------------------------
static                                         0.00         0.00         0.00         0.00         0.00         0.00         1.00         0.00         0.00         0.00
naive (prior)                                  1.00         1.00         0.00         1.00         1.00         1.00         1.00         1.00         0.30         0.30
factored + prior rules                         1.00         1.00         0.00         1.00         1.00         1.00         1.00         1.00         0.30         0.30
factored + ORACLE rules                        1.00         1.00         1.00         1.00         1.00         1.00         1.00         1.00         1.00         1.00
```

## Reading the table

- **Stratification matters.** Without `--per-event-cap`, `moved` would dominate
  the sample and hide errors on rare, decisive events (`collapsed`,
  `unlock_failed`, `unlock_success`).
- **Hoarding trajectories supply `collapsed`.** The optimal plan never dies on
  cracked floor, and random rollouts rarely leave room 1. `collect_states()` in
  `bench/probe.py` therefore replays the optimal route while opportunistically
  hoarding 0, 1, 2, or 3 extra keys so the dataset contains the hazard both
  holding and collapsing.
- **Why `naive (prior)` is the bar.** `naive (prior)` and
  `factored + prior rules` score identically (0.826 here; 0.820 on the full
  377-sample probe). Every error they make is in the three hidden-rule columns:
  `collapsed` (0.00), `unlock_fail` (0.30), and `unlock_succ` (0.30).

## Running with a real GPU model

With a GPU and Hugging Face weights cached, switch `--backend mock` to
`--backend hf`:

```bash
PYTHONPATH=src python3 bench/probe.py \
  --backend hf \
  --models Qwen/Qwen2.5-7B-Instruct \
  --view-styles relational \
  --worlds 20 --per-event-cap 40 --batch 16 \
  --out runs/probe_Qwen2.5-7B-Instruct_custom.json
```

See the [results page](../results.md) for the full 13-row GPU probe comparison
and the [cluster guide](../guides/cluster.md) for offline Slurm execution.
