# Tutorials

Four hands-on walkthroughs covering the environment, the transition probe,
imagination-based beam search, and cross-episode rule memory. Every tutorial
runs on a laptop CPU in seconds with no GPU or model download required.

| Tutorial | What you build / run | Needs | Time |
| --- | --- | --- | --- |
| [01 · Meet the vault domain](vault-domain.md) | Generate a `hard` vault, inspect its hidden derangement and cracked strip, and compare `shortest_solution` against `RandomAgent` | CPU | 10 min |
| [02 · Running the world-model probe](world-model-probe.md) | Run `bench/probe.py` offline on the four non-LLM controls and read the per-event breakdown | CPU (GPU optional) | 15 min |
| [03 · Planning in imagination](planning-in-imagination.md) | Run `PlannerAgent` with `PriorRules` vs. `oracle_world_model` on the same `medium` vault | CPU | 15 min |
| [04 · Learning rules from experience](rule-memory.md) | Use `RuleMemory` and `MemoryRules` to record real transitions and short-circuit the fallback predictor | CPU | 15 min |

Set `PYTHONPATH=src` once before running any snippet:

```bash
export PYTHONPATH="$PWD/src"
```
