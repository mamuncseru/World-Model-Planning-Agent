# Getting Started

This page takes you from a fresh clone to running the test suite and the
offline world-model probe in a few minutes. Nothing here needs a GPU or a model
download.

!!! warning "Work in progress"
    Phases 0a, 0b, 1 and 3 are complete and their probe results are published.
    The lookahead planner (Phase 4) solves `medium` with oracle rules (1.00)
    but still stalls on `hard` (0.17). `RuleMemory` (Phase 5) is implemented
    and unit-tested, while ReAct baselines (Phase 2), the cross-episode
    learning curve, and the held-out benchmark (Phases 6–7) are still ahead.
    See the [roadmap](roadmap.md).

---

## Requirements

- **Python 3.10 or later** (developed on 3.11).
- `numpy`, `pyyaml`, and `matplotlib` for core code and figures.
- `torch >= 2.2`, `transformers >= 4.40`, and `huggingface_hub >= 0.20` only if
  you want to run the real `hf` backend on a GPU. The offline `mock` backend,
  planner, rule memory, and test suite need none of them.

## Install

```bash
git clone https://github.com/mamuncseru/World-Model-Planning-Agent.git
cd World-Model-Planning-Agent

python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

There is no package build step. `pytest.ini` adds `src/` to `pythonpath`
automatically, and the scripts under `bench/` and `scripts/` insert `src/`
themselves. For your own one-off Python commands, set it once:

```bash
export PYTHONPATH="$PWD/src:$PYTHONPATH"
```

---

## Step 1: Run the test suite

```bash
pytest
```

You should see **89 passed** in about 20 seconds on CPU, with no network
access. Two tests guard the core methodological contracts:

- `tests/test_world_model.py::test_no_world_model_can_import_the_environments_dynamics`
  parses the AST of every module in `src/wmp/world_model/` (except `oracle.py`)
  and fails if any of them imports `Vault`, `VaultState`, `World`,
  `transition`, `Environment`, or `initial_state`.
- `tests/test_world_model.py::test_the_cold_prompt_never_states_the_key_mapping_or_the_load_limit`
  checks that the cold world-model prompt never leaks the hidden rules.

## Step 2: Run the offline probe controls

```bash
python bench/probe.py --backend mock --worlds 4 --per-event-cap 20 --out /tmp/probe_mock.json
```

This builds a stratified transition dataset across `easy`, `medium`, and `hard`
and scores the four non-LLM controls:

```text
model                                    exact     pos     inv   event    done    bad       s
---------------------------------------------------------------------------------------------
static                                   0.109   0.761   0.630   0.109   0.870  0.000     0.0
naive (prior)                            0.826   1.000   0.848   0.875   0.978  0.000     0.0
factored + prior rules                   0.826   1.000   0.848   0.875   0.978  0.000     0.0
factored + ORACLE rules                  1.000   1.000   1.000   1.000   1.000  0.000     0.0
```

How to read the columns:

| Column | Meaning |
| --- | --- |
| `exact` | Position, inventory, event, and `done` are **all** right |
| `pos` | Predicted `(row, col)` matches ground truth |
| `inv` | Predicted inventory (order-insensitive) matches ground truth |
| `event` | Predicted transition event matches the closed 10-event vocabulary |
| `done` | Predicted termination flag matches ground truth |
| `bad` | Fraction of replies that could not be parsed as valid JSON |

`naive (prior)` and `factored + prior rules` score identically because both
encode the same pretrained assumption (red opens red, keys are reusable,
cracked floor holds). Every learned world model has to clear that bar.

## Step 3: Regenerate the documentation data and figures

```bash
python scripts/collect_docs_data.py
python scripts/make_figures.py
```

`collect_docs_data.py` reads the committed GPU probe JSONs in `runs/`, re-runs
the planner validation suite and the `hard`-tier beam/horizon sweep on CPU, and
records the replay episodes into `docs/data/`. `make_figures.py` renders all
five light/dark figure pairs into `docs/assets/figures/`.

---

## What next

- Walk through the pipeline in the [End-to-End Guide](end-to-end.md).
- Read [Concepts](concepts.md) for the `vault` domain, the isolation and
  accounting contracts, and why the world model is factored.
- Jump straight to the [Results](results.md).
