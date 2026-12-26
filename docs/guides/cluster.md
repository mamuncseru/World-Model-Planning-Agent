# Running on a GPU Cluster

The offline `mock` backend, `PlannerAgent`, `RuleMemory`, and all 89 tests run
on a laptop CPU. Running the real `hf` backend (`Qwen2.5-7B-Instruct` or
`Qwen2.5-14B-Instruct`) requires a GPU with enough VRAM for bfloat16 weights
(~16 GB for 7B, ~30 GB for 14B; the committed probe runs used a single 48 GB
NVIDIA A40).

---

## Direct GPU run (any machine with CUDA)

```bash
export PYTHONPATH="$PWD/src"
python3 bench/probe.py \
  --backend hf \
  --models Qwen/Qwen2.5-7B-Instruct \
  --view-styles relational \
  --worlds 20 --per-event-cap 40 --batch 16 \
  --out runs/probe_Qwen2.5-7B-Instruct_factored.json
```

`HFBackend` (`src/wmp/backends/hf.py`) loads the model with `padding_side="left"`
for batched generation, counts real prompt and completion tokens via the
tokenizer (excluding pad tokens), and charges every batch to the `CallLedger`.

---

## Slurm wrapper (`bench/probe.sh`)

!!! note "Site-specific defaults"
    `bench/probe.sh` and `bench/smoke.sh` include `#SBATCH` directives written
    for a specific institutional cluster (`--partition=gpu`,
    `--nodelist=nedc_012`, `--gres=gpu:a40:1`). Adjust partition, node list,
    and GPU type for your own Slurm cluster.

`bench/probe.sh` handles two common cluster constraints:

1. **Offline compute nodes.** On clusters where only the login node has
   internet access, stage the Hugging Face weights on the login node first and
   set:

   ```bash
   export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
   export HF_HUB_OFFLINE=1
   export TRANSFORMERS_OFFLINE=1
   ```

   Without those flags, `transformers` tries to contact the Hub for metadata
   even when all weights are cached and fails on DNS resolution.

2. **One Python process per model.** `probe.sh` loops over `WMP_MODELS` and
   invokes `bench/probe.py` separately for each model so an OOM or cache miss
   on a larger model never discards smaller results already written to `runs/`.

Override the defaults via environment variables at submission time:

```bash
WMP_MODELS="Qwen/Qwen2.5-7B-Instruct" \
WMP_VIEW_STYLES="relational coords" \
WMP_TAG="_views" \
sbatch bench/probe.sh
```

To verify GPU access, offline cache loading, and token throughput before a full
run, submit `bench/smoke.sh` first.
