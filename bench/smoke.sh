#!/bin/bash
#SBATCH --job-name=wmp-smoke
#SBATCH --partition=gpu
#SBATCH --nodelist=nedc_012
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=4
#SBATCH --output=bench/smoke_%j.log
#SBATCH --error=bench/smoke_%j.log
#
# Cheapest possible check that the HF backend works end to end on the A40,
# using a model that is already cached. Run this before the real probe: a
# 40GB download that fails on a chat-template bug is an expensive way to find
# out the plumbing is wrong.

set -u
cd "${SLURM_SUBMIT_DIR:-$(pwd)}" || exit 1
export PYTHONPATH="$(pwd)/src"
export TOKENIZERS_PARALLELISM=false
# The compute nodes have no route to the internet -- only the login node does.
# Without these, transformers tries to reach the hub for metadata even when
# every weight is already cached, and dies on DNS resolution.
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

echo "=== node $(hostname) | $(date) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

python3 - <<'PY'
import time
from wmp.backends.hf import HFBackend
from wmp.ledger import CallLedger
from wmp.world_model import SYSTEM, build_prompt, parse_prediction, Belief
from wmp.envs import Vault, generate, make_family, legal_actions
from wmp.envs.vault import initial_state

ledger = CallLedger()
backend = HFBackend("Qwen/Qwen2.5-1.5B-Instruct", ledger=ledger)
print("loaded; device:", backend.model.device)

world = generate(seed=0, tier="hard", family=make_family("smoke", "hard"))
state = initial_state(world)
belief = Belief(observation=state.observe("You are in the vault."))
actions = legal_actions(state)

t0 = time.time()
prompts = [build_prompt(belief, a) for a in actions]
outs = backend.generate(prompts, system=SYSTEM, max_tokens=128)
dt = time.time() - t0

for a, c in zip(actions, outs):
    guess = parse_prediction(c.text, belief, a)
    print(f"  {str(a):<34} -> {c.text.strip()[:90]!r}")
    print(f"  {'':34}    parsed: {guess.to_dict() if guess else None}")

print(f"\n{len(actions)} prompts in {dt:.1f}s")
print("ledger:", ledger.to_dict())
print(f"throughput: {ledger.total_tokens/dt:.0f} tok/s")
PY

echo "=== finished $(date) ==="
