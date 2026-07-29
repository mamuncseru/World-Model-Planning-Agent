"""The real backend: a local HuggingFace model on the cluster's GPUs.

Imports of `torch` and `transformers` are deferred into `__init__` so that the
rest of the package — the environment, the planner, the analysis, the tests —
stays importable on a machine with neither. Tests must run without a GPU, and a
top-level import here would quietly make that impossible.

Batching is left-padded because these are decoder-only models: right padding
puts pad tokens between the prompt and the first generated token, and the model
happily continues from the padding. The symptom is not a crash but a quiet drop
in output quality on every batch of size > 1, which in this project would look
exactly like "the world model is inaccurate".

Model ids are resolved to a local snapshot directory before loading, because the
GPU nodes on this cluster have no route to the internet. See `_resolve`.
"""

from __future__ import annotations

import os
from typing import Sequence

from ..ledger import WORLD_MODEL, CallLedger
from .base import Completion, LLMBackend


def _resolve(model_id: str) -> str:
    """Turn a hub id into a local path, so nothing reaches for the network.

    Setting `HF_HUB_OFFLINE` is not sufficient. `transformers` inspects the
    tokenizer's provenance on load and, for anything that is not already a local
    directory, calls the hub API to do it — which on an air-gapped compute node
    fails on DNS, and with offline mode set fails on `OfflineModeIsEnabled`.
    Every weight can be sitting in the cache and the load still dies.

    Handing it a directory takes that branch out of play entirely. Falls back to
    the original id if the snapshot is not cached, so the error the caller sees
    is the real one ("not downloaded") rather than a confusing network trace.
    """
    if os.path.isdir(model_id):
        return model_id
    try:
        from huggingface_hub import snapshot_download

        return snapshot_download(model_id, local_files_only=True)
    except Exception:
        return model_id


class HFBackend(LLMBackend):
    """Batched chat generation over a local causal LM."""

    def __init__(
        self,
        model_id: str,
        *,
        ledger: CallLedger | None = None,
        dtype: str = "bfloat16",
        device_map: str = "auto",
        max_batch: int = 32,
    ):
        super().__init__(ledger)
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._torch = torch
        self.name = model_id
        self.max_batch = max_batch
        path = _resolve(model_id)

        self.tokenizer = AutoTokenizer.from_pretrained(path, padding_side="left")
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModelForCausalLM.from_pretrained(
            path, torch_dtype=getattr(torch, dtype), device_map=device_map
        )
        self.model.eval()

    def count_tokens(self, text: str) -> int:
        return len(self.tokenizer(text, add_special_tokens=False)["input_ids"])

    def generate(
        self,
        prompts: Sequence[str],
        *,
        system: str | None = None,
        max_tokens: int = 256,
        temperature: float = 0.0,
        stop: Sequence[str] | None = None,
        stage: str = WORLD_MODEL,
    ) -> list[Completion]:
        out: list[Completion] = []
        for i in range(0, len(prompts), self.max_batch):
            out.extend(
                self._generate_batch(
                    list(prompts[i : i + self.max_batch]), system, max_tokens, temperature, stage
                )
            )
        return out

    def _generate_batch(
        self,
        prompts: list[str],
        system: str | None,
        max_tokens: int,
        temperature: float,
        stage: str,
    ) -> list[Completion]:
        torch = self._torch
        texts = [self._as_chat(p, system) for p in prompts]
        encoded = self.tokenizer(texts, return_tensors="pt", padding=True).to(self.model.device)
        prompt_len = encoded["input_ids"].shape[1]

        kwargs = dict(
            max_new_tokens=max_tokens,
            pad_token_id=self.tokenizer.pad_token_id,
        )
        if temperature <= 1e-6:
            kwargs["do_sample"] = False
        else:
            kwargs.update(do_sample=True, temperature=temperature, top_p=0.95)

        with torch.inference_mode():
            generated = self.model.generate(**encoded, **kwargs)

        completions: list[Completion] = []
        total_prompt = 0
        total_completion = 0
        for row, text in zip(generated, texts):
            new_tokens = row[prompt_len:]
            # Padding is left-side, so the true prompt length is the unpadded
            # count — charging the padded width would inflate every batch's
            # cost by however much the longest prompt happened to be.
            real_prompt = self.count_tokens(text)
            kept = [t for t in new_tokens.tolist() if t != self.tokenizer.pad_token_id]
            decoded = self.tokenizer.decode(kept, skip_special_tokens=True)
            finish = "length" if len(kept) >= max_tokens else "stop"
            total_prompt += real_prompt
            total_completion += len(kept)
            completions.append(
                Completion(
                    text=decoded,
                    prompt_tokens=real_prompt,
                    completion_tokens=len(kept),
                    finish_reason=finish,
                )
            )

        self.ledger.charge(
            stage,
            prompt_tokens=total_prompt,
            completion_tokens=total_completion,
            calls=len(prompts),
        )
        return completions

    def _as_chat(self, prompt: str, system: str | None) -> str:
        messages = ([{"role": "system", "content": system}] if system else []) + [
            {"role": "user", "content": prompt}
        ]
        return self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
