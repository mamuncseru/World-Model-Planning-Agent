"""A deterministic, offline stand-in for a language model.

Purpose: let everything downstream of the backend — the planner, the runner, the
analysis, the report — be developed and tested with no GPU and no network, in
milliseconds. No reported result comes from here.

It is not a simulator of a *good* model. It returns a fixed reply per prompt
pattern, which is enough to exercise plumbing, batching, and ledger accounting.
The thing that has to behave like a fallible dynamics model is
`MockWorldModel`, which sits a layer up and can be tuned to a measured accuracy;
putting that behaviour here instead would mean the backend had to understand the
gridworld, and the backend interface would stop being about language models.
"""

from __future__ import annotations

import hashlib
from typing import Callable, Sequence

from ..ledger import WORLD_MODEL, CallLedger
from .base import Completion, LLMBackend


class MockBackend(LLMBackend):
    """Returns canned text and charges the ledger as a real backend would."""

    name = "mock"

    def __init__(
        self,
        responder: Callable[[str], str] | None = None,
        *,
        ledger: CallLedger | None = None,
    ):
        super().__init__(ledger)
        self.responder = responder or (lambda prompt: "{}")
        self.prompts: list[str] = []

    def count_tokens(self, text: str) -> int:
        """~4 characters per token, the usual English rule of thumb."""
        return max(1, len(text) // 4)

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
        self.prompts.extend(prompts)
        completions = []
        total_prompt = 0
        total_completion = 0
        for prompt in prompts:
            text = self.responder(prompt)
            p = self.count_tokens(prompt) + (self.count_tokens(system) if system else 0)
            c = self.count_tokens(text)
            total_prompt += p
            total_completion += c
            completions.append(
                Completion(
                    text=text, prompt_tokens=p, completion_tokens=c, finish_reason="stop"
                )
            )
        self.ledger.charge(
            stage,
            prompt_tokens=total_prompt,
            completion_tokens=total_completion,
            calls=len(prompts),
        )
        return completions


def hash_choice(prompt: str, options: Sequence[str]) -> str:
    """Pick deterministically from `options` based on prompt content.

    Lets a mock be varied without being random: the same prompt always gets the
    same reply, so a failing test fails the same way twice.
    """
    digest = hashlib.blake2b(prompt.encode(), digest_size=8).digest()
    return options[int.from_bytes(digest, "big") % len(options)]
