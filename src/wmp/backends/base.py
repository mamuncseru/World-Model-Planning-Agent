"""The backend interface every LLM call in this project goes through.

One interface, two implementations (`mock`, `hf`). Agents and world models are
written against this and never import a concrete backend, which is what lets the
planner, the analysis, and the report be developed and tested on a laptop and
then run unchanged on an A40.

Two design choices carry weight:

*Requests are batched by construction.* A planner expanding a beam wants to
imagine many `(state, action)` pairs at once, and issuing them one at a time
would leave the GPU idle for most of the wall clock. Taking a list of prompts
lets the caller hand the backend all the work it has in flight, so the backend
can pack it however the hardware likes. This is why `generate` takes a sequence
even though some callers pass a single element.

*The backend charges the ledger, not the caller.* Compute spent is the
denominator of every result in this project, so it is measured at the only place
that knows the true count — the tokenizer — rather than estimated by the code
being measured.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Sequence

from ..ledger import WORLD_MODEL, CallLedger


@dataclass(frozen=True)
class Completion:
    """One generated continuation, with the accounting needed to price it."""

    text: str
    prompt_tokens: int
    completion_tokens: int
    finish_reason: str  # "stop" | "length" | "stop_sequence"

    @property
    def truncated(self) -> bool:
        return self.finish_reason == "length"


class LLMBackend(ABC):
    """A source of completions that charges a shared ledger."""

    name: str = "base"

    def __init__(self, ledger: CallLedger | None = None):
        # A backend always has a ledger; passing one in is how several backends
        # (a small policy model plus a large world model, say) come to share one
        # accounting of a run.
        self.ledger = ledger if ledger is not None else CallLedger()

    @abstractmethod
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
        """Generate one continuation per prompt, in prompt order.

        Implementations must charge `self.ledger` under `stage` for every token
        processed — including for completions the caller ultimately discards,
        such as pruned branches of a beam.
        """

    @abstractmethod
    def count_tokens(self, text: str) -> int:
        """Token length under this backend's tokenizer."""

    def one(self, prompt: str, **kwargs) -> Completion:
        """Convenience for the single-prompt case."""
        return self.generate([prompt], **kwargs)[0]
