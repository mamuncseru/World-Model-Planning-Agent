"""The single source of truth for compute spent.

Every agent in this project shares one ledger and **no agent accounts for its
own cost**. That inversion is deliberate. The headline claim under test is that
a planner's extra inference buys more than the same budget handed to a reactive
agent, so if a component could self-report its spend it could also flatter
itself. Instead the backend charges the ledger as a side effect of doing the
work, and the agent never touches it.

Calls are tracked alongside tokens because the two say different things about a
planner. A beam of 8 over a horizon of 5 is ~40 sequential model calls to choose
one action: the token count captures the money, the call count captures the
latency, and a planner can look cheap on one while being unusable on the other.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

# Stages are tracked separately so a result can be broken down by where the
# compute actually went — the difference between "planning is expensive" and
# "our value function is expensive" is invisible in a single total.
WORLD_MODEL = "world_model"  # imagined transitions
POLICY = "policy"  # choosing or proposing actions
VALUE = "value"  # scoring imagined outcomes
REVISION = "revision"  # updating the rule memory after a surprise


@dataclass(frozen=True)
class Charge:
    stage: str
    prompt_tokens: int
    completion_tokens: int
    calls: int

    @property
    def total(self) -> int:
        return self.prompt_tokens + self.completion_tokens


@dataclass
class CallLedger:
    """Append-only record of compute spent, breakable down by stage."""

    charges: list[Charge] = field(default_factory=list)

    def charge(
        self, stage: str, prompt_tokens: int, completion_tokens: int, calls: int = 1
    ) -> None:
        if prompt_tokens < 0 or completion_tokens < 0 or calls < 0:
            raise ValueError(f"negative charge: {prompt_tokens}/{completion_tokens}/{calls}")
        self.charges.append(Charge(stage, prompt_tokens, completion_tokens, calls))

    # --- totals -----------------------------------------------------------
    @property
    def prompt_tokens(self) -> int:
        return sum(c.prompt_tokens for c in self.charges)

    @property
    def completion_tokens(self) -> int:
        return sum(c.completion_tokens for c in self.charges)

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    @property
    def calls(self) -> int:
        return sum(c.calls for c in self.charges)

    def by_stage(self) -> dict[str, dict[str, int]]:
        out: dict[str, dict[str, int]] = defaultdict(
            lambda: {"prompt_tokens": 0, "completion_tokens": 0, "total": 0, "calls": 0}
        )
        for c in self.charges:
            s = out[c.stage]
            s["prompt_tokens"] += c.prompt_tokens
            s["completion_tokens"] += c.completion_tokens
            s["total"] += c.total
            s["calls"] += c.calls
        return dict(out)

    def mark(self) -> int:
        """A cursor into the charge log, for measuring one episode inside a run."""
        return len(self.charges)

    def since(self, mark: int) -> "CallLedger":
        """The sub-ledger of charges recorded after `mark`."""
        return CallLedger(charges=self.charges[mark:])

    def __len__(self) -> int:
        return len(self.charges)

    def to_dict(self) -> dict:
        return {
            "calls": self.calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "by_stage": self.by_stage(),
        }
