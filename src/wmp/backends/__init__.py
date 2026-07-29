"""LLM backends. `hf` is deliberately not imported here — importing it pulls in
torch, and the rest of the package must stay usable without a GPU."""

from .base import Completion, LLMBackend
from .mock import MockBackend, hash_choice

__all__ = ["Completion", "LLMBackend", "MockBackend", "hash_choice"]
