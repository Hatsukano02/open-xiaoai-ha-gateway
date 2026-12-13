"""LLM client providers (OpenCode Go / OpenAI-compatible relay)."""

from .ocg import OCGClient, sanitize_for_speech

__all__ = ["OCGClient", "sanitize_for_speech"]
