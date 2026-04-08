"""Token counting utilities for GRIP benchmark."""

from __future__ import annotations

import tiktoken

# Use cl100k_base as a reasonable approximation for most models.
# Qwen uses its own tokenizer but this is close enough for sizing filler.
_enc = tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    """Count tokens in a string."""
    return len(_enc.encode(text))


def count_message_tokens(messages: list[dict[str, str]]) -> int:
    """
    Count approximate tokens in a chat message list.
    Adds ~4 tokens per message for role/formatting overhead.
    """
    total = 0
    for msg in messages:
        total += count_tokens(msg["content"]) + 4
    return total
