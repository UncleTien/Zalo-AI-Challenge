"""Parser for optional ReAct ``<think>...</think>`` scratchpads."""

from __future__ import annotations

import logging
import re
from typing import NamedTuple


LOGGER = logging.getLogger(__name__)
_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)


class SplitResult(NamedTuple):
    thinking: str
    json_text: str


class ThoughtParser:
    """Separate the first thinking block from the planner JSON."""

    def __init__(self, max_thinking_tokens: int = 256) -> None:
        self._max_thinking_chars = max(0, int(max_thinking_tokens)) * 4

    def split(self, raw_text: str) -> SplitResult:
        if not isinstance(raw_text, str):
            return SplitResult("", "")
        match = _THINK_RE.search(raw_text)
        if match is None:
            return SplitResult("", raw_text)
        thinking = match.group(1)
        if len(thinking) > self._max_thinking_chars:
            LOGGER.warning(
                "Thinking block truncated: %d chars > limit %d",
                len(thinking), self._max_thinking_chars,
            )
            thinking = thinking[: self._max_thinking_chars]
        json_text = (raw_text[: match.start()] + raw_text[match.end() :]).strip()
        return SplitResult(thinking, json_text)
