"""Small, dependency-free retrieval index for local train examples."""

from __future__ import annotations

import json
import math
import re
import unicodedata
from pathlib import Path
from typing import Any


_TOKEN_RE = re.compile(r"[a-z0-9]+", re.IGNORECASE)


def _tokens(text: str) -> set[str]:
    text = unicodedata.normalize("NFKD", text or "")
    text = "".join(char for char in text if not unicodedata.combining(char))
    return set(_TOKEN_RE.findall(text.casefold()))


class ExampleRetriever:
    """Retrieve high-confidence labelled examples from the train split only."""

    def __init__(self, dataset_path: str | Path, limit: int = 2, threshold: float = 0.42, *, exclude_ids=()) -> None:
        self.limit = max(1, int(limit))
        self.threshold = float(threshold)
        self._rows: list[dict[str, Any]] = []
        path = Path(dataset_path)
        if not path.is_file():
            return
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except OSError:
            return
        for line in lines:
            try:
                row = json.loads(line)
            except (TypeError, json.JSONDecodeError):
                continue
            row_id = str(row.get("id", ""))
            text = row.get("audio_text")
            calls = (row.get("label") or {}).get("tool_calls")
            if row_id in exclude_ids or row_id.startswith("public_") or not isinstance(text, str) or not text.strip():
                continue
            if not isinstance(calls, list):
                continue
            self._rows.append({"id": row_id, "text": text.strip(), "tokens": _tokens(text), "tool_calls": calls})

    def retrieve(self, text: str) -> list[dict[str, Any]]:
        query = _tokens(text)
        if not query:
            return []
        ranked: list[tuple[float, dict[str, Any]]] = []
        for row in self._rows:
            overlap = len(query & row["tokens"])
            if overlap == 0:
                continue
            score = overlap / math.sqrt(len(query) * len(row["tokens"]))
            if score >= self.threshold:
                ranked.append((score, row))
        ranked.sort(key=lambda item: (-item[0], item[1]["id"]))
        return [
            {"id": row["id"], "text": row["text"], "tool_calls": row["tool_calls"], "score": round(score, 4)}
            for score, row in ranked[: self.limit]
        ]
