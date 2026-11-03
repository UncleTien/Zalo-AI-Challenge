"""Dataset loading and deterministic train/validation splitting."""

from __future__ import annotations

import json
import logging
import random
from pathlib import Path
from typing import Iterable, Iterator


LOGGER = logging.getLogger(__name__)
SUPPORTED_SPLITS = frozenset({"train", "public_test", "private_test"})


class DatasetLoader:
    """Read challenge JSONL files without mutating their records."""

    def __init__(self, logger: logging.Logger | None = None) -> None:
        self.logger = logger or LOGGER

    def load(self, split: str, root: str | Path) -> Iterator[dict]:
        """Yield valid JSON objects from ``<root>/<split>/<split>.jsonl``.

        Malformed lines are logged and skipped. Records are returned as parsed
        dictionaries so train-only fields such as ``audio_text`` and ``label``
        remain available while public/private records remain untouched.
        """

        if split not in SUPPORTED_SPLITS:
            supported = ", ".join(sorted(SUPPORTED_SPLITS))
            raise ValueError(f"unsupported split {split!r}; expected one of {supported}")

        path = Path(root) / split / f"{split}.jsonl"
        if not path.is_file():
            raise FileNotFoundError(f"dataset file not found: {path}")

        with path.open("r", encoding="utf-8") as handle:
            for line_number, raw_line in enumerate(handle, start=1):
                if not raw_line.strip():
                    continue
                try:
                    record = json.loads(raw_line)
                except json.JSONDecodeError as exc:
                    self.logger.error(
                        "Skipping malformed JSON: split=%s line=%d error=%s",
                        split,
                        line_number,
                        exc,
                    )
                    continue
                if not isinstance(record, dict):
                    self.logger.error(
                        "Skipping non-object JSON: split=%s line=%d",
                        split,
                        line_number,
                    )
                    continue
                yield record

    @staticmethod
    def create_validation_split(
        train_data: Iterable[dict], seed: int, validation_fraction: float = 0.1
    ) -> tuple[list[dict], list[dict]]:
        """Return deterministic ``(train_subset, validation_subset)`` lists."""

        if not 0.0 <= validation_fraction < 1.0:
            raise ValueError("validation_fraction must be in [0.0, 1.0)")

        records = list(train_data)
        if not records or validation_fraction == 0.0:
            return records, []

        indices = list(range(len(records)))
        random.Random(seed).shuffle(indices)
        validation_size = max(1, int(round(len(records) * validation_fraction)))
        validation_size = min(validation_size, max(0, len(records) - 1))
        validation_indices = set(indices[:validation_size])
        train_subset = [record for index, record in enumerate(records) if index not in validation_indices]
        validation_subset = [record for index, record in enumerate(records) if index in validation_indices]
        return train_subset, validation_subset

    def load_validation_split(
        self,
        root: str | Path,
        seed: int = 42,
        validation_fraction: float = 0.1,
    ) -> tuple[list[dict], list[dict]]:
        """Create a fixed split from *train only*.

        This convenience method deliberately never opens ``public_test`` or
        ``private_test`` and returns copies of the train records.
        """

        train = list(self.load("train", root))
        return self.create_validation_split(train, seed, validation_fraction)
