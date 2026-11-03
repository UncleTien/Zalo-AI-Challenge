"""Submission serialization and non-submission agent run diagnostics."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


@dataclass
class ToolCallRecord:
    turn: int
    name: str
    arguments: dict[str, Any]
    result: dict[str, Any]
    elapsed_ms: float
    was_schema_error: bool = False
    was_noop: bool = False


@dataclass
class AgentRunLog:
    sample_id: str
    elapsed_ms: float
    agent_turns: int
    tool_calls_count: int
    schema_errors: int
    noop_failures: int
    parse_retries: int
    stop_reason: str | None
    records: list[ToolCallRecord] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ResultBuilder:
    """Build exactly the public submission contract, without debug fields."""

    def build_line(self, sample_id: str, env: Any) -> dict[str, Any]:
        return {
            "id": sample_id,
            "tool_calls": env.get_tool_calls(),
            "state_hash": env.get_state_hash(),
        }

    def build_fallback_line(self, sample_id: str, env: Any) -> dict[str, Any]:
        """Return a valid line after a recoverable sample-level failure."""
        try:
            return self.build_line(sample_id, env)
        except Exception:
            # No synthetic hash is ever manufactured. ``None`` makes a hash
            # I/O failure explicit while preserving one output line/sample.
            return {"id": sample_id, "tool_calls": [], "state_hash": None}

    def write_submission(self, results: Iterable[dict[str, Any]], output_path: str | Path) -> None:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="\n") as handle:
            for result in results:
                line = {
                    "id": result.get("id", ""),
                    "tool_calls": result.get("tool_calls") or [],
                    "state_hash": result.get("state_hash"),
                }
                handle.write(json.dumps(line, ensure_ascii=False, separators=(",", ":")) + "\n")

    def write_run_log(
        self,
        run_log: AgentRunLog,
        log_dir: str | Path,
        timestamp: datetime | None = None,
    ) -> Path:
        """Append diagnostics to a timestamped JSONL file, never submission."""

        moment = timestamp or datetime.now(timezone.utc)
        stamp = moment.strftime("%Y%m%dT%H%M%SZ")
        path = Path(log_dir) / f"run_{stamp}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(run_log.to_dict(), ensure_ascii=False, sort_keys=True) + "\n")
        return path

