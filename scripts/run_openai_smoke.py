#!/usr/bin/env python3
"""Run one API-planner smoke test without touching public/private test data."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from src.agent.openai_planner import OpenAIPlanner


def _load_dotenv(path: Path) -> None:
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-file", type=Path, default=Path(".env"))
    parser.add_argument("--model", default="gpt-4o-mini")
    parser.add_argument("--timeout", type=float, default=30.0)
    args = parser.parse_args()
    _load_dotenv(args.env_file)
    planner = OpenAIPlanner(model=args.model, timeout_sec=args.timeout)
    result = planner.next_action(
        [
            {"role": "system", "content": "Return exactly one JSON planner object with action=done."},
            {"role": "user", "content": "Smoke test. Do not call tools."},
        ],
        max_new_tokens=64,
    )
    parsed = json.loads(result)
    if not isinstance(parsed, dict) or parsed.get("action") not in {"done", "call", "ask_missing_info"}:
        raise RuntimeError("Smoke response is not a valid planner object")
    print(json.dumps({"ok": True, "model": args.model, "action": parsed.get("action")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
