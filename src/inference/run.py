"""Bounded, deterministic planner loop for one LifeMate sample."""

from __future__ import annotations

import hashlib
import json
import logging
import time
from dataclasses import dataclass, field
from typing import Any

from src.agent.context_builder import ContextBuilder
from src.agent.schema import ParseError, SchemaError, SchemaValidator
from src.agent.qwen_planner import QwenPlanner
from src.agent.ollama_planner import OllamaPlanner
from src.common.config import Config
from src.agent.prompts import build_tool_observation
from src.agent.thought_parser import ThoughtParser


LOGGER = logging.getLogger(__name__)


@dataclass
class Intent:
    action: str
    tool: str | None = None
    arguments: dict[str, Any] = field(default_factory=dict)
    reason: str = ""

    def fingerprint(self) -> str:
        payload = json.dumps(
            {"tool": self.tool, "arguments": self.arguments},
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "Intent":
        arguments = value.get("arguments", {})
        if not isinstance(arguments, dict):
            raise SchemaError("intent.arguments must be an object")
        return cls(
            action=str(value.get("action", "")),
            tool=value.get("tool") or value.get("name"),
            arguments=arguments,
            reason=str(value.get("reason", "")),
        )


@dataclass
class AgentState:
    agent_turns: int = 0
    tool_calls_count: int = 0
    parse_retries: int = 0
    schema_errors: int = 0
    noop_failures: int = 0
    duplicate_calls: int = 0
    start_time: float = field(default_factory=time.monotonic)
    call_fingerprints: dict[str, int] = field(default_factory=dict)
    messages: list[dict] = field(default_factory=list)
    stop_reason: str | None = None

    @property
    def elapsed(self) -> float:
        return time.monotonic() - self.start_time


class AgentLoop:
    def __init__(
        self,
        planner: QwenPlanner,
        validator: SchemaValidator,
        context_builder: ContextBuilder,
        cfg: Config,
        logger: logging.Logger | None = None,
    ) -> None:
        self.planner = planner
        self.validator = validator
        self.context_builder = context_builder
        self.cfg = cfg
        self.logger = logger or LOGGER

    @staticmethod
    def _observation(message: str) -> dict[str, str]:
        return {"role": "user", "content": message}

    @staticmethod
    def _tool_observation(intent: Intent, result: dict) -> dict[str, str]:
        payload = {
            **result,
            "_executed": {"name": intent.tool, "arguments": intent.arguments},
        }
        return AgentLoop._observation(build_tool_observation(payload))

    def _next_action(self, state: AgentState) -> str:
        if isinstance(self.planner, OllamaPlanner):
            return self.planner.next_action(
                state.messages, self.cfg.MAX_NEW_TOKENS,
                deadline=state.start_time + self.cfg.HARD_DEADLINE_SEC,
            )
        return self.planner.next_action(state.messages, self.cfg.MAX_NEW_TOKENS)

    def _recover_duplicate(self, state: AgentState) -> bool:
        state.duplicate_calls += 1
        if state.duplicate_calls > 1 or state.agent_turns >= self.cfg.MAX_AGENT_TURNS:
            state.stop_reason = "duplicate_call"
            return False
        state.messages.append(self._observation(
            "duplicate_call: This tool and these arguments were already executed. "
            "Use the existing result and select a different next step, or finish if complete."
        ))
        return True

    @staticmethod
    def _resolve_profile_aliases(arguments: dict[str, Any], profile: dict[str, Any]) -> dict[str, Any]:
        aliases = {
            "nhà": profile.get("home_address"),
            "nha": profile.get("home_address"),
            "nhà riêng": profile.get("home_address"),
            "nha rieng": profile.get("home_address"),
            "công ty": profile.get("work_address"),
            "cong ty": profile.get("work_address"),
            "chỗ làm": profile.get("work_address"),
            "cho lam": profile.get("work_address"),
        }

        def visit(value: Any) -> Any:
            if isinstance(value, dict):
                return {key: visit(child) for key, child in value.items()}
            if isinstance(value, list):
                return [visit(child) for child in value]
            if isinstance(value, str):
                return aliases.get(value.strip().casefold(), value)
            return value

        return visit(arguments)

    def _write_log(self, item: dict, state: AgentState) -> None:
        try:
            from src.inference.result_builder import AgentRunLog, ResultBuilder

            run_log = AgentRunLog(
                sample_id=str(item.get("id", "")),
                elapsed_ms=round(state.elapsed * 1000, 3),
                agent_turns=state.agent_turns,
                tool_calls_count=state.tool_calls_count,
                schema_errors=state.schema_errors,
                noop_failures=state.noop_failures,
                parse_retries=state.parse_retries,
                stop_reason=state.stop_reason,
            )
            ResultBuilder().write_run_log(run_log, self.cfg.log_dir)
        except OSError as exc:  # logging must never break inference
            self.logger.warning("Unable to write agent run log: %s", exc)

    def run(
        self,
        item: dict,
        env: Any,
        transcript: str,
        transcript_history: list[dict],
        *,
        started_at: float | None = None,
    ) -> AgentState:
        state = AgentState()
        if started_at is not None:
            state.start_time = started_at
        state.messages = self.context_builder.build_messages(item, transcript, transcript_history)
        parse_failures = 0

        while True:
            if state.elapsed >= self.cfg.HARD_DEADLINE_SEC:
                state.stop_reason = "hard_deadline"
                break
            if state.agent_turns >= self.cfg.MAX_AGENT_TURNS:
                state.stop_reason = "max_agent_turns"
                break
            if state.agent_turns >= 1 and state.elapsed >= self.cfg.SOFT_DEADLINE_SEC:
                state.stop_reason = "soft_deadline"
                break

            state.agent_turns += 1
            try:
                raw = self._next_action(state)
            except TimeoutError:
                state.stop_reason = "hard_deadline"
                break
            if state.elapsed >= self.cfg.HARD_DEADLINE_SEC:
                state.stop_reason = "hard_deadline"
                break
            state.messages.append({"role": "assistant", "content": raw})
            try:
                intent = Intent.from_dict(self.validator.parse_intent(raw))
                parse_failures = 0
            except (ParseError, SchemaError) as exc:
                parse_failures += 1
                state.parse_retries += 1
                if parse_failures > self.cfg.MAX_PARSE_RETRIES:
                    state.stop_reason = "parse_error"
                    break
                state.messages.append(self._observation("parse_error: " + str(exc)))
                continue

            if intent.action in {"done", "waiting_for_user"}:
                state.stop_reason = intent.action
                break
            if intent.action == "ask_missing_info":
                intent.action, intent.tool = "call", "sys.ask_missing_info"
            if intent.action != "call" or not intent.tool:
                state.stop_reason = "invalid_action"
                break
            if state.tool_calls_count >= self.cfg.MAX_TOOL_CALLS:
                state.stop_reason = "max_tool_calls"
                break

            profile = (item.get("context") or {}).get("user_profile") or {}
            intent.arguments = self.validator.normalize_arguments(
                self._resolve_profile_aliases(intent.arguments, profile),
                (item.get("context") or {}).get("current_time", ""),
                (item.get("context") or {}).get("timezone", self.cfg.timezone),
            )
            fingerprint = intent.fingerprint()
            count = state.call_fingerprints.get(fingerprint, 0)
            if count >= self.cfg.MAX_SAME_CALL_REPEAT:
                if self._recover_duplicate(state):
                    continue
                break

            try:
                valid, error = self.validator.validate_call(
                    env, {"tool": intent.tool, "arguments": intent.arguments}
                )
            except Exception as exc:
                valid, error = False, f"validation exception: {exc}"
            if not valid:
                state.schema_errors += 1
                state.messages.append(self._observation("schema_error: " + (error or "rejected")))
                continue

            try:
                result = env.call(intent.tool, intent.arguments)
            except Exception as exc:
                result = {"ok": False, "error": f"tool exception: {exc}"}
            state.tool_calls_count += 1
            state.call_fingerprints[fingerprint] = count + 1
            if not isinstance(result, dict):
                result = {"ok": False, "error": "tool returned non-object"}
            state.messages.append(self._tool_observation(intent, result))
            if result.get("waiting_for_user") is True:
                state.stop_reason = "ask_missing_info" if intent.tool == "sys.ask_missing_info" else "waiting_for_user"
                break
            is_noop = result.get("ok") is True and result.get("done") is False
            if is_noop:
                state.noop_failures += 1
            else:
                state.noop_failures = 0
            if result.get("ok") is False:
                state.stop_reason = "tool_error"
                break
            if state.noop_failures >= self.cfg.MAX_NOOP_FAILURES:
                state.stop_reason = "max_noop_failures"
                break

        self._write_log(item, state)
        return state


class ReactAgentLoop(AgentLoop):
    """AgentLoop variant that strips and retains ReAct thinking blocks."""

    def __init__(self, planner: Any, validator: SchemaValidator, context_builder: ContextBuilder,
                 cfg: Config, logger: logging.Logger | None = None) -> None:
        super().__init__(planner, validator, context_builder, cfg, logger)
        self._thought_parser = ThoughtParser(cfg.MAX_THINKING_TOKENS)

    def run(self, item: dict, env: Any, transcript: str, transcript_history: list[dict], *, started_at: float | None = None) -> AgentState:
        state = AgentState()
        if started_at is not None:
            state.start_time = started_at
        state.messages = self.context_builder.build_messages(item, transcript, transcript_history)
        parse_failures = 0
        while True:
            if state.elapsed >= self.cfg.HARD_DEADLINE_SEC:
                state.stop_reason = "hard_deadline"; break
            if state.agent_turns >= self.cfg.MAX_AGENT_TURNS:
                state.stop_reason = "max_agent_turns"; break
            if state.agent_turns >= 1 and state.elapsed >= self.cfg.SOFT_DEADLINE_SEC:
                state.stop_reason = "soft_deadline"; break
            state.agent_turns += 1
            try:
                raw = self._next_action(state)
            except TimeoutError:
                state.stop_reason = "hard_deadline"; break
            if state.elapsed >= self.cfg.HARD_DEADLINE_SEC:
                state.stop_reason = "hard_deadline"; break
            split = self._thought_parser.split(raw)
            state.messages.append({"role": "assistant", "content": raw})
            try:
                intent = Intent.from_dict(self.validator.parse_intent(split.json_text))
                parse_failures = 0
            except (ParseError, SchemaError) as exc:
                parse_failures += 1; state.parse_retries += 1
                if parse_failures > self.cfg.MAX_PARSE_RETRIES:
                    state.stop_reason = "parse_error"; break
                state.messages.append(self._observation("parse_error: " + str(exc)))
                continue
            if intent.action in {"done", "waiting_for_user"}:
                state.stop_reason = intent.action; break
            if intent.action == "ask_missing_info":
                intent.action, intent.tool = "call", "sys.ask_missing_info"
            if intent.action != "call" or not intent.tool:
                state.stop_reason = "invalid_action"; break
            if state.tool_calls_count >= self.cfg.MAX_TOOL_CALLS:
                state.stop_reason = "max_tool_calls"; break
            intent.arguments = self.validator.normalize_arguments(
                self._resolve_profile_aliases(intent.arguments, (item.get("context") or {}).get("user_profile") or {}),
                (item.get("context") or {}).get("current_time", ""),
                (item.get("context") or {}).get("timezone", self.cfg.timezone),
            )
            fingerprint = intent.fingerprint()
            count = state.call_fingerprints.get(fingerprint, 0)
            if count >= self.cfg.MAX_SAME_CALL_REPEAT:
                if self._recover_duplicate(state):
                    continue
                break
            try:
                valid, error = self.validator.validate_call(env, {"tool": intent.tool, "arguments": intent.arguments})
            except Exception as exc:
                valid, error = False, f"validation exception: {exc}"
            if not valid:
                state.schema_errors += 1
                state.messages.append(self._observation("schema_error: " + (error or "rejected")))
                continue
            try:
                result = env.call(intent.tool, intent.arguments)
            except Exception as exc:
                result = {"ok": False, "error": f"tool exception: {exc}"}
            state.tool_calls_count += 1; state.call_fingerprints[fingerprint] = count + 1
            if not isinstance(result, dict):
                result = {"ok": False, "error": "tool returned non-object"}
            state.messages.append(self._tool_observation(intent, result))
            if result.get("waiting_for_user") is True:
                state.stop_reason = "ask_missing_info" if intent.tool == "sys.ask_missing_info" else "waiting_for_user"; break
            state.noop_failures = state.noop_failures + 1 if result.get("ok") is True and result.get("done") is False else 0
            if result.get("ok") is False:
                state.stop_reason = "tool_error"; break
            if state.noop_failures >= self.cfg.MAX_NOOP_FAILURES:
                state.stop_reason = "max_noop_failures"; break
        self._write_log(item, state)
        return state


def _resolve_dataset_root(cfg: Config) -> Any:
    """Resolve the mounted dataset root without inspecting environment state."""

    if cfg.dataset_root is not None:
        return cfg.dataset_root
    if (cfg.root / cfg.split / f"{cfg.split}.jsonl").is_file():
        return cfg.root
    bundled = cfg.root / "train+public_test"
    if (bundled / cfg.split / f"{cfg.split}.jsonl").is_file():
        return bundled
    return cfg.root


def infer(item: dict, cfg: Config, asr: Any, planner: QwenPlanner, retriever: Any | None = None, *, use_gold_transcript: bool = False) -> dict:
    """Run one sample through ASR, context, bounded AgentLoop and ToolEnv.

    ToolEnv is constructed exactly once. On a recoverable pipeline exception,
    the already-created environment is used to emit a valid fallback line.
    """

    from pathlib import Path

    from src.agent.schema import SchemaValidator
    from src.asr.gipformer_onnx import HistoryBuilder
    from src.inference.result_builder import ResultBuilder
    from src.inference.toolenv_adapter import ToolEnvAdapter

    started_at = time.monotonic()
    if use_gold_transcript and cfg.split != "train":
        raise ValueError("Gold transcripts are only available for train evaluation")
    dataset_root = _resolve_dataset_root(cfg)
    try:
        from zaic_tools import ToolEnv
    except ImportError as exc:
        raise RuntimeError("zaic_tools is required for end-to-end inference") from exc

    sample_id = str(item.get("id", ""))
    env = ToolEnv(cfg.split, sample_id, root=dataset_root)
    adapter = ToolEnvAdapter(env, (item.get("context") or {}).get("installed_apps") or {})
    builder = ResultBuilder()
    try:
        audio_root = Path(dataset_root) / cfg.split
        history_builder = HistoryBuilder(asr, audio_root=audio_root, logger=LOGGER)
        transcript_history = history_builder.build(
            item, current_transcript=item["audio_text"] if use_gold_transcript else None,
        )
        transcript = history_builder.last_transcript
        catalog_path = Path(dataset_root) / cfg.split / f"{cfg.split}_tools_catalog.json"
        catalog = None
        if catalog_path.is_file():
            try:
                catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                LOGGER.warning("Unable to load tool catalog: %s", catalog_path)
        context_builder = ContextBuilder(cfg, catalog=catalog, logger=LOGGER, retriever=retriever)
        if isinstance(planner, OllamaPlanner) and planner.track_goal:
            installed = (item.get("context") or {}).get("installed_apps") or {}
            planner.tool_kinds = {
                tool["name"]: tool["kind"]
                for tool in context_builder.build_tool_schemas(installed, context_builder.catalog)
                if "kind" in tool
            }
        loop_cls = ReactAgentLoop if cfg.ENABLE_REACT else AgentLoop
        loop = loop_cls(planner, SchemaValidator(), context_builder, cfg, logger=LOGGER)
        loop.run(item, adapter, transcript, transcript_history, started_at=started_at)
        return builder.build_line(sample_id, adapter)
    except Exception:
        LOGGER.exception("Inference failed for sample=%s", sample_id)
        return builder.build_fallback_line(sample_id, adapter)

