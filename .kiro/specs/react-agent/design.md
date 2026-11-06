# Design Document — react-agent

## Overview

Feature **react-agent** mở rộng LifeMate Agent theo hai pha độc lập nhưng tích hợp nhất quán:

**Pha 1** cải thiện signal-to-noise của Qwen3.5-4B bằng cách làm phong phú `SYSTEM_PROMPT_TEMPLATE` (phân loại tool, nguyên tắc read-before-write, few-shot CoT tiếng Việt) và bổ sung các pattern thời gian tiếng Việt còn thiếu trong `time_utils.py`. Mục tiêu trực tiếp là hạ tỉ lệ `empty_tool_calls_rate` (hiện ~61.7%) mà không thay đổi bất kỳ flow code nào.

**Pha 2** giới thiệu cơ chế **ReAct (Reason–Act–Observe)**: mỗi turn Qwen được phép viết `<think>…</think>` scratchpad trước JSON action. `ThoughtParser` tách phần reasoning khỏi JSON intent trước khi chuyển sang `SchemaValidator`. `ReactAgentLoop` kế thừa toàn bộ stop conditions của `AgentLoop` hiện tại và chỉ được kích hoạt khi `cfg.ENABLE_REACT=True`, đảm bảo backward compatibility hoàn toàn.

**Ràng buộc cứng:**
- `ENABLE_REACT=False` → output bit-identical với baseline gốc
- Thinking text không bao giờ xuất hiện trong `tool arguments`, `tool_calls` hay `submission.jsonl`
- Không sửa `zaic_tools/` hay `*_environment/`
- Submission format `{"id", "tool_calls", "state_hash"}` không thay đổi
- Deterministic với cùng seed và model weights

---

## Architecture

### So sánh Baseline flow vs ReAct flow

```
╔══════════════════════════════════════════════════════════════════════════╗
║  BASELINE FLOW  (ENABLE_REACT=False — không thay đổi)                  ║
╠══════════════════════════════════════════════════════════════════════════╣
║                                                                          ║
║  infer(item, cfg, asr, planner)                                          ║
║    │                                                                      ║
║    ├─ HistoryBuilder.build()  ──►  transcript_history                    ║
║    ├─ ASR(audio)              ──►  transcript                            ║
║    ├─ ContextBuilder.build_messages()  ──►  messages[]                  ║
║    │                                                                      ║
║    └─ AgentLoop.run()                                                    ║
║         │                                                                ║
║         ├─[turn]─ planner.next_action(messages)  ──►  raw_text          ║
║         │            │                                                   ║
║         │            ▼                                                   ║
║         │         SchemaValidator.parse_intent(raw_text)  ──►  intent   ║
║         │            │                                                   ║
║         │            ▼                                                   ║
║         │         env.validate()  →  env.call()  ──►  result            ║
║         │            │                                                   ║
║         │            ▼                                                   ║
║         └─[loop]─ messages.append(observation)                          ║
║                                                                          ║
║    └─ ResultBuilder.build_line()                                         ║
╚══════════════════════════════════════════════════════════════════════════╝

╔══════════════════════════════════════════════════════════════════════════╗
║  REACT FLOW  (ENABLE_REACT=True)                                        ║
╠══════════════════════════════════════════════════════════════════════════╣
║                                                                          ║
║  infer(item, cfg, asr, planner)                                          ║
║    │                                                                      ║
║    ├─ HistoryBuilder.build()  ──►  transcript_history         [giống]   ║
║    ├─ ASR(audio)              ──►  transcript                 [giống]   ║
║    ├─ ContextBuilder.build_messages()  ──►  messages[]        [giống]   ║
║    │                                                                      ║
║    └─ ReactAgentLoop.run()                           [MỚI]              ║
║         │                                                                ║
║         ├─[REASON]─ planner.next_action(messages)  ──►  raw_text        ║
║         │                                                                ║
║         │           ThoughtParser.split(raw_text)                        ║
║         │              ──►  (thinking_text, json_text)                   ║
║         │                                                                ║
║         │           messages.append({role:"assistant",                   ║
║         │                            content: thinking+json}) ◄─ lưu   ║
║         │                                                                ║
║         ├─[ACT]────  SchemaValidator.parse_intent(json_text)            ║
║         │              ──►  intent                                       ║
║         │            env.validate()  →  env.call()  ──►  result         ║
║         │                                                                ║
║         └─[OBSERVE]─ messages.append(observation)                       ║
║                                                                          ║
║    └─ ResultBuilder.build_line()                              [giống]   ║
╚══════════════════════════════════════════════════════════════════════════╝
```

### Sơ đồ module sau khi hoàn thành feature

```
┌─────────────────────────────────────────────────────────────────────────┐
│  scripts/                                                               │
│    compare_baseline_react.py  [MỚI]                                     │
├────────────────────────────────────┬────────────────────────────────────┤
│  src/inference/run.py              │  evaluation/scorer.py              │
│    AgentLoop        [tồn tại]      │    InternalScorer  [tồn tại]       │
│    ReactAgentLoop   [MỚI]          │                                    │
│    infer()          [cập nhật]     │                                    │
├────────────────────────────────────┼────────────────────────────────────┤
│  src/agent/                        │  src/common/                       │
│    prompts.py       [cập nhật]     │    config.py       [cập nhật]      │
│      SYSTEM_PROMPT_TEMPLATE        │      +ENABLE_REACT                 │
│      REACT_SYSTEM_PROMPT_TEMPLATE  │      +MAX_THINKING_TOKENS          │
│    thought_parser.py  [MỚI]        │    time_utils.py   [cập nhật]      │
│    context_builder.py [tồn tại]    │      +rưỡi                         │
│    schema.py          [tồn tại]    │      +giờ sáng/chiều/tối           │
│    qwen_planner.py    [tồn tại]    │      +nửa tiếng                    │
├────────────────────────────────────┴────────────────────────────────────┤
│  zaic_tools.ToolEnv  (KHÔNG sửa)                                        │
└─────────────────────────────────────────────────────────────────────────┘
```

### Quyết định kiến trúc chính

| Quyết định | Lựa chọn | Lý do |
|---|---|---|
| Thinking trong message | Ghép thinking+json vào một assistant turn | Qwen thấy reasoning của mình trong context; tránh double-turn overhead |
| ThoughtParser tách trước Validator | `ThoughtParser.split()` → `SchemaValidator.parse_intent()` | SchemaValidator không cần biết về ReAct; zero coupling |
| ReactAgentLoop kế thừa AgentLoop | Composition (dùng cùng stop conditions) không kế thừa OO | Tránh deep inheritance; stop logic chỉ ở một chỗ |
| ENABLE_REACT flag | Boolean trong Config frozen dataclass | Immutable, deterministic, không gây side-effect |
| Thinking không vào submission | Chỉ lưu trong `messages[]`, không vào `ToolCallRecord` | ToolEnv contract không đổi |

---

## Components and Interfaces

### 3.1 `src/common/config.py` — Bổ sung hai field

Hai field mới được thêm vào `Config` frozen dataclass với giá trị mặc định đảm bảo backward compat:

```python
@dataclass(frozen=True)
class Config:
    # ... tất cả field hiện tại giữ nguyên ...

    # ReAct (Pha 2) — mặc định False để không phá vỡ baseline
    ENABLE_REACT: bool = False
    MAX_THINKING_TOKENS: int = 256
```

**Validation** thêm vào `load_config()`:

```python
# Trong load_config() sau khi collect overrides:
max_thinking = values.get("MAX_THINKING_TOKENS", 256)
if isinstance(max_thinking, int) and max_thinking < 0:
    raise ValueError(
        f"MAX_THINKING_TOKENS must be non-negative, got {max_thinking}"
    )
```

`load_config()` không thay đổi signature. Mọi code hiện tại gọi `load_config(root, split)` vẫn hoạt động với `ENABLE_REACT=False` và `MAX_THINKING_TOKENS=256`.

---

### 3.2 `src/common/time_utils.py` — Bổ sung 3 pattern

#### 3.2.1 Pattern mới cần thêm

| Pattern | Ví dụ | ISO output |
|---|---|---|
| `N rưỡi` | `5 rưỡi`, `7 rưỡi tối` | giờ N (+ offset buổi), phút 30 |
| `[N] giờ [sáng\|trưa\|chiều\|tối]` | `chín giờ sáng`, `3 giờ chiều` | giờ = N theo buổi |
| `nửa tiếng nữa` / `nửa tiếng` | `nửa tiếng nữa` | current_time + 30 phút |

#### 3.2.2 Regex và mapping

```python
# Số Ả-rập hoặc chữ Việt
_VN_DIGITS = {
    "một": 1, "hai": 2, "ba": 3, "bốn": 4, "năm": 5,
    "sáu": 6, "bảy": 7, "tám": 8, "chín": 9, "mười": 10,
    "mười một": 11, "mười hai": 12,
}

_BUOI_OFFSET = {
    "sáng": (0, 11),    # giờ 0–11, không dịch
    "trưa": (12, 12),   # cố định 12
    "chiều": (13, 17),  # +12 nếu hour < 13, max 17
    "tối": (18, 23),    # +12 nếu hour < 18, min 18
}

# Pattern rưỡi: "5 rưỡi", "7 rưỡi tối", "năm rưỡi sáng"
_RUOI_RE = re.compile(
    r"^(\d{1,2}|một|hai|ba|bốn|năm|sáu|bảy|tám|chín|mười(?:\s+một|\s+hai)?)"
    r"\s+rưỡi(?:\s+(sáng|trưa|chiều|tối))?$"
)

# Pattern giờ buổi: "chín giờ sáng", "3 giờ chiều", "8 giờ tối"
_GIO_BUOI_RE = re.compile(
    r"^(\d{1,2}|một|hai|ba|bốn|năm|sáu|bảy|tám|chín|mười(?:\s+một|\s+hai)?)"
    r"\s+giờ\s+(sáng|trưa|chiều|tối)$"
)

# Pattern nửa tiếng
_NUA_TIENG_RE = re.compile(r"^nửa\s+tiếng(?:\s+nữa)?$")
```

#### 3.2.3 Bảo vệ số điện thoại và số tiền

Kiểm tra trước tất cả pattern mới. Nếu expression chứa chuỗi 7–15 chữ số liên tiếp hoặc đơn vị tiền tệ, trả `None` ngay:

```python
_PHONE_GUARD = re.compile(r"\d{7,15}")
_MONEY_GUARD = re.compile(
    r"\d+\s*(?:đồng|vnd|k\b|tr\b|triệu|ngàn|nghìn)", re.IGNORECASE
)

def _is_phone_or_money(text: str) -> bool:
    return bool(_PHONE_GUARD.search(text)) or bool(_MONEY_GUARD.search(text))
```

#### 3.2.4 Hàm helper áp dụng buổi

```python
def _apply_buoi(hour: int, buoi: str | None) -> int:
    """Áp dụng context buổi sáng/trưa/chiều/tối vào giờ."""
    if buoi is None:
        return hour
    if buoi == "sáng":
        # 0–11: giữ nguyên; 12 → 0 (12 giờ sáng = nửa đêm)
        return hour % 12
    if buoi == "trưa":
        return 12
    if buoi == "chiều":
        # 1–5 giờ chiều = 13–17
        return hour + 12 if hour < 12 else hour
    if buoi == "tối":
        # 6–11 giờ tối = 18–23; 12 giờ tối = 0 (midnight)
        if hour == 12:
            return 0
        return hour + 12 if hour < 12 else hour
    return hour
```

#### 3.2.5 Tích hợp vào `parse_relative_time()`

Ba nhánh mới thêm vào trước `return None` cuối hàm:

```python
# Guard: không sửa số điện thoại/tiền
if _is_phone_or_money(text):
    return None

# Pattern: nửa tiếng
if _NUA_TIENG_RE.fullmatch(text):
    result = now + timedelta(minutes=30)
    return result.isoformat()

# Pattern: N rưỡi [buổi]
m = _RUOI_RE.fullmatch(text)
if m:
    raw_hour = _parse_vn_number(m.group(1))  # helper chuyển chữ→số
    if raw_hour is not None:
        buoi = m.group(2)
        hour = _apply_buoi(raw_hour, buoi)
        result = now.replace(hour=hour, minute=30, second=0, microsecond=0)
        return result.isoformat()

# Pattern: N giờ [buổi]
m = _GIO_BUOI_RE.fullmatch(text)
if m:
    raw_hour = _parse_vn_number(m.group(1))
    if raw_hour is not None:
        hour = _apply_buoi(raw_hour, m.group(2))
        result = now.replace(hour=hour, minute=0, second=0, microsecond=0)
        return result.isoformat()
```

`_parse_vn_number()` là helper nhỏ chuyển "chín" → 9, "10" → 10, v.v.

**Cập nhật `context_builder.py`:** regex `_RELATIVE_RE` trong `ContextBuilder` cũng cần được mở rộng để nhận dạng các pattern mới và gọi `parse_relative_time()` đúng chỗ.

---

### 3.3 `src/agent/thought_parser.py` — ThoughtParser (module mới)

#### 3.3.1 Interface

```python
from __future__ import annotations

import logging
import re
from typing import NamedTuple

LOGGER = logging.getLogger(__name__)

_THINK_RE = re.compile(
    r"<think>(.*?)</think>",
    re.DOTALL | re.IGNORECASE,
)

class SplitResult(NamedTuple):
    thinking: str   # "" nếu không có think block
    json_text: str  # phần còn lại sau khi strip thinking block đầu tiên

class ThoughtParser:
    """Tách reasoning scratchpad khỏi JSON intent trong output của Planner."""

    def __init__(self, max_thinking_tokens: int = 256) -> None:
        # token budget: 1 token ≈ 4 ký tự (heuristic)
        self._max_thinking_chars = max(0, max_thinking_tokens) * 4

    def split(self, raw_text: str) -> SplitResult:
        """Tách Thinking_Block đầu tiên khỏi raw_text.

        Returns:
            SplitResult(thinking, json_text) trong đó:
            - thinking là nội dung trong <think>...</think> đầu tiên (hoặc "")
            - json_text là phần còn lại của raw_text sau khi loại bỏ
              cặp thẻ đầu tiên, trimmed
        """
        if not isinstance(raw_text, str):
            return SplitResult(thinking="", json_text="")

        match = _THINK_RE.search(raw_text)
        if match is None:
            return SplitResult(thinking="", json_text=raw_text)

        thinking = match.group(1)

        # Cắt nếu vượt budget
        if self._max_thinking_chars > 0 and len(thinking) > self._max_thinking_chars:
            LOGGER.warning(
                "Thinking block truncated: %d chars > limit %d",
                len(thinking),
                self._max_thinking_chars,
            )
            thinking = thinking[: self._max_thinking_chars]

        # json_text = tất cả trước + tất cả sau cặp thẻ đầu tiên, strip
        before = raw_text[: match.start()].strip()
        after = raw_text[match.end() :].strip()
        json_text = (before + " " + after).strip() if before else after

        return SplitResult(thinking=thinking, json_text=json_text)
```

#### 3.3.2 Edge cases

| Input | thinking | json_text |
|---|---|---|
| `<think>phân tích</think>{"action":"done"}` | `"phân tích"` | `{"action":"done"}` |
| `{"action":"done"}` (không có think) | `""` | `{"action":"done"}` |
| `<think>A</think><think>B</think>{"action":"call"}` | `"A"` | `<think>B</think>{"action":"call"}` |
| Thinking dài > max_chars | bị cắt tại max_chars | phần JSON sau thẻ giữ nguyên |
| Empty string | `""` | `""` |
| `<think></think>{"action":"done"}` | `""` | `{"action":"done"}` |

---

### 3.4 `src/agent/prompts.py` — Cải thiện SYSTEM_PROMPT_TEMPLATE và thêm REACT_SYSTEM_PROMPT_TEMPLATE

#### 3.4.1 Cấu trúc SYSTEM_PROMPT_TEMPLATE mới (Baseline_Mode)

Phần bổ sung so với template hiện tại:

```
1. Phân loại tool:
   - Read_Tool: tra cứu, không thay đổi state (contacts.search, calendar.list, ...)
   - Write_Tool: tạo/sửa/xóa state (contacts.create, calendar.delete, sms.send, ...)
   - Meta_Tool: sys.ask_missing_info

2. Nguyên tắc bắt buộc:
   - KHAI THÁC TRƯỚC KHI HÀNH ĐỘNG: Nếu cần ID (contact_id, event_id, device_id...) 
     để gọi Write_Tool, BẮT BUỘC gọi Read_Tool tương ứng trước để lấy ID thực tế.
     KHÔNG TỰ TẠO ID.
   - CHỈ TRẢ action=done SAU KHI đã thử gọi Read_Tool để lấy thông tin còn thiếu.

3. Few-shot CoT examples (≥2, tiếng Việt):
   [Example 1] Gửi SMS → phải đọc contacts trước
   [Example 2] Xóa event → phải list calendar trước
```

Template sau khi bổ sung vẫn phải đảm bảo `count_tokens_approx(render(template)) <= 16384` với bất kỳ `installed_tools` hợp lệ nào. Few-shot examples được viết ngắn gọn (dạng pseudo JSON turn, khoảng 400–600 token mỗi example).

#### 3.4.2 REACT_SYSTEM_PROMPT_TEMPLATE (ReAct_Mode)

```python
REACT_SYSTEM_PROMPT_TEMPLATE = """Bạn là planner offline của LifeMate.
[... toàn bộ nội dung từ SYSTEM_PROMPT_TEMPLATE bao gồm phân loại tool,
     nguyên tắc read-before-write, và few-shot examples ...]

=== CHẾ ĐỘ REACT ===
Trước mỗi action, BẮT BUỘC viết reasoning theo format sau:
<think>
Phân tích: [yêu cầu người dùng là gì]
Tool cần: [Read hay Write? tên tool?]
ID có sẵn: [có trong context không? nếu không → phải đọc trước]
Kế hoạch: [bước tiếp theo]
</think>
{"action": "...", "tool": "...", "arguments": {...}, "reason": "..."}

QUY TẮC NGHIÊM NGẶT:
- Nội dung trong <think>...</think> KHÔNG được xuất hiện trong bất kỳ arguments nào.
- Sau </think>, CHỈ viết một JSON object thuần, không Markdown.
- Nếu không cần reasoning, vẫn phải viết <think>...</think> (có thể để trống).
"""
```

#### 3.4.3 Hàm chọn template

```python
def build_system_prompt(
    installed_tools: list[dict],
    current_time: str,
    timezone: str,
    user_profile: dict,
    react_mode: bool = False,   # tham số mới, default False
) -> str:
    """Render system prompt. react_mode=True dùng REACT_SYSTEM_PROMPT_TEMPLATE."""
    template = REACT_SYSTEM_PROMPT_TEMPLATE if react_mode else SYSTEM_PROMPT_TEMPLATE
    # ... render giống hiện tại ...
```

`ContextBuilder.build_messages()` sẽ truyền `react_mode=cfg.ENABLE_REACT` vào `build_system_prompt()`.

---

### 3.5 `src/inference/run.py` — ReactAgentLoop và cập nhật infer()

#### 3.5.1 ReactAgentLoop

`ReactAgentLoop` giữ toàn bộ stop conditions của `AgentLoop` hiện tại. Điểm khác biệt duy nhất là bước xử lý raw output của planner:

```python
class ReactAgentLoop:
    """ReAct agent loop: Reason → Act → Observe."""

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
        self._thought_parser = ThoughtParser(
            max_thinking_tokens=cfg.MAX_THINKING_TOKENS
        )

    def run(
        self,
        item: dict,
        env: Any,
        transcript: str,
        transcript_history: list[dict],
    ) -> AgentState:
        state = AgentState()
        state.messages = self.context_builder.build_messages(item, transcript, transcript_history)
        parse_failures = 0

        while True:
            # --- Stop conditions: GIỐNG HỆT AgentLoop ---
            if state.elapsed >= self.cfg.HARD_DEADLINE_SEC:
                state.stop_reason = "hard_deadline"; break
            if state.agent_turns >= self.cfg.MAX_AGENT_TURNS:
                state.stop_reason = "max_agent_turns"; break
            if state.agent_turns >= 1 and state.elapsed >= self.cfg.SOFT_DEADLINE_SEC:
                state.stop_reason = "soft_deadline"; break

            state.agent_turns += 1
            raw = self.planner.next_action(state.messages, self.cfg.MAX_NEW_TOKENS)

            # --- ĐIỂM KHÁC BIỆT: tách thinking trước khi parse ---
            split = self._thought_parser.split(raw)
            thinking = split.thinking
            json_text = split.json_text

            # Lưu toàn bộ raw (thinking + json) vào context để Qwen tham chiếu
            state.messages.append({"role": "assistant", "content": raw})

            try:
                intent = Intent.from_dict(self.validator.parse_intent(json_text))
                parse_failures = 0
            except (ParseError, SchemaError) as exc:
                parse_failures += 1
                state.parse_retries += 1
                if parse_failures > self.cfg.MAX_PARSE_RETRIES:
                    state.stop_reason = "parse_error"; break
                state.messages.append(
                    self._observation("parse_error: " + str(exc))
                )
                continue

            # --- Tất cả logic còn lại: GIỐNG HỆT AgentLoop ---
            if intent.action in {"done", "waiting_for_user", "ask_missing_info"}:
                state.stop_reason = intent.action; break
            if intent.action != "call" or not intent.tool:
                state.stop_reason = "invalid_action"; break
            if state.tool_calls_count >= self.cfg.MAX_TOOL_CALLS:
                state.stop_reason = "max_tool_calls"; break
            if intent.tool == "sys.ask_missing_info":
                state.stop_reason = "ask_missing_info"; break

            intent.arguments = self.validator.normalize_arguments(
                intent.arguments,
                (item.get("context") or {}).get("current_time", ""),
                (item.get("context") or {}).get("timezone", self.cfg.timezone),
            )
            fingerprint = intent.fingerprint()
            count = state.call_fingerprints.get(fingerprint, 0)
            if count >= self.cfg.MAX_SAME_CALL_REPEAT:
                state.duplicate_calls += 1
                state.stop_reason = "duplicate_call"; break

            try:
                valid, error = self.validator.validate_call(
                    env, {"tool": intent.tool, "arguments": intent.arguments}
                )
            except Exception as exc:
                valid, error = False, f"validation exception: {exc}"
            if not valid:
                state.schema_errors += 1
                state.messages.append(
                    self._observation("schema_error: " + (error or "rejected"))
                )
                continue

            try:
                result = env.call(intent.tool, intent.arguments)
            except Exception as exc:
                result = {"ok": False, "error": f"tool exception: {exc}"}
            state.tool_calls_count += 1
            state.call_fingerprints[fingerprint] = count + 1

            if not isinstance(result, dict):
                result = {"ok": False, "error": "tool returned non-object"}
            state.messages.append(
                self._observation(build_tool_observation(result))
            )
            if result.get("waiting_for_user") is True:
                state.stop_reason = "waiting_for_user"; break
            is_noop = result.get("ok") is True and result.get("done") is False
            if is_noop:
                state.noop_failures += 1
            else:
                state.noop_failures = 0
            if result.get("ok") is False:
                state.stop_reason = "tool_error"; break
            if state.noop_failures >= self.cfg.MAX_NOOP_FAILURES:
                state.stop_reason = "max_noop_failures"; break

        self._write_log(item, state)
        return state

    @staticmethod
    def _observation(message: str) -> dict[str, str]:
        return {"role": "user", "content": message}

    def _write_log(self, item: dict, state: AgentState) -> None:
        # Giống AgentLoop._write_log() hiện tại
        ...
```

**Lưu ý quan trọng về message format:** Raw text (thinking + json) được lưu làm nội dung assistant turn duy nhất. Qwen ở turn sau thấy `<think>…</think>` trong context history → biết mình đã reasoning gì → có thể tham chiếu để tránh lặp lại. Thinking text không bao giờ được trích xuất riêng thành field hay đưa vào tool arguments.

#### 3.5.2 Cập nhật infer()

Thay đổi minimal: thêm một điều kiện routing:

```python
def infer(item: dict, cfg: Config, asr: Any, planner: QwenPlanner) -> dict:
    # ... phần khởi tạo ToolEnv, ASR, ContextBuilder, SchemaValidator giống hệt hiện tại ...

    loop: AgentLoop | ReactAgentLoop
    if cfg.ENABLE_REACT:
        from src.inference.run import ReactAgentLoop
        loop = ReactAgentLoop(planner, SchemaValidator(), context_builder, cfg, logger=LOGGER)
    else:
        loop = AgentLoop(planner, SchemaValidator(), context_builder, cfg, logger=LOGGER)

    loop.run(item, adapter, transcript, transcript_history)
    return builder.build_line(sample_id, adapter)
```

`ENABLE_REACT=False` (default) → code path giống hệt 100%, không phá vỡ baseline.

---

### 3.6 `scripts/compare_baseline_react.py` — Benchmark script

#### 3.6.1 Cấu trúc

```
compare_baseline_react.py
├─ parse_args()         # --root, --split, --n-samples, --seed, --output
├─ load_validation_split()   # lấy tập con từ train, không dùng public/private test
├─ run_mode(items, cfg, mode)  # chạy infer() với ENABLE_REACT=mode cho từng item
├─ compute_metrics(predictions, labels)  # gọi InternalScorer
├─ filter_multistep(items, labels)       # len(label.tool_calls) >= 2
└─ main()
   ├─ run_mode(items, cfg_baseline)     # ENABLE_REACT=False
   ├─ run_mode(items, cfg_react)        # ENABLE_REACT=True
   └─ write_json({"baseline":..., "react":..., "diff":...})
```

#### 3.6.2 Output schema

```json
{
  "metadata": {
    "n_samples": 200,
    "seed": 42,
    "split": "train",
    "timestamp": "2026-01-01T00:00:00Z"
  },
  "baseline": {
    "tool_call_f1": 0.0,
    "state_match_rate": 0.0,
    "empty_tool_calls_rate": 0.0,
    "latency_p50_ms": 0.0,
    "latency_p95_ms": 0.0,
    "multistep_f1": 0.0
  },
  "react": { "..." : "..." },
  "diff": {
    "tool_call_f1_delta": 0.0,
    "state_match_rate_delta": 0.0,
    "empty_tool_calls_rate_delta": 0.0
  }
}
```

Reproducibility: cùng `--seed` và `--n-samples` → cùng partition → cùng file output.

---

## Data Models

### 4.1 SplitResult (ThoughtParser output)

```python
class SplitResult(NamedTuple):
    thinking: str   # "" nếu không có <think> block
    json_text: str  # JSON intent text cho SchemaValidator
```

### 4.2 Không có thay đổi với ToolCallRecord, AgentRunLog, Submission format

Submission format giữ nguyên:
```json
{"id": "...", "tool_calls": [...], "state_hash": "..."}
```

Không có field `thinking`, `react_mode`, hay bất kỳ field bổ sung nào.

### 4.3 Message format trong ReactAgentLoop context

```
[
  {"role": "system",    "content": "<REACT_SYSTEM_PROMPT>"},
  {"role": "user",      "content": "transcript turn đầu"},
  {"role": "assistant", "content": "<think>reasoning...</think>\n{\"action\":\"call\",...}"},
  {"role": "user",      "content": "{\"ok\":true,\"data\":{...}}"},
  {"role": "assistant", "content": "<think>...</think>\n{\"action\":\"done\",...}"}
]
```

Cấu trúc này hoàn toàn tương thích với Qwen chat template hiện tại. Thinking nằm trong content của assistant message — model thấy lịch sử reasoning của mình, tăng coherence qua các turns.

---

## Correctness Properties

*A property là một đặc tính hay hành vi phải đúng trong mọi lần thực thi hợp lệ của hệ thống — về cơ bản là phát biểu chính thức về những gì hệ thống phải làm. Properties là cầu nối giữa đặc tả dạng văn bản và đảm bảo tính đúng đắn có thể kiểm chứng tự động.*

### Property 1: ThoughtParser round-trip — thinking không lọt vào json_text

*Với bất kỳ* cặp `(thinking_str, json_str)` hợp lệ, nếu ghép thành `raw = "<think>" + thinking_str + "</think>" + json_str` rồi gọi `ThoughtParser.split(raw)`, thì `result.json_text` phải không chứa nội dung của `thinking_str`, và `result.json_text.strip() == json_str.strip()`.

**Validates: Requirements 3.1, 3.5, 3.6**

---

### Property 2: ThoughtParser backward compatible — không có think block thì json_text = raw

*Với bất kỳ* string `s` không chứa chuỗi con `<think>`, `ThoughtParser.split(s)` phải trả về `SplitResult(thinking="", json_text=s)`.

**Validates: Requirements 3.2**

---

### Property 3: time_utils deterministic — cùng input trả cùng output

*Với bất kỳ* bộ `(expression, current_time, timezone)` hợp lệ, gọi `parse_relative_time(expression, current_time, timezone)` hai lần liên tiếp phải trả về cùng kết quả.

**Validates: Requirements 2.7, 9.1**

---

### Property 4: time_utils bảo vệ số điện thoại — không sửa chuỗi chứa 7–15 chữ số liên tiếp

*Với bất kỳ* string chứa chuỗi con gồm 7–15 chữ số liên tiếp, `parse_relative_time(s, t, tz)` phải trả về `None`, không biến đổi chuỗi.

**Validates: Requirements 2.4**

---

### Property 5: ReactAgentLoop không bao giờ vượt stop conditions

*Với bất kỳ* sequence mock planner outputs nào, `ReactAgentLoop.run()` phải dừng khi bất kỳ điều kiện nào xảy ra: `tool_calls_count >= MAX_TOOL_CALLS`, `agent_turns >= MAX_AGENT_TURNS`, `elapsed >= HARD_DEADLINE_SEC`, `action=done`, `waiting_for_user=true`, `duplicate_call`, `max_noop_failures`, hoặc `parse_error` sau `MAX_PARSE_RETRIES` lần.

**Validates: Requirements 5.4, 9.1**

---

### Property 6: Config từ chối MAX_THINKING_TOKENS âm

*Với bất kỳ* giá trị nguyên âm `n < 0`, gọi `load_config(root, split, MAX_THINKING_TOKENS=n)` phải raise `ValueError`.

**Validates: Requirements 4.5**

---

### Property 7: ReactAgentLoop không đưa thinking vào tool arguments

*Với bất kỳ* raw planner output nào có `<think>…</think>` block, sau khi `ReactAgentLoop` xử lý turn đó, không có key-value nào trong `intent.arguments` chứa nội dung từ thinking block.

**Validates: Requirements 3.5, 3.6, 7.4**

---

### Property 8: time_utils rưỡi — phút luôn là 30

*Với bất kỳ* biểu thức dạng `N rưỡi` hoặc `N rưỡi [buổi]` với N trong 1–12, `parse_relative_time()` phải trả về ISO-8601 string trong đó phần phút là `30`.

**Validates: Requirements 2.1**

---

## Error Handling

### Chiến lược xử lý lỗi cho component mới

#### ThoughtParser

| Tình huống | Hành động |
|---|---|
| raw_text không phải string | Trả `SplitResult("", "")`, không raise |
| Thinking block vượt max_chars | Cắt tại max_chars, log WARNING, tiếp tục |
| `<think>` mở nhưng không có `</think>` | Regex không match → `thinking=""`, json_text = raw (graceful) |
| Nhiều cặp `<think>` | Chỉ tách cặp đầu tiên, giữ nguyên phần còn lại trong json_text |

#### time_utils mới

| Tình huống | Hành động |
|---|---|
| Biểu thức có số điện thoại/tiền | Trả `None` ngay, không xử lý |
| Giờ ngoài 0–23 (vd: "25 giờ tối") | Trả `None`, log DEBUG |
| current_time không hợp lệ | Propagate `ValueError` giống behavior hiện tại |
| Pattern khớp nhưng datetime overflow | Trả `None`, không crash |

#### ReactAgentLoop

Hoàn toàn kế thừa error handling của `AgentLoop`. Thêm duy nhất:

| Tình huống | Hành động |
|---|---|
| ThoughtParser trả json_text rỗng | Xử lý như parse error (count vào parse_retries) |
| ThoughtParser crash (exception) | Bắt exception, coi như parse error |

#### Config validation

| Tình huống | Hành động |
|---|---|
| `MAX_THINKING_TOKENS < 0` | Raise `ValueError` rõ ràng |
| `ENABLE_REACT` không phải bool | Python type coercion — được xử lý tự nhiên bởi dataclass |

---

## Testing Strategy

### Cách tiếp cận tổng thể

Dự án dùng **pytest** với **hypothesis** cho property-based testing. Các component mới của feature react-agent được test theo thứ tự:

1. Unit tests (example-based) — kiểm tra behavior cụ thể
2. Property tests (hypothesis) — kiểm tra invariants trên input ngẫu nhiên
3. Integration test — kiểm tra luồng end-to-end với mock planner

**Cấu hình property tests:** tối thiểu 100 iterations mỗi property. Tag: `Feature: react-agent, Property N: <mô tả>`.

### tests/test_thought_parser.py

```python
# Example-based tests
def test_split_with_think_block():
    parser = ThoughtParser()
    result = parser.split("<think>reasoning</think>{\"action\":\"done\"}")
    assert result.thinking == "reasoning"
    assert result.json_text == '{"action":"done"}'

def test_split_no_think_block():
    parser = ThoughtParser()
    raw = '{"action":"call","tool":"contacts.search"}'
    result = parser.split(raw)
    assert result.thinking == ""
    assert result.json_text == raw

def test_split_multiple_think_blocks():
    parser = ThoughtParser()
    result = parser.split("<think>A</think><think>B</think>{}")
    assert result.thinking == "A"
    assert "<think>B</think>" in result.json_text

def test_truncation_at_max_tokens():
    parser = ThoughtParser(max_thinking_tokens=10)  # 40 chars limit
    long_thinking = "x" * 100
    result = parser.split(f"<think>{long_thinking}</think>{{}}")
    assert len(result.thinking) == 40

# Property tests (hypothesis)
from hypothesis import given, settings
from hypothesis import strategies as st

# Feature: react-agent, Property 1: ThoughtParser round-trip
@given(
    thinking=st.text(min_size=0, max_size=200),
    json_str=st.just('{"action":"done"}'),
)
@settings(max_examples=200)
def test_thinking_not_in_json(thinking, json_str):
    raw = f"<think>{thinking}</think>{json_str}"
    parser = ThoughtParser(max_thinking_tokens=1000)
    result = parser.split(raw)
    # JSON part phải không chứa thinking (trừ khi thinking rỗng)
    if thinking.strip():
        assert thinking[:10] not in result.json_text or thinking == ""

# Feature: react-agent, Property 2: backward compat
@given(s=st.text().filter(lambda x: "<think>" not in x.lower()))
@settings(max_examples=200)
def test_no_think_backward_compat(s):
    parser = ThoughtParser()
    result = parser.split(s)
    assert result.thinking == ""
    assert result.json_text == s
```

### tests/test_time_utils.py (bổ sung)

```python
# Example-based tests cho patterns mới
def test_ruoi_morning():
    result = parse_relative_time("5 rưỡi sáng", "2026-01-01T08:00:00+07:00", "Asia/Ho_Chi_Minh")
    assert "05:30" in result

def test_ruoi_evening():
    result = parse_relative_time("7 rưỡi tối", "2026-01-01T08:00:00+07:00", "Asia/Ho_Chi_Minh")
    assert "19:30" in result

def test_gio_sang():
    result = parse_relative_time("chín giờ sáng", "2026-01-01T08:00:00+07:00", "Asia/Ho_Chi_Minh")
    assert "09:00" in result

def test_gio_chieu():
    result = parse_relative_time("3 giờ chiều", "2026-01-01T08:00:00+07:00", "Asia/Ho_Chi_Minh")
    assert "15:00" in result

def test_nua_tieng_cong_30_phut():
    result = parse_relative_time("nửa tiếng nữa", "2026-01-01T10:00:00+07:00", "Asia/Ho_Chi_Minh")
    assert "10:30" in result

def test_phone_number_not_modified():
    result = parse_relative_time("0912345678", "2026-01-01T10:00:00+07:00", "Asia/Ho_Chi_Minh")
    assert result is None

def test_money_not_modified():
    result = parse_relative_time("100k", "2026-01-01T10:00:00+07:00", "Asia/Ho_Chi_Minh")
    assert result is None

# Property tests
# Feature: react-agent, Property 3: determinism
@given(
    expr=st.sampled_from(["nửa tiếng nữa", "5 rưỡi", "chín giờ sáng", "3 giờ chiều"]),
    current_time=st.just("2026-06-15T14:30:00+07:00"),
)
@settings(max_examples=100)
def test_determinism(expr, current_time):
    r1 = parse_relative_time(expr, current_time, "Asia/Ho_Chi_Minh")
    r2 = parse_relative_time(expr, current_time, "Asia/Ho_Chi_Minh")
    assert r1 == r2

# Feature: react-agent, Property 4: phone guard
@given(
    digits=st.integers(min_value=1000000, max_value=999999999999999).map(str)
)
@settings(max_examples=100)
def test_phone_guard(digits):
    result = parse_relative_time(digits, "2026-01-01T10:00:00+07:00", "Asia/Ho_Chi_Minh")
    assert result is None

# Feature: react-agent, Property 8: rưỡi always has minute=30
@given(
    hour=st.integers(min_value=1, max_value=12),
    buoi=st.sampled_from(["sáng", "chiều", "tối", None]),
)
@settings(max_examples=100)
def test_ruoi_minute_always_30(hour, buoi):
    expr = f"{hour} rưỡi" + (f" {buoi}" if buoi else "")
    result = parse_relative_time(expr, "2026-01-01T10:00:00+07:00", "Asia/Ho_Chi_Minh")
    if result is not None:
        from datetime import datetime
        parsed = datetime.fromisoformat(result)
        assert parsed.minute == 30
```

### tests/test_react_loop.py

```python
# Mock planner cho testing
class MockPlanner:
    def __init__(self, responses: list[str]):
        self._responses = iter(responses)

    def next_action(self, messages, max_new_tokens=512) -> str:
        return next(self._responses, '{"action":"done"}')

# Example-based tests
def test_react_loop_extracts_thinking_from_context():
    """Thinking phải được lưu trong messages context."""
    planner = MockPlanner(['<think>Cần đọc contacts trước</think>{"action":"done"}'])
    # ... setup và chạy loop, verify messages chứa <think>

def test_react_loop_stop_conditions_identical_to_agent_loop():
    """Mỗi stop condition phải hoạt động giống AgentLoop."""
    # MAX_TOOL_CALLS
    # MAX_AGENT_TURNS
    # duplicate_call
    # parse_error sau MAX_PARSE_RETRIES
    # waiting_for_user

def test_thinking_not_in_tool_arguments():
    """Thinking text không được xuất hiện trong arguments."""
    thinking_content = "secret_reasoning_content_xyz"
    planner = MockPlanner([
        f'<think>{thinking_content}</think>{{"action":"call","tool":"contacts.search","arguments":{{"query":"test"}}}}',
        '{"action":"done"}'
    ])
    # ... run loop, collect tool calls, verify thinking_content not in any arguments

# Property tests
# Feature: react-agent, Property 5: stop conditions
@given(
    stop_trigger=st.sampled_from(["max_turns", "max_calls", "done_action"])
)
@settings(max_examples=100)
def test_stop_conditions(stop_trigger):
    # Generate sequences triggering each condition
    # Verify loop stops with correct stop_reason
    ...

# Feature: react-agent, Property 7: thinking isolation from arguments
@given(
    thinking=st.text(min_size=1, max_size=50),
    query=st.text(min_size=1, max_size=20),
)
@settings(max_examples=100)
def test_thinking_isolation(thinking, query):
    # ... verify thinking not in tool arguments
    ...
```

### tests/test_config.py (bổ sung)

```python
def test_enable_react_default_false():
    cfg = load_config("/tmp", "train")
    assert cfg.ENABLE_REACT is False

def test_max_thinking_tokens_default():
    cfg = load_config("/tmp", "train")
    assert cfg.MAX_THINKING_TOKENS == 256

# Feature: react-agent, Property 6
@given(n=st.integers(max_value=-1))
@settings(max_examples=100)
def test_negative_max_thinking_tokens_raises(n):
    with pytest.raises(ValueError):
        load_config("/tmp", "train", MAX_THINKING_TOKENS=n)
```

### Lệnh chạy test

```bash
# Tất cả tests cho feature react-agent
pytest tests/test_thought_parser.py tests/test_time_utils.py \
       tests/test_react_loop.py tests/test_config.py \
       -v --timeout=60

# Full suite (bao gồm tests cũ)
pytest tests/ -v --timeout=60
```

### Tại sao PBT phù hợp ở đây

ThoughtParser, `parse_relative_time()`, và Config validation đều là pure functions với behavior biến đổi theo input — input space lớn (arbitrary strings, arbitrary times, arbitrary integers), và 100 iterations thực sự tìm thấy more bugs hơn 2–3 examples. Ngược lại, ReactAgentLoop integration với ToolEnv không dùng PBT trực tiếp mà dùng mock-based property tests để tránh overhead.
