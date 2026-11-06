# Design Document

## Overview

LifeMate Agent là hệ thống AI agent chạy hoàn toàn offline cho Zalo AI Challenge 2026. Hệ thống nhận một sample gồm audio tiếng Việt, chuyển thành transcript qua Gipformer 68M ONNX, xây dựng conversation context, rồi dùng Qwen3.5-4B làm planner để tạo chuỗi tool calls hợp lệ. Mỗi call được thực thi qua `zaic_tools.ToolEnv` — môi trường sandbox duy nhất của cuộc thi. Kết quả xuất ra là `tool_calls` và `state_hash` theo đúng định dạng JSONL của BTC.

Toàn bộ pipeline chạy trong tối đa 30 giây/sample, deterministic, offline, và tuân thủ nghiêm ngặt ToolEnv contract: không đọc state trực tiếp, không tạo lại ToolEnv, không tự tính state_hash.

**Số liệu dataset đã xác minh:**
- Train: 1.545 sample, tối đa 6 tool_calls trong label, 1.018 sample có history
- Public test: 634 sample, không có `audio_text`, không có label
- 47 apps trong zaic_tools catalog

## Architecture

### Sơ đồ luồng xử lý tổng thể

```
┌─────────────────────────────────────────────────────────────────────┐
│                         infer(item, root)                          │
│                                                                     │
│  item["audio"] ──► AudioPreprocessor ──► Gipformer ONNX ──► transcript
│                                                                ▼    │
│  item["history"] ──► HistoryBuilder ──────────────► transcript_history
│                                                                ▼    │
│  item["context"] ──► ContextBuilder ◄── tool schemas ◄── installed_apps
│                         │                                          │
│                         ▼                                          │
│              ┌─── AgentLoop (bounded) ─────────────────────────┐   │
│              │                                                  │   │
│              │  messages ──► QwenPlanner ──► JSON intent        │   │
│              │                    │                             │   │
│              │                    ▼                             │   │
│              │             SchemaValidator                       │   │
│              │            /             \                        │   │
│              │     ok=true           ok=false                    │   │
│              │        │               │                          │   │
│              │        ▼               ▼                          │   │
│              │   env.call()     retry/stop                       │   │
│              │        │                                          │   │
│              │        ▼                                          │   │
│              │   tool_result ──► observation ──► next turn       │   │
│              │                                                  │   │
│              │   STOP when: done | timeout | limits reached     │   │
│              └──────────────────────────────────────────────────┘   │
│                         │                                          │
│                         ▼                                          │
│              ResultBuilder ──► {"id", "tool_calls", "state_hash"}  │
│                                        │                           │
│                                        ▼                           │
│                               submission.jsonl                     │
└─────────────────────────────────────────────────────────────────────┘
```

### Sơ đồ phân lớp module

```
┌──────────────────────────────────────────────────────────────┐
│  scripts/  (CLI entry points)                                │
│    run_train_transcript.py  │  run_public_test.py            │
│    benchmark.py             │  check_parameters.py          │
├──────────────────────────────────────────────────────────────┤
│  src/inference/run.py  (orchestrator, infer() function)      │
├────────────────┬─────────────────┬───────────────────────────┤
│  src/asr/      │  src/agent/     │  evaluation/              │
│  AudioPreproc  │  ContextBuilder │  scorer.py                │
│  GipformerASR  │  QwenPlanner    │  error_analysis.py        │
│  HistoryBuilder│  SchemaValidator│                           │
│                │  AgentLoop      │                           │
│                │  ResultBuilder  │                           │
├────────────────┴─────────────────┴───────────────────────────┤
│  src/common/                                                 │
│  config.py  │  time_utils.py                                 │
├──────────────────────────────────────────────────────────────┤
│  zaic_tools.ToolEnv  (external, KHÔNG sửa)                   │
└──────────────────────────────────────────────────────────────┘
```

### Quyết định kiến trúc

| Quyết định | Lựa chọn | Lý do |
|---|---|---|
| ASR runtime | ONNX Runtime INT8 CPU | Offline, deterministic, không cần GPU |
| LLM runtime | HuggingFace Transformers greedy | Đơn giản, deterministic, offline |
| LLM output format | JSON bare object, không Markdown | Dễ parse, ít lỗi format |
| State access | Chỉ qua `env.call()` observation | ToolEnv contract bắt buộc |
| Timeout | `time.monotonic()` per-sample | Không phụ thuộc wall clock |
| Transcript history | Lazy ASR khi cần | Tiết kiệm latency (p95 < 20s) |

## Components and Interfaces

### 2.1 `src/common/config.py` — Config tập trung

Module duy nhất chứa tất cả hằng số có thể thay đổi. Không module nào được hardcode path hoặc limit.

```python
@dataclass(frozen=True)
class Config:
    # Paths
    root: Path
    split: str
    model_gipformer_dir: Path      # models/gipformer1.5-68M-rnnt/
    model_qwen_dir: Path           # models/Qwen3.5-4B/
    result_dir: Path               # result/
    log_dir: Path                  # logs/

    # Reproducibility
    seed: int                      # 42
    device: str                    # "cpu"
    dtype: str                     # "float32"
    timezone: str                  # "Asia/Ho_Chi_Minh"

    # Agent loop limits
    MAX_TOOL_CALLS: int            # 8
    MAX_AGENT_TURNS: int           # 8
    MAX_PARSE_RETRIES: int         # 2
    MAX_SAME_CALL_REPEAT: int      # 2
    MAX_NOOP_FAILURES: int         # 2

    # Deadlines
    SOFT_DEADLINE_SEC: float       # 25.0
    HARD_DEADLINE_SEC: float       # 29.0

    # ASR
    MAX_AUDIO_DURATION_SEC: float  # 60.0
    SAMPLE_RATE: int               # 16000

    # LLM
    MAX_CONTEXT_TOKENS: int        # 16384
    MAX_NEW_TOKENS: int            # 512
    QWEN_REVISION: str             # "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
```

**Factory:**
```python
def load_config(root: str, split: str, **overrides) -> Config
```

### 2.2 `src/asr/gipformer_onnx.py` — Module ASR

**Trách nhiệm:** Nhận WAV path, trả về transcript text tiếng Việt đã normalize. Chạy local ONNX, deterministic.

```python
class AudioPreprocessor:
    def load_and_normalize(self, wav_path: str) -> np.ndarray:
        """WAV → mono, 16 kHz float32 array. Cắt nếu > MAX_AUDIO_DURATION_SEC.
        Trả về array rỗng nếu file lỗi, ghi log cảnh báo."""

class GipformerASR:
    def __init__(self, model_dir: Path, device: str = "cpu"):
        """Load ONNX model, warm-up ngay sau khi load."""

    def transcribe(self, audio: np.ndarray) -> str:
        """Gipformer ONNX inference → transcript text thuần tiếng Việt đã normalize.
        Trả "" nếu audio rỗng hoặc lỗi. Deterministic (greedy decode)."""

    def transcribe_file(self, wav_path: str) -> str:
        """Convenience: load_and_normalize + transcribe."""

class HistoryBuilder:
    def __init__(self, asr: GipformerASR):
        ...

    def build(self, item: dict, use_gold: bool = False) -> list[dict]:
        """Xây danh sách turns cho history.
        use_gold=True: dùng audio_text thay vì chạy ASR (baseline train).
        ASR lazy: chỉ ASR lượt user trong history nếu cần để resolve reference."""
```

**Quyết định:** Không cache transcript ra file; chỉ in-memory trong vòng đời sample.

### 2.3 `src/agent/schema.py` — Schema Validator

**Trách nhiệm:** Parse JSON output từ Planner, gọi `env.validate`, phân loại lỗi, normalize arguments.

```python
class ParseError(Exception):
    """JSON không parse được."""

class SchemaError(Exception):
    """JSON parse được nhưng env.validate trả ok=false."""

class SchemaValidator:
    def parse_intent(self, raw_text: str) -> dict:
        """Parse JSON bare object từ output Qwen.
        Strip markdown code fences nếu có.
        Raise ParseError nếu không tìm được JSON hợp lệ."""

    def validate_call(self, env, intent: dict) -> tuple[bool, str | None]:
        """Gọi env.validate(name, arguments).
        Trả (True, None) nếu ok, (False, error_msg) nếu không.
        KHÔNG gọi env.call() trong hàm này."""

    def normalize_arguments(self, arguments: dict, current_time: str, timezone: str) -> dict:
        """Chuyển datetime tương đối tiếng Việt sang ISO-8601 nếu cần.
        Không sửa số tiền, số điện thoại, nội dung fuzzy text."""

    def classify_error(self, error: Exception) -> str:
        """'parse_error' | 'schema_error'"""
```

### 2.4 `src/agent/qwen_planner.py` — Planner

**Trách nhiệm:** Nhận messages + tool schemas, gọi Qwen3.5-4B local, trả raw JSON text. Không parse.

```python
class QwenPlanner:
    def __init__(self, model_dir: Path, revision: str, device: str, dtype: str):
        """Load tokenizer + model. enable_thinking=False. Greedy decode."""

    def next_action(self, messages: list[dict], max_new_tokens: int = 512) -> str:
        """Generate raw text từ Qwen. Trả về string chưa parse.
        Deterministic: do_sample=False, temperature=1.0, seed cố định."""
```

**Quyết định:** Planner chỉ generate text, không parse/validate. Tách biệt với SchemaValidator để dễ test và retry độc lập.

### 2.5 `src/agent/prompts.py` — Prompt Templates

```python
SYSTEM_PROMPT_TEMPLATE: str   # system instruction cho Qwen

def build_system_prompt(installed_tools: list[dict], current_time: str, timezone: str, user_profile: dict) -> str:
    """Tạo system prompt với tool schemas đã rút gọn."""

def build_tool_observation(result: dict, max_chars: int = 2000) -> str:
    """Serialize tool result thành text ngắn gọn để đưa vào observation.
    Cắt bớt nếu quá dài để tránh vượt token budget."""

def count_tokens_approx(text: str) -> int:
    """Ước tính số tokens (chars / 3.5) để kiểm tra budget trước khi gọi model."""
```

### 2.6 `src/agent/context_builder.py` — Context Builder

**Trách nhiệm:** Tổng hợp tất cả thông tin cần thiết cho Qwen, cắt context để không vượt 16K token.

```python
class ContextBuilder:
    def __init__(self, cfg: Config):
        ...

    def build_messages(self, item: dict, transcript: str, transcript_history: list[dict]) -> list[dict]:
        """Xây danh sách messages theo format chat template:
        - system: prompt + tool schemas của installed_apps (đã rút gọn)
        - user/assistant turns từ history (text, tool_calls, tool_results)
        - user turn cuối: transcript hiện tại
        Cắt history từ đầu nếu vượt MAX_CONTEXT_TOKENS."""

    def build_tool_schemas(self, installed_apps: dict, catalog: dict) -> list[dict]:
        """Chỉ lấy tools của installed_apps, rút gọn schema:
        giữ description, required, enum, type, x-ref, x-one-of, x-match."""

    def resolve_relative_time(self, text: str, current_time: str, timezone: str) -> str:
        """Gọi time_utils để chuyển biểu thức thời gian tương đối."""
```

### 2.7 `src/inference/run.py` — Agent Loop & Orchestrator

**Trách nhiệm:** Vòng lặp chính của agent, kiểm soát tất cả giới hạn, gọi ToolEnv đúng contract.

```python
@dataclass
class AgentState:
    agent_turns: int = 0
    tool_calls_count: int = 0
    parse_retries: int = 0
    schema_errors: int = 0
    noop_failures: int = 0
    duplicate_calls: int = 0
    start_time: float = field(default_factory=time.monotonic)
    call_fingerprints: dict[str, int] = field(default_factory=dict)  # (name, canon_args) -> count
    messages: list[dict] = field(default_factory=list)

    @property
    def elapsed(self) -> float:
        return time.monotonic() - self.start_time

class AgentLoop:
    def __init__(self, planner: QwenPlanner, validator: SchemaValidator,
                 context_builder: ContextBuilder, cfg: Config):
        ...

    def run(self, item: dict, env, transcript: str,
            transcript_history: list[dict]) -> AgentState:
        """Vòng lặp bounded:
        1. build messages
        2. gọi planner.next_action
        3. parse + validate intent
        4. nếu action=call: env.validate → env.call
        5. update state + kiểm tra stop conditions
        6. lặp lại đến khi dừng
        Trả AgentState chứa log cuối cùng."""

def infer(item: dict, cfg: Config, asr: GipformerASR, planner: QwenPlanner) -> dict:
    """Entry point cho một sample:
    1. Tạo ToolEnv một lần
    2. ASR audio hiện tại
    3. Chạy AgentLoop
    4. Trả {"id", "tool_calls", "state_hash"}"""
```

### 2.8 `src/inference/result_builder.py` — Result Builder

```python
class ResultBuilder:
    def build_line(self, sample_id: str, env) -> dict:
        """{"id": sample_id, "tool_calls": env.get_tool_calls(), "state_hash": env.get_state_hash()}"""

    def write_submission(self, results: list[dict], output_path: Path) -> None:
        """Ghi ra submission.jsonl, UTF-8, một dòng/mẫu, không debug info."""

    def build_fallback_line(self, sample_id: str, env) -> dict:
        """Fallback khi sample bị lỗi runtime không phục hồi được."""
```

### 2.9 `src/common/time_utils.py` — Vietnamese Time Utils

```python
def parse_relative_time(expression: str, current_time: str, timezone: str) -> str | None:
    """Chuyển "mai", "tối nay", "sau 2 tiếng", "ngày kia" → ISO-8601.
    Trả None nếu không nhận dạng được (không sửa expression gốc)."""

def normalize_datetime(dt_str: str) -> str:
    """Đảm bảo datetime string có timezone suffix (+07:00).
    Chỉ áp dụng cho datetime được agent sinh ra, không sửa ASR output."""
```

### 2.10 `evaluation/scorer.py` — Internal Scorer

```python
class InternalScorer:
    def score_sample(self, predicted: dict, label: dict) -> SampleScore:
        """So sánh tool_calls và state_hash với label."""

    def score_split(self, predictions: list[dict], labels: list[dict]) -> SplitScore:
        """Tổng hợp precision, recall, F1 tool calls + state-match rate + latency percentiles."""

@dataclass
class SampleScore:
    state_match: bool
    tool_call_precision: float
    tool_call_recall: float
    tool_call_f1: float
    schema_errors: int
    noop_failures: int
    parse_retries: int
    elapsed_ms: float

@dataclass
class SplitScore:
    state_match_rate: float
    avg_precision: float
    avg_recall: float
    avg_f1: float
    schema_error_rate: float
    noop_failure_rate: float
    latency_p50_ms: float
    latency_p95_ms: float
    latency_p99_ms: float
    latency_max_ms: float
```

## Data Models

### 3.1 Sample (input từ JSONL)

```python
@dataclass
class Sample:
    id: str
    audio: str                          # path tương đối đến WAV file lượt cuối
    context: SampleContext
    history: list[HistoryTurn]          # có thể rỗng
    # Chỉ có trong train:
    audio_text: str | None              # gold transcript lượt cuối
    label: SampleLabel | None

@dataclass
class SampleContext:
    current_time: str                   # ISO-8601
    timezone: str                       # ví dụ "Asia/Ho_Chi_Minh"
    user_profile: dict                  # {"name", "city", ...}
    installed_apps: dict[str, AppInfo]  # app_name → {tools, state (train only)}

@dataclass
class AppInfo:
    tools: list[str]                    # tool names được cài
    state: dict | None                  # chỉ dùng debug trong train

@dataclass
class HistoryTurn:
    role: str                           # "user" | "assistant"
    # user turn:
    audio: str | None                   # path WAV
    audio_text: str | None              # gold transcript (train only)
    # assistant turn:
    text: str | None
    tool_calls: list[dict] | None       # KHÔNG replay
    tool_results: list[dict] | None

@dataclass
class SampleLabel:
    tool_calls: list[dict]
    final_state: dict
```

### 3.2 Intent (output của Planner sau khi parse)

```python
@dataclass
class Intent:
    action: str           # "call" | "ask_missing_info" | "done"
    tool: str | None      # "app.tool_name" (chỉ khi action="call")
    arguments: dict       # {} nếu không có
    reason: str | None    # optional, debug only

    def fingerprint(self) -> str:
        """Canonical repr để phát hiện duplicate calls."""
```

### 3.3 ToolCallRecord (log runtime, không vào submission)

```python
@dataclass
class ToolCallRecord:
    turn: int
    name: str
    arguments: dict
    result: dict           # {"ok", ...} từ env.call
    elapsed_ms: float
    was_schema_error: bool
    was_noop: bool
```

### 3.4 AgentRunLog (ghi vào log file, không vào submission)

```python
@dataclass
class AgentRunLog:
    sample_id: str
    elapsed_ms: float
    agent_turns: int
    tool_calls_count: int
    schema_errors: int
    noop_failures: int
    parse_retries: int
    stop_reason: str   # "done" | "max_turns" | "max_calls" | "hard_deadline" | "soft_deadline" | "waiting_for_user" | "ok_false" | "duplicate"
    records: list[ToolCallRecord]
```

## Correctness Properties

*A property là một đặc tính hay hành vi phải đúng trong mọi lần thực thi hợp lệ của hệ thống — về cơ bản là phát biểu chính thức về những gì hệ thống phải làm. Properties là cầu nối giữa đặc tả dạng văn bản và đảm bảo tính đúng đắn có thể kiểm chứng tự động.*

### Property 1: Submission luôn có đúng một dòng cho mỗi sample

*Với bất kỳ* danh sách sample hợp lệ nào, sau khi pipeline chạy xong, file `submission.jsonl` phải có đúng `len(samples)` dòng, mỗi dòng tương ứng một `id` duy nhất, kể cả khi sample bị lỗi runtime.

**Validates: Requirements 11.3, 11.4**

---

### Property 2: Tool calls trong submission là subset của env.get_tool_calls()

*Với bất kỳ* sample nào, tập `tool_calls` trong dòng submission phải bằng chính xác danh sách trả về từ `env.get_tool_calls()` — bao gồm cả các calls bị từ chối (`ok=false`) và giữ đúng thứ tự.

**Validates: Requirements 11.1, 17.6**

---

### Property 3: state_hash không bao giờ tự tính

*Với bất kỳ* sample nào, giá trị `state_hash` trong submission phải là chuỗi hex 64 ký tự trả về từ `env.get_state_hash()`, không được là kết quả tính toán độc lập.

**Validates: Requirements 10.5, 17.5**

---

### Property 4: Agent loop không bao giờ vượt giới hạn

*Với bất kỳ* sample và sequence tool calls nào, agent loop phải dừng khi bất kỳ điều kiện nào sau đây đúng: `tool_calls_count >= MAX_TOOL_CALLS`, `agent_turns >= MAX_AGENT_TURNS`, `elapsed >= HARD_DEADLINE_SEC`, action=`done`, `waiting_for_user=true`, hoặc cùng fingerprint xuất hiện `MAX_SAME_CALL_REPEAT` lần.

**Validates: Requirements 9.1, 9.2, 9.3, 9.4, 9.6**

---

### Property 5: Schema validation trước env.call

*Với bất kỳ* intent nào mà `env.validate` trả `ok=false`, `env.call` với cùng `(name, arguments)` đó phải không bao giờ được gọi trong cùng sample.

**Validates: Requirements 8.2, 8.5**

---

### Property 6: Transcript normalize round-trip

*Với bất kỳ* audio WAV hợp lệ nào, kết quả `transcribe(audio)` phải là chuỗi text UTF-8 thuần, không chứa Markdown, HTML, escape sequences, và phải giống hệt nhau qua nhiều lần gọi với cùng input.

**Validates: Requirements 4.4, 4.5**

---

### Property 7: JSON parse + re-serialize bảo toàn intent

*Với bất kỳ* JSON intent string hợp lệ từ Planner, `parse_intent(text)` phải trả về dict mà `json.dumps(dict)` tạo ra JSON tương đương — không mất field, không thêm field, không biến đổi giá trị ngoài whitespace normalization.

**Validates: Requirements 8.1, 8.3**

---

### Property 8: env.validate không tạo side-effect

*Với bất kỳ* lời gọi `env.validate(name, args)` nào, danh sách `env.get_tool_calls()` trước và sau lời gọi đó phải giống hệt nhau.

**Validates: Requirements 8.2, 10.1**

---

### Property 9: Pipeline deterministic

*Với bất kỳ* sample nào, chạy pipeline hai lần với cùng config, cùng seed, cùng model weights phải tạo ra đúng cùng dòng submission (`tool_calls` và `state_hash` giống hệt nhau).

**Validates: Requirements 1.4, 13.3**

---

### Property 10: Tool call chỉ thuộc installed_apps

*Với bất kỳ* sample nào, tất cả `name` trong `env.get_tool_calls()` phải thuộc tập `{tool for app in installed_apps for tool in app.tools} ∪ {"sys.ask_missing_info"}`.

**Validates: Requirements 10.2, 17.2**

## Error Handling

### Chiến lược phân lớp lỗi

```
Lỗi file audio (không tồn tại, corrupt)
  → Ghi log WARNING, transcript = "", tiếp tục pipeline

Lỗi audio preprocessing (duration, channel)
  → Ghi log WARNING, xử lý gracefully, tiếp tục

Lỗi ASR runtime (ONNX exception)
  → Ghi log ERROR, transcript = "", tiếp tục

ParseError từ SchemaValidator (JSON không hợp lệ)
  → Retry tối đa MAX_PARSE_RETRIES lần với correction prompt
  → Sau MAX_PARSE_RETRIES: dừng loop, xuất kết quả hiện tại

SchemaError từ env.validate (ok=false)
  → Không gọi env.call
  → Chuyển error message lại cho Planner
  → Không retry y hệt call đó

env.call trả ok=false (rejected call)
  → Giữ call trong log (đã được env.call ghi tự động)
  → Không retry y hệt
  → Mặc định: dừng loop

env.call trả ok=true, done=false (noop)
  → Đếm noop_failures
  → Sau MAX_NOOP_FAILURES: dừng loop

env.call trả waiting_for_user=true
  → Dừng ngay lập tức

Lỗi runtime không phục hồi (exception toàn sample)
  → Ghi log ERROR với traceback
  → Xuất fallback line: {"id", "tool_calls": [], "state_hash": hash_hiện_tại}
  → Tiếp tục sample tiếp theo

Vượt HARD_DEADLINE
  → Dừng trước LLM/tool call tiếp theo
  → Luôn xuất được một submission line
```

### Policy không retry

| Tình huống | Hành động |
|---|---|
| ParseError lần ≤ MAX_PARSE_RETRIES | Retry với correction prompt |
| ParseError lần > MAX_PARSE_RETRIES | Dừng loop |
| schema_error từ validate | Chuyển lỗi lại Planner, không gọi env.call |
| ok=false từ env.call | Giữ log, không retry y hệt, dừng |
| ok=true done=false | Đếm, dừng sau MAX_NOOP_FAILURES |
| Cùng fingerprint lặp lại | Dừng ngay sau MAX_SAME_CALL_REPEAT |

### Logging

Mỗi sample ghi một `AgentRunLog` vào `logs/run_<timestamp>.jsonl`. **Không bao giờ** ghi transcript, tool results, state hoặc counters vào `submission.jsonl`.

## Testing Strategy

### Cách tiếp cận tổng thể

Dự án dùng **pytest** với hai loại test bổ trợ nhau:
- **Unit tests (example-based):** kiểm tra hành vi cụ thể với fixture cố định
- **Property-based tests:** dùng `hypothesis` để kiểm tra invariants trên input ngẫu nhiên

**Cấu hình property tests:** tối thiểu 100 iterations mỗi property. Mỗi test được tag: `Feature: lifemate-agent, Property <N>: <mô tả>`.

### Unit tests (pytest, example-based)

**`tests/test_toolenv_smoke.py`**
- Tạo đúng một ToolEnv cho sample
- `env.validate` không ghi vào tool_calls
- `env.call` ghi cả rejected call
- `env.get_state_hash()` trả hex 64 ký tự
- Hai lần chạy trên cùng sample cho cùng kết quả

**`tests/test_config.py`**
- Config load với root và split hợp lệ
- Tất cả field có giá trị mặc định đúng (MAX_TOOL_CALLS=8, v.v.)
- Không có hardcoded path ngoài config

**`tests/test_audio.py`**
- AudioPreprocessor: WAV stereo → mono 16kHz
- Cắt audio khi vượt MAX_AUDIO_DURATION_SEC
- File không tồn tại → trả array rỗng, không crash
- Transcribe array rỗng → trả ""

**`tests/test_schema.py`**
- ParseError khi JSON không hợp lệ
- SchemaError khi env.validate ok=false
- normalize_arguments chuyển đúng "mai" → ISO-8601
- classify_error đúng loại

**`tests/test_agent_loop.py`**
- Loop dừng đúng khi đạt MAX_TOOL_CALLS
- Loop dừng đúng khi action=done
- Loop dừng đúng khi waiting_for_user=true
- Loop dừng đúng khi duplicate call
- Loop dừng đúng khi MAX_NOOP_FAILURES
- Loop dừng đúng khi HARD_DEADLINE (mock time)
- env.call không được gọi sau khi validate trả ok=false

**`tests/test_submission.py`**
- Submission có đúng một dòng cho mỗi sample
- Fallback line được ghi khi sample lỗi
- Không có debug info trong submission

### Property-based tests (hypothesis)

**`tests/test_properties.py`**

```python
# Feature: lifemate-agent, Property 1: Submission luôn có đúng một dòng cho mỗi sample
@given(st.lists(sample_strategy(), min_size=1, max_size=20))
@settings(max_examples=100)
def test_submission_completeness(samples): ...

# Feature: lifemate-agent, Property 4: Agent loop không bao giờ vượt giới hạn
@given(action_sequence_strategy())
@settings(max_examples=200)
def test_agent_loop_bounds(actions): ...

# Feature: lifemate-agent, Property 5: Schema validation trước env.call
@given(intent_strategy())
@settings(max_examples=100)
def test_no_call_after_validate_fail(intent): ...

# Feature: lifemate-agent, Property 7: JSON parse + re-serialize bảo toàn intent
@given(st.text())
@settings(max_examples=500)
def test_intent_parse_roundtrip(raw_text): ...

# Feature: lifemate-agent, Property 8: env.validate không tạo side-effect
@given(call_strategy())
@settings(max_examples=100)
def test_validate_no_side_effect(name, args): ...

# Feature: lifemate-agent, Property 10: Tool call chỉ thuộc installed_apps
@given(sample_strategy())
@settings(max_examples=100)
def test_tool_calls_within_installed_apps(sample): ...
```

### Integration tests

**`tests/test_integration_smoke.py`**
- Pipeline end-to-end trên fixture sample từ train (dùng gold transcript)
- Output đúng format submission
- Hai lần chạy cho output giống hệt (deterministic)

### Lệnh chạy test

```bash
# Unit + property tests (không cần model)
pytest tests/ -v --timeout=60

# Chỉ smoke tests (cần model)
pytest tests/test_toolenv_smoke.py tests/test_integration_smoke.py -v

# Validate submission format
python -m zaic_tools --split public_test --root train+public_test --validate result/submission.jsonl
```
