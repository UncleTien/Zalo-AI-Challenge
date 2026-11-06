# Implementation Plan: LifeMate Agent

## Overview

Triển khai LifeMate Agent — hệ thống AI agent offline cho Zalo AI Challenge 2026. Pipeline xử lý audio tiếng Việt qua Gipformer 68M ONNX → transcript → Qwen3.5-4B planner → ToolEnv tool calls → submission JSONL. Toàn bộ inference chạy offline, deterministic, trong giới hạn 30 giây/sample, tuân thủ nghiêm ngặt ToolEnv contract.

**Ràng buộc bất biến (áp dụng cho toàn bộ tasks):**
- KHÔNG sửa `zaic_tools/` hoặc `*_environment/**/state.json`
- KHÔNG gọi API ngoài trong inference
- KHÔNG dùng dữ liệu/metric `public_test`/`private_test` để tuning
- KHÔNG tạo `ToolEnv` quá một lần cho mỗi sample
- KHÔNG tự tính `state_hash`
- Luôn giữ rejected calls (`ok=false`) trong submission

## Tasks

---

### NHÓM 1 — Foundation & Cấu trúc

- [x] 1. Tạo cấu trúc thư mục runtime và Config dataclass
  - Tạo toàn bộ thư mục theo đặc tả: `src/asr/`, `src/agent/`, `src/inference/`, `src/common/`, `scripts/`, `evaluation/`, `models/`, `tests/`, `result/`, `logs/`
  - Tạo `__init__.py` cho tất cả package Python
  - Tạo file `src/common/config.py` với `Config` dataclass frozen và factory `load_config(root, split, **overrides)`
  - Bao gồm tất cả field: `root`, `split`, `model_gipformer_dir`, `model_qwen_dir`, `result_dir`, `log_dir`, `seed=42`, `device="cpu"`, `dtype="float32"`, `timezone="Asia/Ho_Chi_Minh"`, `MAX_TOOL_CALLS=8`, `MAX_AGENT_TURNS=8`, `MAX_PARSE_RETRIES=2`, `MAX_SAME_CALL_REPEAT=2`, `MAX_NOOP_FAILURES=2`, `SOFT_DEADLINE_SEC=25.0`, `HARD_DEADLINE_SEC=29.0`, `MAX_AUDIO_DURATION_SEC=60.0`, `SAMPLE_RATE=16000`, `MAX_CONTEXT_TOKENS=16384`, `MAX_NEW_TOKENS=512`, `QWEN_REVISION="851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"`
  - Không hardcode path nào ngoài `config.py`
  - Tạo `.gitignore` bao gồm: `models/`, `result/`, `logs/`, `*.pyc`, `__pycache__/`, `.env`, `*_environment/`
  - _Requirements: 1.1, 1.2, 1.5_

  - [x] 1.1 Tạo cấu trúc thư mục, `__init__.py` và `.gitignore`
    - Tạo đủ thư mục và file `__init__.py` cho mỗi package
    - Tạo `.gitignore` đúng theo spec
    - _Requirements: 1.1, 14.6_

  - [x] 1.2 Viết `src/common/config.py` với `Config` dataclass và `load_config()`
    - Implement `Config` frozen dataclass với đầy đủ field
    - Implement `load_config(root, split, **overrides)` trả `Config`
    - Đảm bảo không có hardcoded path ngoài module này
    - _Requirements: 1.2, 1.5_

  - [x]* 1.3 Viết `tests/test_config.py` — unit tests cho Config
    - Test load với root và split hợp lệ
    - Test tất cả giá trị mặc định (`MAX_TOOL_CALLS=8`, v.v.)
    - Test không có hardcoded path ngoài config
    - _Requirements: 1.2_

- [x] 2. Khóa dependency và cấu hình deterministic
  - Tạo `requirements.lock` với version cố định cho tất cả dependencies: `onnxruntime`, `transformers`, `torch`, `soundfile`, `librosa`, `hypothesis`, `pytest`, `pytest-timeout`, và các dependency liên quan
  - Tạo `src/common/time_utils.py` với `parse_relative_time()` và `normalize_datetime()`
  - Tạo `tests/conftest.py` với shared fixtures: sample fixture từ train, mock ToolEnv, mock Config
  - _Dependencies: Task 1_
  - _Requirements: 1.3, 1.4, 6.5_

  - [x] 2.1 Tạo `requirements.lock` với phiên bản cố định
    - List đầy đủ dependency với version pin (không dùng `>=`)
    - _Requirements: 1.3_

  - [x] 2.2 Viết `src/common/time_utils.py`
    - Implement `parse_relative_time(expression, current_time, timezone) -> str | None`
    - Xử lý: "mai", "ngày kia", "tối nay", "sau 2 tiếng", "hôm nay", "tuần tới"
    - Implement `normalize_datetime(dt_str) -> str` đảm bảo có timezone suffix
    - Trả `None` nếu không nhận dạng được — không sửa expression gốc
    - _Requirements: 6.5_

  - [x] 2.3 Tạo `tests/conftest.py` với shared fixtures
    - Fixture `sample_fixture` từ file JSON tĩnh trong `tests/fixtures/`
    - Fixture `mock_config` dùng `load_config`
    - Fixture `mock_env` (mock ToolEnv) dùng unittest.mock
    - _Requirements: 1.4_

- [x] 3. Smoke test ToolEnv contract
  - Viết `tests/test_toolenv_smoke.py` xác minh contract ToolEnv hoạt động đúng với mẫu thực từ `public_test`
  - Test phải chạy được mà không cần model (dùng fixture)
  - _Dependencies: Task 1, Task 2_
  - _Requirements: 10.1, 10.5, 15.1, 15.3_

  - [x] 3.1 Viết `tests/test_toolenv_smoke.py` — contract tests
    - Test tạo đúng một ToolEnv cho một sample
    - Test `env.validate()` không thêm vào `get_tool_calls()`
    - Test `env.call()` ghi cả rejected call (`ok=false`) vào `get_tool_calls()`
    - Test `env.get_state_hash()` trả chuỗi hex đúng 64 ký tự
    - Test hai lần chạy trên cùng sample cho cùng kết quả (deterministic)
    - Không sửa bất kỳ file trong `zaic_tools/` hoặc `*_environment/`
    - _Requirements: 10.1, 10.5, 15.1, 15.3_

- [x] 4. Dataset loader
  - Viết `src/inference/dataset.py` với logic đọc JSONL theo split
  - Tạo fixture JSONL cho tests
  - _Dependencies: Task 1, Task 2_
  - _Requirements: 2.1, 2.2, 2.3, 2.4, 2.5_

  - [x] 4.1 Viết `src/inference/dataset.py` — DatasetLoader
    - Implement `DatasetLoader.load(split, root) -> Iterable[dict]`
    - Đọc từng dòng JSONL, giữ nguyên field `id`, `audio`, `context`, `history`
    - Khi split là `train`, đọc thêm `audio_text` và `label` nếu có
    - Phân biệt ba split: `train`, `public_test`, `private_test`
    - Nếu một dòng không parse được: ghi log ERROR, bỏ qua, tiếp tục
    - Implement `create_validation_split(train_data, seed) -> tuple[list, list]` với fixed seed
    - KHÔNG sử dụng field từ `public_test`/`private_test` để tuning
    - _Requirements: 2.1, 2.2, 2.3, 2.4, 2.5, 2.6_

  - [x]* 4.2 Viết unit tests cho DatasetLoader
    - Test đọc train JSONL có `audio_text` và `label`
    - Test bỏ qua dòng lỗi không dừng toàn bộ pipeline
    - Test validation split cố định với cùng seed
    - _Requirements: 2.4, 2.5_

---

### NHÓM 2 — ASR & Âm thanh

- [x] 5. Audio preprocessing
  - Viết `src/asr/preprocessor.py` với `AudioPreprocessor`
  - _Dependencies: Task 1, Task 2_
  - _Requirements: 3.1, 3.2, 3.3, 3.4, 3.5_

  - [x] 5.1 Viết `AudioPreprocessor` trong `src/asr/preprocessor.py`
    - Implement `load_and_normalize(wav_path) -> np.ndarray`
    - Chuyển về mono bằng cách average các channel
    - Resample về 16 kHz nếu cần
    - Cắt tại `MAX_AUDIO_DURATION_SEC`, ghi WARNING vào log
    - File không tồn tại hoặc lỗi: ghi ERROR, trả array rỗng, không crash
    - Xử lý hoàn toàn in-memory, không ghi file tạm
    - _Requirements: 3.1, 3.2, 3.3, 3.4, 3.5_

  - [x]* 5.2 Viết `tests/test_audio.py` — unit tests AudioPreprocessor
    - Test WAV stereo → mono 16 kHz
    - Test cắt audio vượt `MAX_AUDIO_DURATION_SEC`
    - Test file không tồn tại → trả array rỗng, không crash
    - _Requirements: 3.1, 3.2, 3.3, 3.4_

- [x] 6. Tích hợp Gipformer ONNX local
  - Viết `src/asr/gipformer_onnx.py` với `GipformerASR`
  - _Dependencies: Task 5_
  - _Requirements: 4.1, 4.2, 4.3, 4.4, 4.5_

  - [x] 6.1 Viết `GipformerASR` trong `src/asr/gipformer_onnx.py`
    - Load ONNX model từ `models/gipformer1.5-68M-rnnt/` — không gọi API ngoài
    - Ưu tiên ONNX Runtime INT8, fallback CPU khi GPU không khả dụng
    - Warm-up inference trên audio giả ngay sau khi load model
    - Implement `transcribe(audio: np.ndarray) -> str` — trả "" nếu array rỗng hoặc lỗi
    - Implement `transcribe_file(wav_path: str) -> str` — wrapper tiện lợi
    - Output là text thuần tiếng Việt đã normalize (số, ngày giờ, ký tự đặc biệt)
    - Deterministic: greedy decode, không random sampling
    - _Requirements: 4.1, 4.2, 4.3, 4.4, 4.5_

  - [x]* 6.2 Viết property test cho Gipformer determinism (Property 6)
    - **Property 6: Transcript normalize round-trip**
    - Với bất kỳ audio WAV hợp lệ: `transcribe(audio)` phải là UTF-8 thuần, không Markdown/HTML, giống hệt qua nhiều lần gọi
    - **Validates: Requirements 4.4, 4.5**
    - _Tests: tests/test_properties.py_

- [x] 7. ASR benchmark trên train
  - Viết `scripts/run_train_transcript.py` và `evaluation/error_analysis.py`
  - _Dependencies: Task 4, Task 6_
  - _Requirements: 4.6, 12.6_

  - [x] 7.1 Viết `scripts/run_train_transcript.py` — ASR benchmark
    - Chạy Gipformer trên train split, so sánh với `audio_text` gold
    - Tính CER/WER tổng thể và riêng: tên riêng, số tiền, ngày giờ, địa danh, số điện thoại
    - Ghi log kết quả — KHÔNG dùng kết quả để điều chỉnh model
    - Báo cáo riêng Gold_Transcript baseline vs Full-ASR baseline
    - _Requirements: 4.6_

  - [x] 7.2 Viết `evaluation/error_analysis.py` — error categorization
    - Implement `categorize_asr_errors(predicted, gold) -> ErrorReport`
    - Phân loại lỗi: tên riêng, số tiền, ngày giờ, địa danh, số điện thoại
    - _Requirements: 4.6_

- [x] 8. Transcript/history builder
  - Viết `HistoryBuilder` vào `src/asr/gipformer_onnx.py`
  - _Dependencies: Task 6_
  - _Requirements: 5.1, 5.2, 5.3, 5.4, 5.5_

  - [x] 8.1 Viết `HistoryBuilder` trong `src/asr/gipformer_onnx.py`
    - Implement `build(item, use_gold=False) -> list[dict]`
    - Luôn ASR `item["audio"]` (lượt user cuối) khi `use_gold=False`
    - Khi `use_gold=True` và `audio_text` có mặt: dùng gold transcript, không chạy ASR
    - Lazy ASR: chỉ ASR lượt user trong history khi cần để resolve reference
    - KHÔNG replay `history[].tool_calls`
    - Cache transcript trong bộ nhớ, không ghi ra file
    - _Requirements: 5.1, 5.2, 5.3, 5.4, 5.5_

  - [x]* 8.2 Viết unit tests cho HistoryBuilder
    - Test use_gold=True dùng audio_text, không chạy ASR
    - Test history không cần → skip ASR history
    - Test không replay tool_calls từ history
    - _Requirements: 5.2, 5.4, 5.5_

---

### NHÓM 3 — Agent, Schema & ToolEnv

- [x] 9. Prompt/Context builder
  - Viết `src/agent/prompts.py` và `src/agent/context_builder.py`
  - _Dependencies: Task 2, Task 4_
  - _Requirements: 6.1, 6.2, 6.3, 6.4, 6.5_

  - [x] 9.1 Viết `src/agent/prompts.py` — prompt templates
    - Implement `SYSTEM_PROMPT_TEMPLATE` với tất cả chỉ thị cho Qwen (tool catalog, no ID fabrication, no self-assess success, read/write/meta, ask_missing_info, done khi ngoài phạm vi)
    - Implement `build_system_prompt(installed_tools, current_time, timezone, user_profile) -> str`
    - Implement `build_tool_observation(result, max_chars=2000) -> str` — cắt output dài
    - Implement `count_tokens_approx(text) -> int` — ước tính bằng chars/3.5
    - _Requirements: 6.1, 6.2, 6.3_

  - [x] 9.2 Viết `src/agent/context_builder.py` — ContextBuilder
    - Implement `ContextBuilder.build_messages(item, transcript, transcript_history) -> list[dict]`
    - Chỉ đưa tool schemas của `installed_apps` vào prompt
    - Rút gọn schema: giữ `description`, `required`, `enum`, `type`, `x-ref`, `x-one-of`, `x-match`
    - Cắt history từ đầu nếu vượt `MAX_CONTEXT_TOKENS`
    - Implement `build_tool_schemas(installed_apps, catalog) -> list[dict]`
    - Implement `resolve_relative_time(text, current_time, timezone) -> str` — dùng `time_utils`
    - _Requirements: 6.1, 6.2, 6.3, 6.4, 6.5_

  - [x]* 9.3 Viết unit tests cho ContextBuilder
    - Test chỉ có tool schema của installed_apps trong prompt
    - Test cắt context khi vượt MAX_CONTEXT_TOKENS
    - Test resolve_relative_time "mai" → ISO-8601 đúng
    - _Requirements: 6.2, 6.4, 6.5_

- [x] 10. Qwen local planner
  - Viết `src/agent/qwen_planner.py` với `QwenPlanner`
  - _Dependencies: Task 1, Task 9_
  - _Requirements: 7.1, 7.2, 7.3, 7.4_

  - [x] 10.1 Viết `QwenPlanner` trong `src/agent/qwen_planner.py`
    - Load tokenizer và model từ `models/Qwen3.5-4B/` với revision `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` — không gọi API ngoài, không gọi Hugging Face Inference Provider
    - `enable_thinking=False`, greedy decode: `do_sample=False`, `temperature=1.0`
    - Implement `next_action(messages, max_new_tokens=512) -> str` — trả raw string chưa parse
    - Set seed trước mỗi lần generate để đảm bảo deterministic
    - _Requirements: 7.1, 7.2, 7.3, 7.4_

  - [x]* 10.2 Viết unit tests cho QwenPlanner (mock model)
    - Test generate với mock model trả đúng raw string
    - Test seed cố định cho cùng output
    - _Requirements: 7.3_

- [x] 11. JSON/Schema parser
  - Viết `src/agent/schema.py` với `SchemaValidator`, `ParseError`, `SchemaError`
  - _Dependencies: Task 2, Task 9_
  - _Requirements: 8.1, 8.2, 8.3, 8.4, 8.5_

  - [x] 11.1 Viết `src/agent/schema.py` — SchemaValidator
    - Implement `ParseError(Exception)` và `SchemaError(Exception)`
    - Implement `parse_intent(raw_text) -> dict`
      - Strip markdown code fences nếu có
      - Raise `ParseError` nếu không tìm được JSON hợp lệ
    - Implement `validate_call(env, intent) -> tuple[bool, str | None]`
      - Gọi `env.validate(name, arguments)` — KHÔNG gọi `env.call()` trong hàm này
    - Implement `normalize_arguments(arguments, current_time, timezone) -> dict`
      - Chuyển datetime tương đối tiếng Việt sang ISO-8601 qua `time_utils`
      - Không sửa số tiền, số điện thoại, nội dung fuzzy text
    - Implement `classify_error(error) -> str` — `"parse_error"` | `"schema_error"`
    - _Requirements: 8.1, 8.2, 8.3, 8.4, 8.5_

  - [x]* 11.2 Viết `tests/test_schema.py` — unit tests SchemaValidator
    - Test `ParseError` khi input không phải JSON
    - Test `SchemaError` khi `env.validate` trả `ok=false`
    - Test `normalize_arguments` chuyển "mai" → ISO-8601 đúng
    - Test `classify_error` trả đúng loại cho từng exception
    - _Requirements: 8.1, 8.3_

  - [x]* 11.3 Viết property test cho JSON parse round-trip (Property 7)
    - **Property 7: JSON parse + re-serialize bảo toàn intent**
    - Với bất kỳ JSON intent string hợp lệ, `parse_intent(text)` trả dict mà `json.dumps()` tạo JSON tương đương — không mất field, không thêm field
    - **Validates: Requirements 8.1, 8.3**
    - _Tests: tests/test_properties.py_

- [x] 12. Bounded agent loop
  - Viết `AgentLoop`, `AgentState`, `Intent` vào `src/inference/run.py`
  - _Dependencies: Task 9, Task 10, Task 11_
  - _Requirements: 9.1, 9.2, 9.3, 9.4, 9.5, 9.6, 9.7, 9.8, 9.9_

  - [x] 12.1 Viết `Intent` dataclass và `AgentState` dataclass trong `src/inference/run.py`
    - `Intent`: `action`, `tool`, `arguments`, `reason`, method `fingerprint()`
    - `AgentState`: tất cả counter fields (`agent_turns`, `tool_calls_count`, v.v.), `start_time`, `call_fingerprints`, `messages`, property `elapsed`
    - _Requirements: 9.8_

  - [x] 12.2 Viết `AgentLoop.run()` trong `src/inference/run.py`
    - Implement bounded loop với tất cả stop conditions:
      - `tool_calls_count >= MAX_TOOL_CALLS`
      - `agent_turns >= MAX_AGENT_TURNS`
      - `elapsed >= HARD_DEADLINE_SEC` → dừng trước LLM/tool call tiếp theo
      - `elapsed >= SOFT_DEADLINE_SEC` → không mở nhánh kế hoạch mới
      - action=`done`
      - action=`waiting_for_user` (từ `env.call` result)
      - Cùng fingerprint lặp `MAX_SAME_CALL_REPEAT` lần
      - `MAX_NOOP_FAILURES` noop liên tiếp
    - Retry `MAX_PARSE_RETRIES` lần khi `ParseError`, không gọi ToolEnv khi retry
    - Khi `env.validate` trả `ok=false`: KHÔNG gọi `env.call`, chuyển lỗi lại Planner
    - Khi `env.call` trả `ok=false`: giữ call trong log, không retry y hệt, mặc định dừng
    - Dùng `time.monotonic()` — không dùng wall clock
    - Ghi `AgentRunLog` vào `logs/` sau mỗi sample — KHÔNG vào `submission.jsonl`
    - _Requirements: 9.1, 9.2, 9.3, 9.4, 9.5, 9.6, 9.7, 9.8, 9.9_

  - [x]* 12.3 Viết `tests/test_agent_loop.py` — unit tests AgentLoop
    - Test dừng đúng khi đạt `MAX_TOOL_CALLS`
    - Test dừng đúng khi action=`done`
    - Test dừng đúng khi `waiting_for_user=true`
    - Test dừng đúng khi duplicate fingerprint
    - Test dừng đúng khi `MAX_NOOP_FAILURES`
    - Test dừng đúng khi `HARD_DEADLINE` (mock `time.monotonic`)
    - Test `env.call` KHÔNG được gọi sau khi `validate` trả `ok=false`
    - _Requirements: 9.1, 9.3, 9.6, 9.7_

  - [x]* 12.4 Viết property tests cho AgentLoop (Property 4, Property 5)
    - **Property 4: Agent loop không bao giờ vượt giới hạn**
    - Với bất kỳ sequence actions nào: loop phải dừng khi bất kỳ stop condition đúng
    - **Validates: Requirements 9.1, 9.2, 9.3, 9.4, 9.6**
    - **Property 5: Schema validation trước env.call**
    - Với bất kỳ intent mà `env.validate` trả `ok=false`: `env.call` không bao giờ được gọi
    - **Validates: Requirements 8.2, 8.5**
    - _Tests: tests/test_properties.py_

- [x] 13. ToolEnv adapter
  - Viết `src/inference/toolenv_adapter.py` với các guard cho ToolEnv contract
  - _Dependencies: Task 3, Task 12_
  - _Requirements: 10.1, 10.2, 10.3, 10.4, 10.5, 10.6_

  - [x] 13.1 Viết `src/inference/toolenv_adapter.py` — ToolEnvAdapter
    - Implement `ToolEnvAdapter` wrapping `ToolEnv` với strict guards:
      - Chỉ gọi tool có trong `context.installed_apps` của sample + `sys.ask_missing_info`
      - KHÔNG đọc, copy, parse bất kỳ file `*_environment/**/state.json`
      - KHÔNG replay `history[].tool_calls`
      - KHÔNG tự tính `state_hash` — luôn lấy từ `env.get_state_hash()`
      - Tool result đưa vào observation dưới dạng JSON giới hạn kích thước, không dump toàn bộ state
    - Implement `validate(name, arguments) -> dict` — gọi `env.validate`, không log
    - Implement `call(name, arguments) -> dict` — gọi `env.call`, luôn log kể cả rejected
    - _Requirements: 10.1, 10.2, 10.3, 10.4, 10.5, 10.6_

  - [x]* 13.2 Viết property test cho ToolEnv side-effect (Property 8)
    - **Property 8: env.validate không tạo side-effect**
    - Với bất kỳ `env.validate(name, args)`: `get_tool_calls()` trước và sau phải giống hệt
    - **Validates: Requirements 8.2, 10.1**
    - _Tests: tests/test_properties.py_

  - [x]* 13.3 Viết property test cho tool call scope (Property 10)
    - **Property 10: Tool call chỉ thuộc installed_apps**
    - Với bất kỳ sample: tất cả `name` trong `get_tool_calls()` thuộc `installed_apps ∪ {sys.ask_missing_info}`
    - **Validates: Requirements 10.2, 17.2**
    - _Tests: tests/test_properties.py_

- [x] 14. Result builder và submission output
  - Viết `src/inference/result_builder.py` với `ResultBuilder`
  - Viết `ToolCallRecord`, `AgentRunLog` dataclasses
  - _Dependencies: Task 12, Task 13_
  - _Requirements: 11.1, 11.2, 11.3, 11.4, 11.5_

  - [x] 14.1 Viết `ResultBuilder` trong `src/inference/result_builder.py`
    - Implement `build_line(sample_id, env) -> dict`
      - `{"id": sample_id, "tool_calls": env.get_tool_calls(), "state_hash": env.get_state_hash()}`
      - KHÔNG tự tính state_hash
    - Implement `write_submission(results, output_path) -> None`
      - UTF-8, một dòng/mẫu, không debug info, không transcript, không state
    - Implement `build_fallback_line(sample_id, env) -> dict`
      - Fallback khi sample lỗi runtime không phục hồi được
    - _Requirements: 11.1, 11.2, 11.3, 11.4, 11.5_

  - [x] 14.2 Viết `ToolCallRecord` và `AgentRunLog` dataclasses
    - `ToolCallRecord`: `turn`, `name`, `arguments`, `result`, `elapsed_ms`, `was_schema_error`, `was_noop`
    - `AgentRunLog`: `sample_id`, `elapsed_ms`, `agent_turns`, `tool_calls_count`, `schema_errors`, `noop_failures`, `parse_retries`, `stop_reason`, `records`
    - Ghi `AgentRunLog` vào `logs/run_<timestamp>.jsonl` — KHÔNG vào `submission.jsonl`
    - _Requirements: 9.9, 13.4_

  - [x]* 14.3 Viết `tests/test_submission.py` — unit tests submission format
    - Test submission có đúng một dòng cho mỗi sample (kể cả sample lỗi)
    - Test fallback line được ghi khi sample throw exception
    - Test không có debug info trong submission
    - _Requirements: 11.3, 11.4, 11.5_

  - [x]* 14.4 Viết property tests cho submission (Property 1, Property 2, Property 3)
    - **Property 1: Submission luôn có đúng một dòng cho mỗi sample**
    - Với bất kỳ danh sách sample hợp lệ, `submission.jsonl` phải có đúng `len(samples)` dòng
    - **Validates: Requirements 11.3, 11.4**
    - **Property 2: Tool calls trong submission là subset của env.get_tool_calls()**
    - `tool_calls` trong submission phải bằng chính xác `env.get_tool_calls()`, đúng thứ tự, bao gồm rejected calls
    - **Validates: Requirements 11.1, 17.6**
    - **Property 3: state_hash không bao giờ tự tính**
    - `state_hash` trong submission phải là hex 64 ký tự từ `env.get_state_hash()`
    - **Validates: Requirements 10.5, 17.5**
    - _Tests: tests/test_properties.py_

- [x] 15. Checkpoint — Kiểm tra toàn bộ tests pass
  - Ensure all tests pass, ask the user if questions arise.

---

### NHÓM 4 — Evaluation & Tích hợp

- [x] 16. Validation split cố định từ train
  - Hoàn thiện logic validation split trong `src/inference/dataset.py`
  - Viết `scripts/benchmark.py` — framework benchmark
  - _Dependencies: Task 4_
  - _Requirements: 2.4, 12.4, 12.5_

  - [x] 16.1 Hoàn thiện `create_validation_split()` trong `src/inference/dataset.py`
    - Fixed seed đảm bảo cùng tập qua nhiều lần chạy
    - KHÔNG rò rỉ dữ liệu từ public/private test vào validation
    - _Requirements: 2.4, 12.4_

  - [x] 16.2 Viết `scripts/benchmark.py` — framework đo latency
    - Chạy pipeline trên validation split
    - Đo p50/p95/p99/max latency
    - Ghi log `id`, `elapsed_ms`, `agent_turns`, `tool_calls_count`, `schema_errors`, `noop_failures`, `parse_retries`
    - _Requirements: 12.3, 13.4_

- [x] 17. Internal scorer
  - Viết `evaluation/scorer.py` với `InternalScorer`, `SampleScore`, `SplitScore`
  - _Dependencies: Task 14, Task 16_
  - _Requirements: 12.1, 12.2, 12.3, 12.4, 12.5, 12.6_

  - [x] 17.1 Viết `InternalScorer` trong `evaluation/scorer.py`
    - Implement `score_sample(predicted, label) -> SampleScore`
      - So sánh `tool_calls` với `label.tool_calls`: precision, recall, F1
      - So sánh `state_hash` với `label.final_state` hash: state-match
    - Implement `score_split(predictions, labels) -> SplitScore`
      - Tổng hợp precision, recall, F1, state-match rate
      - Tính schema_error_rate, noop_failure_rate
      - Tính latency p50/p95/p99/max
    - KHÔNG sử dụng dữ liệu từ public_test/private_test
    - Báo cáo riêng Gold_Transcript baseline và Full-ASR baseline
    - _Requirements: 12.1, 12.2, 12.3, 12.4, 12.5, 12.6_

  - [x] 17.2 Viết unit tests cho InternalScorer
    - Test score_sample với exact match và partial match
    - Test state-match calculation
    - Test latency percentile computation
    - _Requirements: 12.1, 12.2_

- [x] 18. Pipeline end-to-end: audio → ASR → Agent → ToolEnv
  - Viết hàm `infer()` đầy đủ trong `src/inference/run.py` kết nối tất cả module
  - Viết `tests/test_integration_smoke.py`
  - _Dependencies: Task 6, Task 8, Task 9, Task 10, Task 11, Task 12, Task 13, Task 14_
  - _Requirements: 13.1, 13.3, 13.4, 13.5_

  - [x] 18.1 Viết `infer(item, cfg, asr, planner) -> dict` trong `src/inference/run.py`
    - Tạo `ToolEnv` đúng một lần/sample
    - Gọi `HistoryBuilder.build()` → transcript hiện tại + history
    - Gọi `ContextBuilder.build_messages()` → messages
    - Chạy `AgentLoop.run()` → AgentState
    - Trả `ResultBuilder.build_line()` → `{"id", "tool_calls", "state_hash"}`
    - Khi exception không phục hồi: ghi ERROR log, dùng `build_fallback_line()`, tiếp tục sample tiếp theo
    - _Requirements: 13.1, 13.5_

  - [x] 18.2 Viết `tests/test_integration_smoke.py` — smoke test
    - Pipeline đầu cuối trên fixture sample từ train (dùng gold transcript)
    - Kiểm tra output đúng format submission
    - Chạy hai lần, so sánh output giống hệt (deterministic)
    - _Requirements: 13.3_

  - [x] 18.3 Viết property test cho pipeline determinism (Property 9)
    - **Property 9: Pipeline deterministic**
    - Với bất kỳ sample, chạy hai lần cùng config, seed, model weights → cùng dòng submission
    - **Validates: Requirements 1.4, 13.3**
    - _Tests: tests/test_properties.py_

- [x] 19. Public test inference (inference/evaluation only)
  - Viết `scripts/run_public_test.py`
  - _Dependencies: Task 18_
  - _Requirements: 13.2, 17.1, 17.2, 17.3_

  - [x] 19.1 Viết `scripts/run_public_test.py` — public test inference
    - Chạy pipeline trên `public_test` ở chế độ inference thuần túy
    - KHÔNG sử dụng transcript, tool trace, state, output hoặc metric của public_test để thay đổi bất kỳ tham số nào
    - KHÔNG gọi API ngoài
    - KHÔNG đọc `*_environment/**/state.json` trực tiếp
    - Kiểm tra format và latency chỉ — không feedback vào model/config
    - _Requirements: 13.2, 17.1, 17.2, 17.3_

- [x] 20. Benchmark hiệu năng
  - Hoàn thiện `scripts/benchmark.py` với profiling đầy đủ
  - _Dependencies: Task 17, Task 18_
  - _Requirements: 13.4_

  - [x] 20.1 Hoàn thiện `scripts/benchmark.py` — full performance profiling
    - Đo load time cho Gipformer và Qwen
    - Đo p50/p95/p99/max latency per-sample trên validation split
    - Đo RAM peak và VRAM peak (nếu GPU)
    - Đo OOM scenarios
    - Đo timeout rate (samples vượt SOFT/HARD deadline)
    - _Requirements: 13.4_

---

### NHÓM 5 — Đóng gói & Bàn giao

- [x] 21. Docker image offline (artifact implementation complete; runtime build awaits Qwen shards)
  - Viết `Dockerfile` với tất cả assets local
  - _Dependencies: Task 18, Task 19_
  - _Requirements: 14.1, 14.2, 14.3, 14.4, 14.5, 14.6_

  - [x] 21.1 Viết `Dockerfile` — offline image
    - Copy tất cả model weights (`models/`) vào image — không tải lúc runtime
    - Cài đặt tất cả dependencies từ `requirements.lock`
    - Set entrypoint: nhận dataset qua mount `/data`, ghi output ra `result/submission.jsonl`
    - Đảm bảo chạy được với `--network none`
    - Chỉ đóng gói model/code/data có license hợp lệ (MIT, Apache-2.0)
    - KHÔNG ghi model weights hoặc dataset vào Git
    - _Requirements: 14.1, 14.2, 14.3, 14.5, 14.6_

  - [x] 21.2 Viết script kiểm tra Docker checksum
    - Build image, chạy ba lần với cùng input, so sánh checksum output
    - Xác minh `--network none` hoạt động đúng
    - _Requirements: 14.4_

- [x] 22. Regression tests và validation command
  - Viết `scripts/check_parameters.py` và hoàn thiện test suite
  - _Dependencies: Task 3, Task 18_
  - _Requirements: 15.1, 15.2, 15.3, 15.4, 15.5, 16.1, 16.2, 16.3, 16.4_

  - [x] 22.1 Viết `scripts/check_parameters.py` — parameter count verifier (verifier ready; local shard assets pending)
    - Đếm tổng parameters từ file model thực tế (không dùng số UI)
    - Xác minh Qwen3.5-4B < 5B parameters
    - Xác minh tổng hệ thống (Qwen + Gipformer) < 6B parameters
    - Ghi lại revision SHA, dtype, count và ngày kiểm tra vào `worked.md`
    - _Requirements: 15.5, 16.1, 16.2, 16.3, 16.4_

  - [x] 22.2 Hoàn thiện `tests/test_properties.py` — tất cả property tests
    - Đảm bảo đủ 10 property tests từ design.md với min 100 iterations mỗi property
    - Mỗi test được tag: `Feature: lifemate-agent, Property <N>: <mô tả>`
    - _Requirements: 15.1_

  - [x] 22.3 Hoàn thiện smoke test và validate command
    - Ensure `pytest tests/ -v --timeout=60` pass toàn bộ
    - Verify `python -m zaic_tools --split public_test --root train+public_test --validate result/submission.jsonl` hoạt động
    - Test KHÔNG sửa bất kỳ file trong `zaic_tools/` hoặc `*_environment/`
    - _Requirements: 15.2, 15.3, 15.4_

- [x] 23. Checkpoint cuối — Kiểm tra toàn bộ hệ thống (63 tests passed; external model/Docker runtime pending assets)
  - Ensure all tests pass, ask the user if questions arise.

- [x]* 24. Handoff release candidate (optional; documented with external model-asset blocker)
  - Cập nhật `worked.md` với: files thay đổi, commands, results, known issues
  - Ghi rõ revision SHA, parameter count đã xác minh, license notes
  - Ghi known issues và phần chưa kiểm tra được
  - Hướng dẫn tái lập: lệnh build Docker, lệnh chạy inference, lệnh validate submission
  - _Requirements: 14.5_

## Notes

- Tasks đánh dấu `*` là optional — có thể bỏ qua để chạy MVP nhanh hơn
- Mỗi task tham chiếu requirement cụ thể để đảm bảo traceability
- Checkpoints (Tasks 15, 23) đảm bảo xác nhận tích lũy
- Property tests (từ design.md) kiểm tra invariants trên input ngẫu nhiên; unit tests kiểm tra ví dụ cụ thể và edge cases
- **Ràng buộc bất biến nhắc lại:** không sửa `zaic_tools`, không gọi API ngoài, không dùng public/private test để tuning, không tạo ToolEnv lần hai, không tự tính state_hash, giữ tất cả rejected calls

## Task Dependency Graph

```json
{
  "waves": [
    { "id": 0, "tasks": ["1.1", "1.2"] },
    { "id": 1, "tasks": ["1.3", "2.1", "2.2", "2.3"] },
    { "id": 2, "tasks": ["3.1", "4.1"] },
    { "id": 3, "tasks": ["4.2", "5.1"] },
    { "id": 4, "tasks": ["5.2", "6.1"] },
    { "id": 5, "tasks": ["6.2", "7.1", "7.2", "8.1"] },
    { "id": 6, "tasks": ["8.2", "9.1", "9.2"] },
    { "id": 7, "tasks": ["9.3", "10.1"] },
    { "id": 8, "tasks": ["10.2", "11.1"] },
    { "id": 9, "tasks": ["11.2", "11.3", "12.1"] },
    { "id": 10, "tasks": ["12.2"] },
    { "id": 11, "tasks": ["12.3", "12.4", "13.1"] },
    { "id": 12, "tasks": ["13.2", "13.3", "14.1", "14.2"] },
    { "id": 13, "tasks": ["14.3", "14.4", "16.1", "16.2"] },
    { "id": 14, "tasks": ["17.1", "18.1"] },
    { "id": 15, "tasks": ["17.2", "18.2", "18.3"] },
    { "id": 16, "tasks": ["19.1", "20.1"] },
    { "id": 17, "tasks": ["21.1", "22.1", "22.2"] },
    { "id": 18, "tasks": ["21.2", "22.3", "24"] }
  ]
}
```
