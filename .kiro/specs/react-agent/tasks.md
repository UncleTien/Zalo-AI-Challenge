# Implementation Plan: react-agent

## Overview

Triển khai feature react-agent theo hai pha tích hợp vào LifeMate Agent:

- **Pha 1** cải thiện baseline bằng cách mở rộng `time_utils.py` với 3 pattern thời gian tiếng Việt mới và làm phong phú `SYSTEM_PROMPT_TEMPLATE` với hướng dẫn read-before-write + few-shot CoT. Không thay đổi flow code, không yêu cầu chạy model.
- **Pha 2** triển khai cơ chế ReAct (Reason–Act–Observe): tạo `ThoughtParser`, thêm `REACT_SYSTEM_PROMPT_TEMPLATE`, mở rộng `Config`, xây dựng `ReactAgentLoop`, và cập nhật `infer()` để routing theo `ENABLE_REACT`. Cung cấp script benchmark so sánh hai mode.

Tất cả thay đổi đảm bảo backward compatibility hoàn toàn (`ENABLE_REACT=False` → output bit-identical với baseline).

## Tasks

- [x] 1. Mở rộng time_utils — 3 pattern thời gian tiếng Việt mới
  - [ ] 1.1 Thêm helpers và regex vào `src/common/time_utils.py`
    - Thêm dict `_VN_DIGITS` ánh xạ chữ số tiếng Việt sang số nguyên (một→1 … mười hai→12)
    - Thêm dict `_BUOI_OFFSET` định nghĩa dải giờ cho sáng/trưa/chiều/tối
    - Thêm regex `_RUOI_RE`, `_GIO_BUOI_RE`, `_NUA_TIENG_RE`
    - Thêm guard regex `_PHONE_GUARD` (7–15 chữ số) và `_MONEY_GUARD` (đơn vị tiền tệ)
    - Implement helper `_is_phone_or_money(text: str) -> bool`
    - Implement helper `_parse_vn_number(s: str) -> int | None` chuyển chữ hoặc chữ số → int
    - Implement helper `_apply_buoi(hour: int, buoi: str | None) -> int` áp dụng offset buổi
    - Tích hợp 3 nhánh mới vào `parse_relative_time()`: nửa tiếng, N rưỡi [buổi], N giờ [buổi] — đặt trước `return None` cuối hàm, sau guard `_is_phone_or_money`
    - _Requirements: 2.1, 2.2, 2.3, 2.4, 2.5, 2.6, 2.7_

  - [ ] 1.2 Cập nhật regex `_RELATIVE_RE` trong `src/agent/context_builder.py`
    - Mở rộng regex nhận dạng pattern `_RELATIVE_RE` (hoặc tương đương) để khớp các biểu thức dạng `rưỡi`, `giờ sáng/chiều/tối`, `nửa tiếng` và đảm bảo chúng được chuyển qua `parse_relative_time()`
    - _Requirements: 2.1, 2.2, 2.3_

  - [x] 1.3 Viết unit tests và property tests cho time_utils mới
    - Bổ sung vào `tests/test_time_utils.py`: cases cho `5 rưỡi sáng` → `05:30`, `7 rưỡi tối` → `19:30`, `chín giờ sáng` → `09:00`, `3 giờ chiều` → `15:00`, `nửa tiếng nữa` → current+30min
    - Test guard: số điện thoại 10 chữ số → `None`, chuỗi tiền `100k` → `None`
    - **Property 3: time_utils deterministic** — gọi hai lần cùng input, kết quả phải giống nhau
    - **Property 4: phone guard** — bất kỳ chuỗi 7–15 chữ số đều trả `None`
    - **Property 8: rưỡi → minute=30** — với mọi N trong 1–12, mọi buổi tuỳ chọn, phút output phải là 30
    - _Requirements: 2.1, 2.2, 2.3, 2.4, 2.7_

- [x] 2. Cải thiện SYSTEM_PROMPT_TEMPLATE — hướng dẫn read-before-write
  - [ ] 2.1 Cập nhật `SYSTEM_PROMPT_TEMPLATE` trong `src/agent/prompts.py`
    - Thêm section phân loại tool: **Read_Tool** (tra cứu, không thay đổi state), **Write_Tool** (tạo/sửa/xóa state), **Meta_Tool** (`sys.ask_missing_info`)
    - Thêm nguyên tắc bắt buộc: khi cần ID (contact_id, event_id, device_id…) để gọi Write_Tool, PHẢI gọi Read_Tool tương ứng trước — không tự tạo ID
    - Thêm hướng dẫn explicit: không trả `action=done` khi chưa thử gọi Read_Tool lấy thông tin còn thiếu
    - Thêm tối thiểu 2 few-shot CoT examples ngắn (khoảng 400–600 token mỗi example) viết bằng tiếng Việt: (1) đọc contacts → gửi SMS, (2) đọc calendar → xóa event
    - Kiểm tra `count_tokens_approx(render(template))` với bất kỳ `installed_tools` hợp lệ nào vẫn ≤ 16.384 token
    - _Requirements: 1.1, 1.2, 1.3, 1.4, 1.5, 1.6_

- [x] 3. Checkpoint — Pha 1 hoàn chỉnh
  - Đảm bảo tất cả tests liên quan Pha 1 pass, hỏi người dùng nếu có vấn đề.

- [x] 4. Mở rộng Config — thêm ENABLE_REACT và MAX_THINKING_TOKENS
  - [ ] 4.1 Thêm hai field vào `Config` trong `src/common/config.py`
    - Thêm `ENABLE_REACT: bool = False` vào frozen dataclass `Config`
    - Thêm `MAX_THINKING_TOKENS: int = 256` vào frozen dataclass `Config`
    - Thêm validation trong `load_config()`: sau khi collect overrides, kiểm tra `MAX_THINKING_TOKENS >= 0`, nếu không raise `ValueError` với message rõ ràng
    - _Requirements: 4.1, 4.2, 4.3, 4.4, 4.5_

  - [x] 4.2 Viết tests cho Config mới
    - Bổ sung vào `tests/test_config.py`: `ENABLE_REACT` default `False`, `MAX_THINKING_TOKENS` default `256`
    - Test `ENABLE_REACT=False` không ảnh hưởng existing behavior
    - **Property 6: Config từ chối MAX_THINKING_TOKENS âm** — với mọi n < 0, `load_config(..., MAX_THINKING_TOKENS=n)` phải raise `ValueError`
    - _Requirements: 4.1, 4.2, 4.5_

- [x] 5. ThoughtParser — module mới tách reasoning khỏi JSON intent
  - [ ] 5.1 Tạo `src/agent/thought_parser.py`
    - Định nghĩa `SplitResult(NamedTuple)` với fields `thinking: str` và `json_text: str`
    - Định nghĩa regex `_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)`
    - Implement class `ThoughtParser` với `__init__(self, max_thinking_tokens: int = 256)`
    - Implement `split(self, raw_text: str) -> SplitResult`:
      - Non-string input → trả `SplitResult("", "")`
      - Không có `<think>` → trả `SplitResult("", raw_text)`
      - Tách cặp thẻ đầu tiên; ghép before+after thành json_text
      - Nếu `thinking` vượt `max_thinking_tokens * 4` chars: cắt tại limit, log `WARNING`
    - _Requirements: 3.1, 3.2, 3.3, 3.4, 3.5, 3.6_

  - [x] 5.2 Viết unit tests và property tests cho ThoughtParser
    - Tạo `tests/test_thought_parser.py` với cases: tách đúng thinking+json, không có think block, nhiều cặp think (chỉ tách cặp đầu), truncation tại max_chars, empty string, `<think></think>` rỗng
    - **Property 1: ThoughtParser round-trip** — thinking không lọt vào json_text với arbitrary `(thinking_str, json_str)`
    - **Property 2: Backward compat** — string không chứa `<think>` → `thinking=""`, `json_text=s`
    - _Requirements: 3.1, 3.2, 3.3, 3.4, 3.5, 3.6_

- [x] 6. REACT_SYSTEM_PROMPT_TEMPLATE và cập nhật build_system_prompt
  - [ ] 6.1 Thêm `REACT_SYSTEM_PROMPT_TEMPLATE` vào `src/agent/prompts.py`
    - Thêm hằng `REACT_SYSTEM_PROMPT_TEMPLATE`: kế thừa toàn bộ nội dung từ `SYSTEM_PROMPT_TEMPLATE` đã cải thiện (phân loại tool, read-before-write, few-shot examples), cộng thêm section `=== CHẾ ĐỘ REACT ===` hướng dẫn format `<think>…</think>` trước JSON action
    - Section ReAct phải ghi rõ: nội dung trong `<think>` KHÔNG xuất hiện trong `arguments`; sau `</think>` chỉ viết một JSON object thuần
    - Cập nhật signature `build_system_prompt(..., react_mode: bool = False) -> str`: chọn template theo `react_mode`
    - _Requirements: 6.1, 6.2, 6.3, 6.4, 6.5_

  - [ ] 6.2 Cập nhật `src/agent/context_builder.py` — truyền react_mode
    - Sửa `ContextBuilder.build_messages()` để nhận hoặc lấy `cfg.ENABLE_REACT` và truyền `react_mode=cfg.ENABLE_REACT` vào `build_system_prompt()`
    - _Requirements: 6.5, 7.1, 7.2_

- [x] 7. ReactAgentLoop — vòng lặp ReAct (Reason–Act–Observe)
  - [ ] 7.1 Implement class `ReactAgentLoop` trong `src/inference/run.py`
    - Thêm class `ReactAgentLoop` với `__init__(self, planner, validator, context_builder, cfg, logger=None)`
    - Khởi tạo `self._thought_parser = ThoughtParser(max_thinking_tokens=cfg.MAX_THINKING_TOKENS)` trong `__init__`
    - Implement `run(self, item, env, transcript, transcript_history) -> AgentState`:
      - Khởi tạo `state.messages` qua `context_builder.build_messages()`
      - Vòng lặp: kiểm tra tất cả stop conditions giống AgentLoop (hard_deadline, max_agent_turns, soft_deadline)
      - Gọi `planner.next_action()` → `raw`
      - Gọi `self._thought_parser.split(raw)` → `(thinking, json_text)`
      - Append `{"role": "assistant", "content": raw}` vào `state.messages` (lưu cả thinking+json)
      - Gọi `validator.parse_intent(json_text)` — count parse failures, stop nếu vượt `MAX_PARSE_RETRIES`
      - Thực hiện validate + call tool, xử lý tất cả stop conditions của AgentLoop: duplicate_call, max_tool_calls, waiting_for_user, tool_error, max_noop_failures
      - Ghi log qua `_write_log(item, state)`
    - _Requirements: 5.1, 5.2, 5.3, 5.4, 5.5, 5.6, 5.7_

  - [x] 7.2 Viết tests cho ReactAgentLoop
    - Tạo `tests/test_react_loop.py` với `MockPlanner` nhận list responses
    - Test: thinking được lưu trong messages context, JSON intent được parse đúng sau khi strip thinking, fallback khi ThoughtParser trả json_text rỗng (coi là parse error)
    - Test tất cả stop conditions: MAX_TOOL_CALLS, MAX_AGENT_TURNS, done action, duplicate_call, waiting_for_user, parse_error sau MAX_PARSE_RETRIES
    - Test: thinking text không xuất hiện trong `intent.arguments`
    - **Property 5: stop conditions không bao giờ bị vượt** — với arbitrary sequences mock planner outputs
    - **Property 7: thinking không vào tool arguments** — với arbitrary `(thinking, query)` pairs
    - _Requirements: 5.1, 5.2, 5.3, 5.4, 5.5, 9.1_

- [x] 8. Cập nhật infer() — routing theo ENABLE_REACT
  - [ ] 8.1 Thêm routing trong `infer()` tại `src/inference/run.py`
    - Thêm điều kiện: `if cfg.ENABLE_REACT: loop = ReactAgentLoop(...) else: loop = AgentLoop(...)`
    - Interface `infer(item, cfg, asr, planner)` không thay đổi
    - Submission format `{"id", "tool_calls", "state_hash"}` không thay đổi — không có field `thinking`
    - _Requirements: 7.1, 7.2, 7.3, 7.4, 7.5, 7.6_

- [x] 9. Checkpoint — Pha 2 core hoàn chỉnh
  - Đảm bảo tất cả tests Pha 2 pass, ENABLE_REACT=False không gây regression, hỏi người dùng nếu có vấn đề.

- [x] 10. Benchmark script compare_baseline_react
  - [ ] 10.1 Tạo `scripts/compare_baseline_react.py`
    - Implement `parse_args()`: `--root`, `--split`, `--n-samples`, `--seed`, `--output`
    - Implement `load_validation_split(root, split, n_samples, seed)`: lấy tập con cố định từ `train`, không dùng `public_test`/`private_test`
    - Implement `run_mode(items, cfg, mode)`: chạy `infer()` với `ENABLE_REACT=mode` cho từng item; đo latency per sample
    - Implement `compute_metrics(predictions, labels)`: gọi `InternalScorer`, tính `tool_call_f1`, `state_match_rate`, `empty_tool_calls_rate`, latency p50/p95
    - Implement `filter_multistep(items, labels)`: lọc samples có `len(label.tool_calls) >= 2`
    - Implement `main()`: chạy baseline mode → react mode → tính diff → ghi JSON output với cấu trúc `{"metadata": {...}, "baseline": {...}, "react": {...}, "diff": {...}}`
    - Đảm bảo reproducibility: cùng `--seed` và `--n-samples` → cùng partition → cùng output
    - _Requirements: 8.1, 8.2, 8.3, 8.4, 8.5, 8.6_

- [x] 11. Checkpoint cuối — toàn bộ tests pass
  - Chạy `pytest tests/ -v --timeout=60`, đảm bảo không có test nào fail do feature react-agent.
  - Kiểm tra ENABLE_REACT=False không có regression với bất kỳ test hiện có nào.

## Notes

- Tasks đánh dấu `*` là optional — có thể bỏ qua để MVP nhanh hơn; tuy nhiên property tests (Property 1–8) được khuyến nghị mạnh vì các hàm là pure functions với input space lớn
- Mỗi task tham chiếu requirements cụ thể để traceability
- Ràng buộc cứng xuyên suốt: KHÔNG sửa `zaic_tools/` hay `*_environment/**`; thinking text KHÔNG vào tool arguments hay submission; deterministic với seed cố định
- Checkpoints (task 3, 9, 11) là điểm dừng để xác nhận trước khi tiếp tục phase tiếp theo

## Task Dependency Graph

```json
{
  "waves": [
    { "id": 0, "tasks": ["1.1", "2.1", "4.1"] },
    { "id": 1, "tasks": ["1.2", "1.3", "4.2", "5.1"] },
    { "id": 2, "tasks": ["5.2", "6.1"] },
    { "id": 3, "tasks": ["6.2", "7.1"] },
    { "id": 4, "tasks": ["7.2", "8.1"] },
    { "id": 5, "tasks": ["10.1"] }
  ]
}
```
