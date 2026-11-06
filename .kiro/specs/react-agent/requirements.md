# Requirements Document

## Introduction

Feature **react-agent** mở rộng LifeMate Agent (Zalo AI Challenge 2026) theo hai pha:

**Pha 1** cải thiện baseline hiện tại bằng cách làm phong phú system prompt (hướng dẫn read-before-write, few-shot CoT) và bổ sung các pattern thời gian tiếng Việt còn thiếu trong `time_utils.py` (rưỡi, giờ sáng/chiều/tối, nửa tiếng). Mục tiêu hạ tỉ lệ 61,7% samples trả `tool_calls` rỗng.

**Pha 2** triển khai cơ chế **ReAct (Reasoning – Action – Observation)**: mỗi turn Qwen được phép viết scratchpad `<think>…</think>` trước JSON action, reasoning được giữ trong messages context nhưng không bao giờ đưa vào submission hay tool arguments.

Toàn bộ feature phải tương thích ngược hoàn toàn với pipeline hiện tại và không vi phạm ràng buộc cuộc thi.

---

## Glossary

- **Agent**: Hệ thống LifeMate Agent tích hợp ASR + LLM + ToolEnv loop — đã tồn tại.
- **AgentLoop**: Vòng lặp agent hiện tại trong `src/inference/run.py` — đã tồn tại.
- **ReactAgentLoop**: Vòng lặp agent mới theo cơ chế ReAct, kế thừa toàn bộ stop conditions của `AgentLoop`.
- **Planner**: Module LLM Qwen3.5-4B local — đã tồn tại.
- **ThoughtParser**: Module mới tách phần `<think>…</think>` khỏi raw output của Planner.
- **Thinking_Block**: Đoạn text nằm trong cặp thẻ `<think>…</think>` ở đầu output Planner, chỉ tồn tại trong messages context.
- **JSON_Intent**: Phần JSON bare object sau Thinking_Block, dùng để xác định action và tool arguments.
- **Scratchpad**: Tên thay thế cho Thinking_Block, chứa reasoning của Planner giữa các turns.
- **Schema_Validator**: Module kiểm tra JSON output của Planner và arguments trước khi gọi `env.call` — đã tồn tại.
- **ToolEnv**: Môi trường thực thi tool của `zaic_tools`, tạo đúng 1 lần/mẫu — đã tồn tại.
- **Context_Builder**: Module tạo conversation context — đã tồn tại.
- **Time_Utils**: Module `src/common/time_utils.py` xử lý biểu thức thời gian tiếng Việt — đã tồn tại, cần mở rộng.
- **Config**: Module `src/common/config.py` cấu hình tập trung — đã tồn tại, cần mở rộng.
- **Baseline_Mode**: Chế độ chạy với `ENABLE_REACT=False` — giống hệt pipeline hiện tại.
- **ReAct_Mode**: Chế độ chạy với `ENABLE_REACT=True` — dùng `ReactAgentLoop`.
- **ENABLE_REACT**: Flag boolean trong Config, mặc định `False`.
- **MAX_THINKING_TOKENS**: Giới hạn token tối đa cho Thinking_Block, mặc định `256`.
- **Validation_Split**: Tập con cố định tách từ `train` để đánh giá nội bộ — đã tồn tại.
- **Read_Tool**: Tool có tác dụng đọc/tra cứu dữ liệu (không thay đổi state).
- **Write_Tool**: Tool có tác dụng tạo/sửa/xóa dữ liệu (thay đổi state).
- **Meta_Tool**: Tool điều khiển luồng (`sys.ask_missing_info`).
- **Stop_Reason**: Lý do kết thúc vòng lặp: `done`, `max_tool_calls`, `max_agent_turns`, `hard_deadline`, `soft_deadline`, `waiting_for_user`, `duplicate_call`, `parse_error`, v.v.
- **empty_tool_calls_rate**: Tỉ lệ mẫu trong Validation_Split có `tool_calls = []` sau khi pipeline chạy xong.
- **Submission_File**: File `submission.jsonl` UTF-8 JSON Lines — đã tồn tại, format không thay đổi.

---

## Requirements

### Requirement 1: Cải thiện system prompt — hướng dẫn read-before-write

**User Story:** Là một kỹ sư ML, tôi muốn system prompt cung cấp hướng dẫn rõ ràng về thứ tự gọi tool để Planner không trả `done` khi chưa thử read tool lấy thông tin cần thiết.

#### Acceptance Criteria

1. THE Agent SHALL cập nhật `SYSTEM_PROMPT_TEMPLATE` trong `src/agent/prompts.py` để thêm phần hướng dẫn phân loại tool: **Read_Tool** (tra cứu, không thay đổi state), **Write_Tool** (tạo/sửa/xóa state), **Meta_Tool** (`sys.ask_missing_info`).
2. THE Agent SHALL thêm nguyên tắc bắt buộc trong prompt: WHEN cần ID (contact, event, device…) để thực hiện Write_Tool, THE Planner SHALL gọi Read_Tool tương ứng trước để lấy ID, không tự tạo ID.
3. THE Agent SHALL thêm hướng dẫn explicit trong prompt: IF Planner chưa thử gọi Read_Tool để lấy thông tin còn thiếu, THEN THE Planner SHALL không trả `action=done`.
4. THE Agent SHALL thêm tối thiểu 2 few-shot examples dạng CoT ngắn trong prompt minh họa multi-step reasoning (ví dụ: đọc contacts → gửi SMS; đọc calendar → xóa event).
5. THE Agent SHALL đảm bảo system prompt sau khi cải thiện vẫn fit trong token budget 16.384 token tính bằng hàm `count_tokens_approx` hiện có.
6. WHEN `ENABLE_REACT=False`, THE Agent SHALL sử dụng prompt Baseline_Mode đã cải thiện này, không dùng prompt ReAct.

---

### Requirement 2: Mở rộng time_utils — patterns thời gian tiếng Việt

**User Story:** Là một kỹ sư ML, tôi muốn `time_utils.py` nhận dạng thêm các cách diễn đạt thời gian phổ biến trong tiếng Việt để Schema_Validator normalize đúng arguments trước khi gọi `env.call`.

#### Acceptance Criteria

1. WHEN biểu thức thời gian có dạng `N rưỡi` (ví dụ `5 rưỡi`, `7 rưỡi tối`), THE Time_Utils SHALL chuyển thành ISO-8601 với phút là `30`, giờ theo ngữ cảnh buổi sáng/chiều/tối nếu có thêm từ buổi.
2. WHEN biểu thức thời gian có dạng `[số] giờ [sáng|trưa|chiều|tối]` (ví dụ `chín giờ sáng`, `ba giờ chiều`, `tám giờ tối`), THE Time_Utils SHALL chuyển thành ISO-8601 với giờ đúng theo buổi: sáng 0–11h, trưa 12h, chiều 13–17h, tối 18–23h.
3. WHEN biểu thức thời gian là `nửa tiếng nữa` hoặc `nửa tiếng`, THE Time_Utils SHALL chuyển thành ISO-8601 bằng cách cộng thêm 30 phút vào `current_time`.
4. THE Time_Utils SHALL không sửa chuỗi chứa số điện thoại (7–15 chữ số liên tiếp) hay số tiền (có đơn vị đồng/k/tr/triệu) kể cả khi chuỗi trùng pattern thời gian.
5. WHEN biểu thức không khớp bất kỳ pattern nào đã biết, THE Time_Utils SHALL trả về `None` và giữ nguyên giá trị gốc, không sửa.
6. THE Time_Utils SHALL xử lý các pattern mới bằng cùng `current_time` và `timezone` của sample, không dùng giờ hệ thống.
7. WHEN cùng biểu thức được gọi hai lần với cùng `current_time` và `timezone`, THE Time_Utils SHALL trả về kết quả giống hệt nhau (deterministic).

---

### Requirement 3: ThoughtParser — tách reasoning khỏi JSON intent

**User Story:** Là một kỹ sư ML, tôi muốn có ThoughtParser tách phần `<think>…</think>` khỏi raw output của Planner để Schema_Validator chỉ nhận JSON thuần, tránh parse error.

#### Acceptance Criteria

1. THE ThoughtParser SHALL tách Thinking_Block (`<think>…</think>`) ở đầu raw output của Planner, trả về tuple `(thinking_text, json_text)`.
2. WHEN raw output không chứa thẻ `<think>`, THE ThoughtParser SHALL trả `thinking_text = ""` và `json_text` là toàn bộ raw output (backward compatible).
3. WHEN raw output chứa nhiều cặp `<think>…</think>`, THE ThoughtParser SHALL chỉ tách cặp đầu tiên, phần còn lại đưa vào `json_text`.
4. WHEN Thinking_Block vượt quá `MAX_THINKING_TOKENS * 4` ký tự (heuristic ước lượng tokens), THE ThoughtParser SHALL cắt bớt thinking text và ghi log cảnh báo, không crash.
5. THE ThoughtParser SHALL không sửa hay xử lý nội dung bên trong Thinking_Block — chỉ tách, không parse.
6. THE ThoughtParser SHALL không đưa bất kỳ nội dung nào từ Thinking_Block vào `json_text` trả về.

---

### Requirement 4: Cấu hình ReAct trong Config

**User Story:** Là một kỹ sư ML, tôi muốn thêm các flag cấu hình cho ReAct vào `Config` để có thể bật/tắt feature mà không cần thay đổi code logic.

#### Acceptance Criteria

1. THE Config SHALL thêm field `ENABLE_REACT: bool = False` vào `src/common/config.py`, mặc định `False`.
2. THE Config SHALL thêm field `MAX_THINKING_TOKENS: int = 256` vào `src/common/config.py`, giới hạn số token cho Thinking_Block.
3. WHEN `ENABLE_REACT=False`, THE Agent SHALL chạy `AgentLoop` hiện tại không thay đổi, tạo ra output giống hệt pipeline gốc.
4. WHEN `ENABLE_REACT=True`, THE Agent SHALL chạy `ReactAgentLoop` thay cho `AgentLoop`.
5. THE Config SHALL không cho phép `MAX_THINKING_TOKENS` nhận giá trị âm; IF giá trị âm được cung cấp, THEN THE Config SHALL raise `ValueError`.

---

### Requirement 5: ReactAgentLoop — vòng lặp ReAct

**User Story:** Là một kỹ sư ML, tôi muốn `ReactAgentLoop` thực hiện chu trình Reason–Act–Observe để Planner có cơ hội reasoning trước mỗi action, từ đó giảm tỉ lệ bỏ qua read tool.

#### Acceptance Criteria

1. THE ReactAgentLoop SHALL thực hiện chu trình: **Reason** (Planner sinh Thinking_Block + JSON_Intent) → **Act** (Schema_Validator parse và validate JSON_Intent) → **Observe** (tool result hoặc error message) cho mỗi turn.
2. WHEN Planner trả raw output trong ReAct_Mode, THE ReactAgentLoop SHALL dùng ThoughtParser để tách Thinking_Block và JSON_Intent trước khi chuyển cho Schema_Validator.
3. THE ReactAgentLoop SHALL thêm Thinking_Block vào messages context dưới dạng nội dung của assistant turn, để Planner có thể tham chiếu trong các turn sau.
4. THE ReactAgentLoop SHALL áp dụng tất cả stop conditions của AgentLoop hiện tại: `MAX_TOOL_CALLS`, `MAX_AGENT_TURNS`, `HARD_DEADLINE_SEC`, `SOFT_DEADLINE_SEC`, `MAX_SAME_CALL_REPEAT`, `MAX_NOOP_FAILURES`, `action=done`, `waiting_for_user=true`.
5. WHEN `env.call` trả `ok=false`, THE ReactAgentLoop SHALL dừng vòng lặp, giữ nguyên hành vi hiện tại.
6. THE ReactAgentLoop SHALL sử dụng cùng `Schema_Validator`, `Context_Builder`, `ToolEnvAdapter` và `Result_Builder` như AgentLoop hiện tại.
7. THE ReactAgentLoop SHALL ghi log `stop_reason`, `agent_turns`, `tool_calls_count`, `parse_retries`, `schema_errors` vào `AgentRunLog` theo cùng format hiện tại.

---

### Requirement 6: System prompt ReAct

**User Story:** Là một kỹ sư ML, tôi muốn có system prompt riêng cho ReAct_Mode hướng dẫn Planner cách viết `<think>…</think>` đúng format để ThoughtParser tách được ổn định.

#### Acceptance Criteria

1. THE Agent SHALL thêm `REACT_SYSTEM_PROMPT_TEMPLATE` vào `src/agent/prompts.py` cho ReAct_Mode, tách biệt với `SYSTEM_PROMPT_TEMPLATE` của Baseline_Mode.
2. THE `REACT_SYSTEM_PROMPT_TEMPLATE` SHALL chứa hướng dẫn: Planner PHẢI viết `<think>phân tích yêu cầu, xác định tool cần gọi, kiểm tra ID có sẵn không</think>` trước JSON action.
3. THE `REACT_SYSTEM_PROMPT_TEMPLATE` SHALL chứa hướng dẫn rõ ràng: nội dung trong `<think>` không xuất hiện trong `arguments` của bất kỳ tool call nào.
4. THE `REACT_SYSTEM_PROMPT_TEMPLATE` SHALL vẫn giữ hướng dẫn read-before-write và few-shot examples từ Requirement 1.
5. THE Agent SHALL chọn đúng template theo `ENABLE_REACT` khi gọi hàm build prompt, không dùng nhầm template.

---

### Requirement 7: Tích hợp infer() và backward compatibility

**User Story:** Là một kỹ sư ML, tôi muốn `infer()` tự động chọn AgentLoop hoặc ReactAgentLoop theo Config để pipeline hoạt động đúng ở cả hai mode mà không cần thay đổi calling code.

#### Acceptance Criteria

1. WHEN `cfg.ENABLE_REACT=False`, THE `infer()` function SHALL chạy `AgentLoop` và tạo ra output giống hệt pipeline baseline hiện tại — bao gồm cùng `tool_calls` và `state_hash` cho cùng sample, seed và config.
2. WHEN `cfg.ENABLE_REACT=True`, THE `infer()` function SHALL chạy `ReactAgentLoop` thay thế.
3. THE `infer()` function SHALL không thay đổi interface: vẫn nhận `(item, cfg, asr, planner)` và trả `dict` theo format submission hiện tại.
4. THE Submission_File format SHALL không thay đổi: mỗi dòng vẫn là `{"id": ..., "tool_calls": [...], "state_hash": "..."}`, không có field `thinking` hay field bổ sung.
5. THE Agent SHALL không sửa bất kỳ file nào trong `zaic_tools/` hoặc `*_environment/` khi triển khai feature này.
6. THE Agent SHALL không gọi API ngoài hay cloud endpoint trong quá trình inference ở cả hai mode.

---

### Requirement 8: Benchmark so sánh baseline và ReAct

**User Story:** Là một kỹ sư ML, tôi muốn có script benchmark chạy cả hai mode trên Validation_Split để đo lường cải thiện một cách khách quan trước khi quyết định bật ReAct cho submission.

#### Acceptance Criteria

1. THE Agent SHALL cung cấp script `scripts/compare_baseline_react.py` chạy pipeline ở cả Baseline_Mode và ReAct_Mode trên Validation_Split với cùng seed và config.
2. THE script SHALL đo và so sánh các chỉ số: `tool_call_f1`, `state_match_rate`, `empty_tool_calls_rate`, latency p50/p95 cho cả hai mode.
3. THE script SHALL lọc và báo cáo riêng chỉ số cho tập **multi-step samples** (những mẫu có `len(label.tool_calls) >= 2`).
4. THE script SHALL ghi kết quả ra file JSON với cấu trúc `{"baseline": {...metrics...}, "react": {...metrics...}, "diff": {...delta...}}`.
5. WHEN chạy lại với cùng config và seed, THE script SHALL tạo ra file kết quả có nội dung giống hệt nhau (reproducible).
6. THE script SHALL không sử dụng bất kỳ dữ liệu nào từ `public_test` hoặc `private_test` trong quá trình benchmark.

---

### Requirement 9: Determinism trong ReAct_Mode

**User Story:** Là một kỹ sư ML, tôi muốn đảm bảo ReAct_Mode vẫn deterministic để kết quả có thể tái lập và so sánh công bằng.

#### Acceptance Criteria

1. WHEN ReactAgentLoop chạy hai lần trên cùng sample với cùng config và seed, THE ReactAgentLoop SHALL tạo ra cùng `tool_calls` và `state_hash` trong submission.
2. THE Agent SHALL include Thinking_Block vào messages context theo thứ tự cố định để đảm bảo input của Qwen ở mỗi turn là deterministic.
3. WHEN Thinking_Block bị cắt bởi `MAX_THINKING_TOKENS`, THE ThoughtParser SHALL cắt tại cùng vị trí qua các lần chạy với cùng input.
4. THE Agent SHALL không dùng system time, random seed ngoài `cfg.seed` hay nguồn entropy khác trong ReactAgentLoop.

---

### Requirement 10: Kiểm thử các component mới

**User Story:** Là một kỹ sư ML, tôi muốn có test suite đủ để kiểm tra ThoughtParser, time_utils mở rộng và ReactAgentLoop trước khi tích hợp vào pipeline chính.

#### Acceptance Criteria

1. THE Agent SHALL cung cấp `tests/test_thought_parser.py` với unit tests kiểm tra: tách đúng Thinking_Block + JSON_Intent, trường hợp không có `<think>`, nhiều cặp `<think>`, cắt khi vượt `MAX_THINKING_TOKENS`.
2. THE Agent SHALL cung cấp `tests/test_time_utils.py` với test cases cho tất cả pattern mới: `N rưỡi`, `[N] giờ [sáng|trưa|chiều|tối]`, `nửa tiếng nữa`; và kiểm tra không sửa nhầm số điện thoại, số tiền.
3. THE Agent SHALL cung cấp `tests/test_react_loop.py` với mock Planner kiểm tra: stop conditions, thinking block được giữ trong context, JSON_Intent được parse đúng, fallback khi ThoughtParser không tìm được JSON.
4. WHEN tất cả tests chạy với lệnh `pytest tests/ -v --timeout=60`, THE Agent SHALL không có test nào fail do feature react-agent.
5. THE Agent SHALL không sửa `zaic_tools/` hay `*_environment/**` trong bất kỳ test nào.
