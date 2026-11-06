# Requirements Document

## Introduction

LifeMate Agent là hệ thống AI agent offline cho cuộc thi Zalo AI Challenge 2026. Hệ thống nhận audio tiếng Việt từ người dùng, chuyển thành transcript qua mô hình ASR Gipformer 68M, sau đó dùng Qwen3.5-4B làm bộ lập kế hoạch để tạo ra chuỗi tool calls hợp lệ, thực thi qua `zaic_tools.ToolEnv`, và xuất kết quả dưới dạng `tool_calls` + `state_hash` theo định dạng nộp bài của BTC.

Toàn bộ inference chạy hoàn toàn offline, deterministic, trong ngưỡng 30 giây mỗi mẫu. Hệ thống tuân thủ nghiêm ngặt ToolEnv contract và không đọc state trực tiếp từ file.

## Glossary

- **Agent**: Hệ thống LifeMate Agent tích hợp ASR + LLM + ToolEnv loop.
- **ASR_Module**: Module chuyển đổi audio WAV tiếng Việt thành text, dùng Gipformer 68M ONNX local.
- **Planner**: Module LLM Qwen3.5-4B local, nhận messages + tool schemas, trả về JSON intent duy nhất.
- **ToolEnv**: Môi trường thực thi tool của `zaic_tools`, tạo đúng 1 lần/mẫu. Không được sửa.
- **Schema_Validator**: Module kiểm tra JSON output của Planner và arguments trước khi gọi `env.call`.
- **Context_Builder**: Module tạo conversation context từ thời gian, profile, installed apps, history và transcript.
- **Result_Builder**: Module thu thập `env.get_tool_calls()` và `env.get_state_hash()` và xuất dòng JSONL.
- **Scorer**: Module đánh giá nội bộ trên validation split, không dùng public/private để tuning.
- **Sample**: Một mẫu trong dataset, có `id`, `audio`, `context`, `history` và (trong train) `label`.
- **Split**: Một trong ba tập dữ liệu: `train`, `public_test`, `private_test`.
- **Tool_Call**: Một lệnh gọi tool dưới dạng `{"name": "<app>.<tool>", "arguments": {...}}`.
- **State_Hash**: Chuỗi hex 64 ký tự SHA-256 đại diện cho state app hiện tại, luôn lấy từ `env.get_state_hash()`.
- **Validation_Split**: Tập con cố định tách từ `train`, dùng để đánh giá nội bộ; không trùng với public/private test.
- **Transcript**: Kết quả ASR của một lượt audio, dạng text thuần.
- **Gold_Transcript**: Transcript chuẩn từ trường `audio_text` trong train, dùng cho baseline.
- **Submission_File**: File `submission.jsonl` UTF-8 JSON Lines, một dòng/mẫu.
- **SOFT_DEADLINE**: Ngưỡng thời gian 25 giây — không bắt đầu nhánh kế hoạch mới.
- **HARD_DEADLINE**: Ngưỡng thời gian 29 giây — dừng trước bất kỳ LLM/tool call nào.

---

## Requirements

### Requirement 1: Cấu trúc dự án và cấu hình tập trung

**User Story:** Là một kỹ sư ML, tôi muốn có cấu trúc thư mục rõ ràng và file cấu hình tập trung để tất cả module trong hệ thống có thể khởi tạo đúng paths, seeds và timeouts mà không cần hardcode.

#### Acceptance Criteria

1. THE Agent SHALL tổ chức source code theo cấu trúc thư mục: `src/asr/`, `src/agent/`, `src/inference/`, `src/common/`, `scripts/`, `evaluation/`, `models/`, `tests/`, `result/`.
2. THE Agent SHALL cung cấp file `src/common/config.py` chứa tất cả các tham số cấu hình: split, root path, model paths, seed, timezone, device, dtype, `MAX_TOOL_CALLS=8`, `MAX_AGENT_TURNS=8`, `MAX_PARSE_RETRIES=2`, `SOFT_DEADLINE_SEC=25.0`, `HARD_DEADLINE_SEC=29.0`, `MAX_SAME_CALL_REPEAT=2`, `MAX_NOOP_FAILURES=2`.
3. THE Agent SHALL khóa tất cả dependency vào file `requirements.lock` với version cố định, không dùng open ranges.
4. WHEN Agent được khởi động với cùng config, THE Agent SHALL tạo ra output giống hệt nhau qua nhiều lần chạy (deterministic).
5. THE Agent SHALL không hardcode paths model, split hoặc root directory trong bất kỳ module nào ngoài `config.py`.

---

### Requirement 2: Tải và xử lý dữ liệu dataset

**User Story:** Là một kỹ sư ML, tôi muốn có dataset loader đọc JSONL chính xác để có thể xử lý từng mẫu với đúng ID, split và field, phân biệt rõ train/validation/public test.

#### Acceptance Criteria

1. WHEN một file `<split>.jsonl` được cung cấp, THE Agent SHALL đọc từng dòng thành dict Python và giữ nguyên field `id`, `audio`, `context`, `history`.
2. WHEN split là `train`, THE Agent SHALL đọc thêm field `audio_text` và `label` (nếu có).
3. THE Agent SHALL phân biệt ba split `train`, `public_test`, `private_test` và load `zaic_tools` từ đúng thư mục của split đó.
4. THE Agent SHALL tạo và duy trì một Validation_Split cố định từ `train`, sử dụng fixed seed để đảm bảo các lần chạy tạo ra cùng một tập.
5. IF một dòng trong file JSONL không parse được, THEN THE Agent SHALL ghi lỗi vào log và bỏ qua dòng đó mà không dừng toàn bộ quá trình.
6. THE Agent SHALL không sử dụng field `audio_text`, `label`, transcript, tool trace, state, output hoặc metric của `public_test` hoặc `private_test` để điều chỉnh bất kỳ tham số nào của hệ thống.

---

### Requirement 3: Tiền xử lý audio

**User Story:** Là một kỹ sư ML, tôi muốn audio được chuẩn hóa đúng định dạng trước khi đưa vào ASR để tránh lỗi và đảm bảo chất lượng transcript.

#### Acceptance Criteria

1. WHEN một file audio được cung cấp, THE ASR_Module SHALL chuyển đổi về định dạng WAV, mono, 16 kHz trước khi chạy ASR.
2. WHEN file audio có nhiều channel, THE ASR_Module SHALL downmix về mono bằng cách lấy trung bình các channel.
3. WHEN thời lượng audio vượt quá giới hạn cấu hình, THE ASR_Module SHALL cắt audio tại giới hạn và ghi cảnh báo vào log.
4. IF file audio không tồn tại hoặc không đọc được, THEN THE ASR_Module SHALL ghi lỗi vào log và trả về chuỗi transcript rỗng, không làm crash toàn bộ quá trình.
5. THE ASR_Module SHALL xử lý audio mà không ghi dữ liệu audio đã xử lý ra file tạm bên ngoài bộ nhớ.

---

### Requirement 4: Nhận dạng giọng nói (ASR) với Gipformer

**User Story:** Là một kỹ sư ML, tôi muốn tích hợp Gipformer 68M ONNX local để chuyển audio tiếng Việt thành transcript chính xác, phục vụ bộ lập kế hoạch.

#### Acceptance Criteria

1. THE ASR_Module SHALL tải model Gipformer từ local path (`models/gipformer1.5-68M-rnnt/`) và không gọi bất kỳ API hay endpoint nào bên ngoài.
2. WHEN model được tải lần đầu, THE ASR_Module SHALL thực hiện warm-up inference trên một audio giả để sẵn sàng trước khi xử lý mẫu thực.
3. THE ASR_Module SHALL ưu tiên sử dụng ONNX Runtime với quantized INT8, với CPU fallback khi GPU không khả dụng.
4. WHEN một audio được cung cấp, THE ASR_Module SHALL trả về transcript dạng text thuần tiếng Việt đã được normalize (chuẩn hóa số, ngày giờ, ký tự đặc biệt) trong giới hạn thời gian cấu hình.
5. THE ASR_Module SHALL tạo ra transcript giống hệt nhau cho cùng một audio input qua nhiều lần chạy (deterministic).
6. THE ASR_Module SHALL ghi log benchmark CER/WER, lỗi nhận dạng tên riêng, số tiền, ngày giờ khi chạy trên `train` split mà không sử dụng kết quả đó để điều chỉnh model.

---

### Requirement 5: Xây dựng transcript history

**User Story:** Là một kỹ sư ML, tôi muốn có module tổng hợp transcript cho lượt hiện tại và history để cung cấp đủ ngữ cảnh cho bộ lập kế hoạch.

#### Acceptance Criteria

1. WHEN một Sample được xử lý, THE ASR_Module SHALL luôn chạy ASR trên `item["audio"]` (lượt user cuối) để tạo transcript hiện tại.
2. WHEN split là `train` và trường `audio_text` có mặt, THE Agent SHALL sử dụng `audio_text` làm Gold_Transcript trong chế độ baseline, không chạy ASR lại.
3. WHEN history chứa các lượt `user` có trường `audio`, THE ASR_Module SHALL chỉ ASR các lượt đó khi nội dung cần thiết để giải quyết tham chiếu trong yêu cầu hiện tại.
4. THE Agent SHALL không replay `history[].tool_calls` vì các thao tác đó đã được áp dụng sẵn trong state.
5. IF history không cần thiết để hiểu yêu cầu hiện tại, THEN THE Agent SHALL bỏ qua ASR history để tiết kiệm thời gian xử lý.

---

### Requirement 6: Xây dựng context cho Planner

**User Story:** Là một kỹ sư ML, tôi muốn có Context_Builder tạo ra conversation context đầy đủ và đúng định dạng để Qwen3.5-4B hiểu ngữ cảnh và tạo tool call chính xác.

#### Acceptance Criteria

1. WHEN một Sample được xử lý, THE Context_Builder SHALL đưa vào context: `current_time`, `timezone`, location, `user_profile`, danh sách installed apps với tool schemas, history assistant text/tool_calls/tool_results, và transcript lượt hiện tại.
2. THE Context_Builder SHALL chỉ đưa tool schemas của các app có trong `context.installed_apps` vào prompt, không đưa toàn bộ catalog.
3. THE Context_Builder SHALL rút gọn tool schema, chỉ giữ `description`, `required`, `enum`, `type`, `x-ref`, `x-one-of`, `x-match` cần thiết.
4. THE Context_Builder SHALL cắt context để tổng input + output không vượt quá 16.384 token theo giới hạn của cuộc thi.
5. THE Context_Builder SHALL chuyển đổi biểu thức thời gian tương đối tiếng Việt ("mai", "tối nay", "sau 2 tiếng") sang ISO-8601 sử dụng `current_time` và `timezone` của sample trước khi đưa vào prompt.

---

### Requirement 7: Bộ lập kế hoạch Qwen (Planner)

**User Story:** Là một kỹ sư ML, tôi muốn tích hợp Qwen3.5-4B local để tạo ra JSON intent chính xác cho từng bước trong agent loop.

#### Acceptance Criteria

1. THE Planner SHALL tải model Qwen3.5-4B từ local path (`models/Qwen3.5-4B/`) với revision `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` và không gọi bất kỳ API hay cloud endpoint nào.
2. WHEN được gọi, THE Planner SHALL tạo ra đúng một JSON object dạng `{"action": "call|ask_missing_info|done", "tool": "<app>.<tool>", "arguments": {}, "reason": "..."}`, không bọc trong Markdown code block.
3. THE Planner SHALL chạy với `enable_thinking=False` và greedy/deterministic decoding để đảm bảo output tái lập.
4. THE Planner SHALL không vượt quá tổng `4.659.865.088` parameters (Qwen3.5-4B rev 851bf6e), nằm trong giới hạn `< 5B` của cuộc thi.
5. THE Planner SHALL không tự tạo ID; khi cần ID (contact, event, device...) THE Planner SHALL sử dụng read tool để tra cứu trước.
6. THE Planner SHALL không thực hiện write call khi thiếu tham số bắt buộc mà không thể suy ra từ context.
7. WHEN yêu cầu nằm ngoài phạm vi installed apps, THE Planner SHALL trả `{"action": "done"}` mà không tạo tool call.
8. WHEN tham số bắt buộc không thể suy ra từ context hoặc tool results, THE Planner SHALL trả `{"action": "ask_missing_info"}`.

---

### Requirement 8: Phân tích và kiểm tra JSON/schema

**User Story:** Là một kỹ sư ML, tôi muốn có Schema_Validator phân tích output của Planner và kiểm tra schema trước khi gọi ToolEnv để giảm tỉ lệ rejected calls.

#### Acceptance Criteria

1. WHEN Planner trả về output, THE Schema_Validator SHALL kiểm tra output có phải JSON hợp lệ; nếu không, THE Schema_Validator SHALL retry tối đa `MAX_PARSE_RETRIES` lần với prompt sửa lỗi.
2. THE Schema_Validator SHALL gọi `env.validate(name, arguments)` để kiểm tra schema trước khi gọi `env.call`; nếu `env.validate` trả `ok=false`, THE Schema_Validator SHALL không gọi `env.call` mà chuyển lỗi lại cho Planner.
3. THE Schema_Validator SHALL phân loại lỗi thành hai loại: `parse_error` (JSON không hợp lệ) và `schema_error` (tool không tồn tại, thiếu/sai tham số, sai kiểu dữ liệu).
4. THE Schema_Validator SHALL normalize arguments: chuyển datetime sang ISO-8601, giữ nguyên nội dung fuzzy text ở dạng tự nhiên, không sửa số tiền, số điện thoại hoặc ngày giờ do ASR tạo ra.
5. WHEN `env.validate` trả `ok=false`, THE Schema_Validator SHALL không gọi `env.call` để tránh tạo rejected call không cần thiết trong log.

---

### Requirement 9: Vòng lặp agent có giới hạn

**User Story:** Là một kỹ sư ML, tôi muốn agent loop có giới hạn rõ ràng về số turns, tool calls và thời gian để đảm bảo mỗi sample hoàn thành trong 30 giây và không bị stuck trong vòng lặp vô tận.

#### Acceptance Criteria

1. THE Agent SHALL dừng vòng lặp khi đạt bất kỳ điều kiện nào: tổng tool calls đạt `MAX_TOOL_CALLS=8`, tổng agent turns đạt `MAX_AGENT_TURNS=8`, elapsed time đạt `HARD_DEADLINE_SEC=29.0`, hoặc Planner trả `action=done`.
2. WHEN elapsed time đạt `SOFT_DEADLINE_SEC=25.0`, THE Agent SHALL không bắt đầu nhánh kế hoạch mới; xuất kết quả từ calls đã thực hiện.
3. WHEN elapsed time đạt `HARD_DEADLINE_SEC=29.0`, THE Agent SHALL dừng trước LLM/tool call tiếp theo và luôn xuất ít nhất một dòng submission.
4. WHEN cùng một `(name, arguments)` xuất hiện `MAX_SAME_CALL_REPEAT=2` lần, THE Agent SHALL dừng vòng lặp để tránh duplicate calls.
5. WHEN `env.call` trả `ok=true, done=false` liên tiếp `MAX_NOOP_FAILURES=2` lần, THE Agent SHALL dừng vòng lặp.
6. WHEN `env.call` trả `waiting_for_user=true`, THE Agent SHALL dừng ngay và không gọi thêm tool nào.
7. WHEN `env.call` trả `ok=false`, THE Agent SHALL giữ nguyên call trong log, không retry y hệt call đó, và mặc định dừng vòng lặp.
8. THE Agent SHALL đo thời gian bằng `time.monotonic()` theo từng sample, không dùng wall clock.
9. THE Agent SHALL ghi log các counter `agent_turns`, `tool_calls`, `parse_retries`, `schema_errors`, `noop_failures`, `elapsed_ms` vào log runtime riêng, không đưa vào `submission.jsonl`.

---

### Requirement 10: Adapter ToolEnv

**User Story:** Là một kỹ sư ML, tôi muốn có ToolEnv adapter đảm bảo mọi tương tác với `zaic_tools` đều đúng contract, không vi phạm bất kỳ ràng buộc nào của cuộc thi.

#### Acceptance Criteria

1. THE Agent SHALL tạo đúng một `ToolEnv(split, item["id"], root=root)` cho mỗi sample và không tạo lại để reset state.
2. THE Agent SHALL chỉ gọi các tool có trong `context.installed_apps` của sample đó, cộng thêm `sys.ask_missing_info`.
3. THE Agent SHALL không đọc, copy hoặc parse bất kỳ file `*_environment/**/state.json` nào trực tiếp.
4. THE Agent SHALL không replay `history[].tool_calls` vì các thao tác đó đã được áp dụng sẵn trong state trước khi sample hiện tại bắt đầu.
5. THE Agent SHALL không tự tính State_Hash; State_Hash luôn lấy từ `env.get_state_hash()`.
6. WHEN `env.call` trả về kết quả, THE Agent SHALL đưa kết quả dưới dạng JSON giới hạn kích thước vào observation cho Planner, không đưa toàn bộ state hoặc log nội bộ vào prompt.

---

### Requirement 11: Xuất kết quả submission

**User Story:** Là một kỹ sư ML, tôi muốn Result_Builder tạo ra file `submission.jsonl` đúng định dạng BTC yêu cầu, với đủ một dòng cho mỗi mẫu, không bị thiếu hoặc sai format.

#### Acceptance Criteria

1. WHEN một Sample được xử lý xong, THE Result_Builder SHALL tạo một dòng JSON: `{"id": item["id"], "tool_calls": env.get_tool_calls(), "state_hash": env.get_state_hash()}`.
2. THE Result_Builder SHALL ghi output ra file `submission.jsonl` theo encoding UTF-8, đúng một dòng mỗi mẫu, theo thứ tự tool calls đã thực thi.
3. THE Result_Builder SHALL đảm bảo mỗi mẫu trong split có đúng một dòng trong submission, kể cả khi không có tool call nào (`tool_calls: []`).
4. IF quá trình xử lý một sample bị lỗi không phục hồi được, THEN THE Result_Builder SHALL ghi dòng fallback `{"id": item["id"], "tool_calls": [], "state_hash": <hash hiện tại>}` và ghi lỗi vào log.
5. THE Result_Builder SHALL không ghi thông tin debug, counter, transcript, state hoặc tool results vào `submission.jsonl`.

---

### Requirement 12: Đánh giá nội bộ (Scorer)

**User Story:** Là một kỹ sư ML, tôi muốn có Scorer nội bộ đo chất lượng agent trên Validation_Split để đánh giá cải tiến mà không cần nộp bài hoặc dùng public test.

#### Acceptance Criteria

1. THE Scorer SHALL so sánh `tool_calls` dự đoán với `label.tool_calls` và tính precision, recall, F1 ở cấp độ từng tool call.
2. THE Scorer SHALL so sánh `state_hash` dự đoán với `label.final_state` đã hash và tính state-match rate.
3. THE Scorer SHALL đo và báo cáo tỉ lệ `schema_error`, tỉ lệ noop failures, số lượng `parse_retries`, p50/p95/p99/max latency trên Validation_Split.
4. THE Scorer SHALL chạy trên Validation_Split tách từ `train` và không sử dụng bất kỳ dữ liệu nào từ `public_test` hoặc `private_test`.
5. WHEN chạy với cùng config và seed, THE Scorer SHALL tạo ra các chỉ số giống hệt nhau qua nhiều lần chạy (reproducibility).
6. THE Scorer SHALL báo cáo riêng kết quả cho chế độ Gold_Transcript baseline và chế độ Full-ASR baseline.

---

### Requirement 13: Pipeline end-to-end

**User Story:** Là một kỹ sư ML, tôi muốn có pipeline end-to-end chạy hoàn chỉnh từ audio đến submission để tích hợp và kiểm tra toàn bộ hệ thống cùng nhau.

#### Acceptance Criteria

1. WHEN pipeline end-to-end được chạy trên một split, THE Agent SHALL xử lý từng sample theo thứ tự: tải audio → ASR → xây context → Planner loop → xuất kết quả.
2. THE Agent SHALL xử lý `public_test` chỉ ở chế độ inference/evaluation thuần túy; không sử dụng transcript, tool trace, state, output hoặc metric của public test để thay đổi bất kỳ tham số nào của hệ thống.
3. WHEN pipeline được chạy hai lần liên tiếp với cùng config trên cùng split, THE Agent SHALL tạo ra file `submission.jsonl` giống hệt nhau (deterministic).
4. THE Agent SHALL ghi log benchmark cho mỗi sample: `id`, `elapsed_ms`, `agent_turns`, `tool_calls_count`, `schema_errors`, `noop_failures`, `parse_retries` vào file log riêng.
5. WHEN một sample bị lỗi runtime, THE Agent SHALL ghi lỗi vào log và tiếp tục xử lý sample tiếp theo mà không dừng toàn bộ pipeline.

---

### Requirement 14: Đóng gói Docker offline

**User Story:** Là một kỹ sư ML, tôi muốn đóng gói toàn bộ hệ thống vào Docker image offline để BTC có thể chạy trên private test mà không cần Internet.

#### Acceptance Criteria

1. THE Agent SHALL đóng gói tất cả model weights (Gipformer và Qwen3.5-4B) và code vào Docker image mà không tải thêm bất kỳ asset nào lúc runtime.
2. WHEN Docker container được khởi động với `--network none`, THE Agent SHALL chạy được hoàn toàn không cần kết nối Internet.
3. THE Agent SHALL nhận dataset qua mount point `/data` và ghi output ra `result/submission.jsonl`.
4. WHEN Docker container được chạy ba lần liên tiếp với cùng input, THE Agent SHALL tạo ra output file có checksum giống hệt nhau.
5. THE Agent SHALL chỉ đóng gói model, code và dữ liệu có license hợp lệ (MIT, Apache-2.0 hoặc tương đương), và ghi lại license/NOTICE trong image.
6. THE Agent SHALL không ghi model weights hoặc dữ liệu dataset vào Git repository.

---

### Requirement 15: Kiểm thử regression và tính toàn vẹn

**User Story:** Là một kỹ sư ML, tôi muốn có regression tests để đảm bảo các thay đổi code không phá vỡ contract ToolEnv, format submission hoặc tính deterministic của hệ thống.

#### Acceptance Criteria

1. THE Agent SHALL cung cấp test suite có thể chạy lặp lại để kiểm tra: một ToolEnv/sample, `env.validate` không log, `env.call` log cả rejected call, `get_state_hash()` trả hex 64 ký tự.
2. THE Agent SHALL cung cấp smoke test chạy pipeline đầu cuối trên một mẫu fixture và kiểm tra output đúng format submission.
3. WHEN regression tests được chạy, THE Agent SHALL không sửa bất kỳ file nào trong `zaic_tools/` hoặc `*_environment/`.
4. THE Agent SHALL cung cấp lệnh `python -m zaic_tools --split <split> --root <root> --validate submission.jsonl` để kiểm tra format file submission.
5. WHEN tổng tham số mô hình được đo, THE Agent SHALL xác nhận Qwen3.5-4B < 5B parameters và tổng hệ thống < 6B parameters, ghi lại revision SHA, config.json và kết quả kiểm tra.

---

### Requirement 16: Giới hạn tham số mô hình

**User Story:** Là một kỹ sư ML, tôi muốn đảm bảo tổng số tham số của toàn hệ thống nằm trong giới hạn quy định của cuộc thi để bài nộp không bị loại.

#### Acceptance Criteria

1. THE Agent SHALL sử dụng Qwen3.5-4B revision `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` với tổng `4.659.865.088` parameters, không vượt ngưỡng `< 5B` của cuộc thi.
2. THE Agent SHALL sử dụng Gipformer 68M với upper bound `68.000.000` parameters.
3. THE Agent SHALL đảm bảo tổng nominal parameter count của toàn hệ thống (Qwen + Gipformer) không vượt `6B` parameters.
4. WHEN chuẩn bị nộp bài, THE Agent SHALL chạy `scripts/check_parameters.py` để xác minh parameter count từ file model thực tế (không dùng số hiển thị trên UI), ghi lại revision SHA, dtype, count và ngày kiểm tra vào `worked.md`.

---

### Requirement 17: Tuân thủ ràng buộc cuộc thi

**User Story:** Là một kỹ sư ML, tôi muốn đảm bảo toàn bộ hệ thống tuân thủ nghiêm ngặt các quy định của Zalo AI Challenge 2026 để không bị disqualify.

#### Acceptance Criteria

1. THE Agent SHALL không gọi bất kỳ API ngoài, cloud endpoint hay Hugging Face Inference Provider nào trong quá trình inference.
2. THE Agent SHALL không sử dụng dữ liệu, transcript, tool trace, state, output hoặc metric của `public_test` hoặc `private_test` để train, fine-tune, tạo pseudo-label, chọn model/checkpoint, điều chỉnh prompt, hyperparameter, threshold hoặc normalization.
3. THE Agent SHALL không đọc, copy hoặc parse bất kỳ file `*_environment/**/state.json` nào trực tiếp trong quá trình inference.
4. THE Agent SHALL tạo đúng một `ToolEnv` cho mỗi sample và không tạo lại để "thử lại".
5. THE Agent SHALL không tự tính `state_hash`; State_Hash luôn lấy từ `env.get_state_hash()`.
6. THE Agent SHALL ghi và giữ lại tất cả tool calls trong log, bao gồm cả các calls bị từ chối (`ok=false`), và đưa tất cả vào submission.
7. THE Agent SHALL không sửa bất kỳ file nào trong `zaic_tools/` hoặc `*_environment/` gốc.
