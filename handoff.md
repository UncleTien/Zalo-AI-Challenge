# LifeMate Handoff Protocol

Tài liệu này quy định cách giao việc cho coding agent và cách nhận lại thay đổi
trong dự án LifeMate. `Agent.md` là đặc tả kỹ thuật nguồn; file này chỉ quy định
quy trình phối hợp và tiêu chí bàn giao.

## 1. Nguyên tắc nguồn sự thật

Coding agent phải đọc theo thứ tự:

1. `Agent.md` — kiến trúc, model, ToolEnv contract và giới hạn cuộc thi.
2. `train+public_test/README.md` — format dataset và submission.
3. Source `zaic_tools` của split đang làm — API runtime thực tế.
4. Task block trong handoff này — phạm vi của task hiện tại.
5. `worked.md` — kết quả và các vấn đề từ task trước.

Nếu tài liệu mâu thuẫn, ưu tiên source code/runtime và dataset package; ghi lại
mâu thuẫn trong `worked.md`, không tự âm thầm đổi contract.

## 1A. Micro-task roadmap

Dự án: **LifeMate — offline voice Agent cho Zalo AI Challenge**  
Tech stack chính: Python, Gipformer ASR, Qwen3.5-4B, ONNX/Transformers,
`zaic_tools`/ToolEnv và Docker.

### Foundation và cấu trúc

- [ ] **Task 1: Tạo cấu trúc thư mục runtime** — `src/`, `scripts/`, `tests/`,
  `models/`, `evaluation/`, `result/` và file cấu hình chung.
- [ ] **Task 2: Khóa dependency và deterministic config** — requirements lock,
  seed, timezone, device, dtype và các giới hạn timeout.
- [ ] **Task 3: Tạo smoke test ToolEnv** — một `ToolEnv`/sample, validate/call,
  tool log và state hash đúng contract.
- [ ] **Task 4: Tạo loader dataset** — đọc JSONL theo split, giữ nguyên ID và
  phân biệt train/validation/public test.

### ASR và dữ liệu âm thanh

- [ ] **Task 5: Implement audio preprocessing** — WAV, mono, 16 kHz, duration
  limit và xử lý lỗi file.
- [ ] **Task 6: Tích hợp Gipformer local** — model loading, ONNX/CPU-GPU path,
  warm-up và transcript normalization.
- [ ] **Task 7: Dựng ASR benchmark trên train** — CER/WER, lỗi tên/số/ngày giờ,
  không dùng public/private để tuning.
- [ ] **Task 8: Implement transcript/history builder** — current audio, audio
  history và `audio_text` chỉ trong train baseline.

### Agent, schema và ToolEnv

- [ ] **Task 9: Tạo prompt/context builder** — time, timezone, profile,
  installed apps, history và transcript.
- [ ] **Task 10: Tạo Qwen local planner** — JSON-only output, thinking off,
  revision pin và giới hạn token.
- [ ] **Task 11: Implement JSON/schema parser** — reject malformed output,
  normalize arguments và phân loại lỗi parse/schema.
- [ ] **Task 12: Implement bounded agent loop** — tối đa turns/tool calls,
  timeout, duplicate-call guard và recovery policy.
- [ ] **Task 13: Implement ToolEnv adapter** — chỉ gọi tool được phép, giữ log
  cả rejected call, không replay history tool calls.
- [ ] **Task 14: Implement final result builder** — tool calls theo đúng thứ tự,
  `state_hash` lấy từ Env và JSONL submission.

### Evaluation và tích hợp

- [ ] **Task 15: Dựng validation split cố định từ train** — không rò rỉ dữ liệu
  sang public/private.
- [ ] **Task 16: Viết scorer nội bộ** — state match, schema-error, noop,
  tool-call F1, latency và reproducibility.
- [ ] **Task 17: Chạy end-to-end audio → ASR → Agent → ToolEnv** — trên train
  validation và smoke fixtures.
- [ ] **Task 18: Chạy public test chỉ ở chế độ inference/evaluation** — không
  feedback output/metric vào model, prompt hoặc config.
- [ ] **Task 19: Benchmark hiệu năng** — p50/p95/p99, RAM/VRAM, load time,
  timeout và OOM.

### Đóng gói và bàn giao

- [ ] **Task 20: Tạo Docker image offline** — model assets local, `--network
  none`, dataset mount và output path cố định.
- [ ] **Task 21: Viết regression tests và validation command** — chạy lặp lại,
  kiểm tra checksum và không sửa `zaic_tools`/environment gốc.
- [ ] **Task 22: Handoff release candidate** — cập nhật `worked.md`, ghi known
  issues, command tái lập và bàn giao cho reviewer.

## 2. Vòng đời một task

```text
READY → IN_PROGRESS → READY_FOR_REVIEW → ACCEPTED
                    ↘ BLOCKED
```

- `READY`: task có mục tiêu, phạm vi, acceptance criteria và test command.
- `IN_PROGRESS`: coding agent được phép chỉnh code trong phạm vi đã giao.
- `READY_FOR_REVIEW`: đã chạy test, cập nhật `worked.md`, chưa coi là hoàn tất.
- `ACCEPTED`: người giao việc xác nhận acceptance criteria đạt.
- `BLOCKED`: thiếu input, dependency, quyền truy cập hoặc phát hiện mâu thuẫn
  không thể giải quyết an toàn; phải ghi rõ blocker và bằng chứng.

Không đánh dấu `ACCEPTED` chỉ vì code đã compile. Task phải có bằng chứng test
và kiểm tra tác động đến ToolEnv/submission.

## 3. Template giao việc

Mỗi task gửi cho coding agent nên dùng block sau:

```markdown
## Task: <TASK-ID> — <tên ngắn>

### Objective
<một kết quả có thể kiểm chứng>

### Scope
- <file/module được phép sửa>
- <hành vi cần thêm hoặc sửa>

### Non-scope
- Không sửa <phần không thuộc task>.
- Không thay đổi `zaic_tools` hoặc `*_environment/**/state.json`.

### Inputs
- <file/spec/model/config liên quan>
- <sample ID hoặc fixture nếu có>

### Acceptance criteria
- [ ] <tiêu chí chức năng>
- [ ] <tiêu chí format/API>
- [ ] <tiêu chí latency/determinism nếu có>

### Required checks
```bash
<command 1>
<command 2>
```

### Deliverables
- <file thay đổi>
- <test/report/log>
- <caveat hoặc follow-up nếu có>

### Stop conditions
- Dừng và báo nếu <điều kiện rủi ro hoặc thiếu thông tin>.
```

## 4. Quy tắc coding agent

- Đọc toàn bộ file liên quan trước khi sửa.
- Chỉ sửa trong scope; không refactor lan rộng nếu task không yêu cầu.
- Không đọc trực tiếp hoặc parse `*_environment/**/state.json`.
- Không tạo `ToolEnv` lần hai cho cùng một sample để thử lại.
- Không gọi API/cloud model trong code inference.
- Không ghi model weights, dataset hoặc secret vào Git.
- `public_test` và `private_test` là test-only: không dùng dữ liệu, transcript,
  tool trace, state, output hoặc metric của chúng để train/fine-tune, tạo
  pseudo-label, chọn model/checkpoint, prompt, hyperparameter, threshold hoặc
  normalization. Chỉ được chạy inference/evaluation và kiểm tra format/latency.
- Train, tuning và model selection phải dựa trên train split hoặc validation
  cố định tách từ train; không feedback kết quả public/private vào code/config.
- Không sửa `zaic_tools` để “lách” scoring; nếu phát hiện bug runtime, tạo task
  riêng và ghi bằng chứng.
- Dùng deterministic config, fixed seed và timeout rõ ràng.
- Mọi tool call phải đi qua `env.validate`/`env.call` theo contract trong
  `Agent.md`.
- Không tự tính `state_hash`.
- Không coi `ok=true, done=false` là thành công.
- Không retry y hệt schema-error call sau khi đã gọi `env.call`.
- Nếu thay đổi JSON/schema/prompt, phải thêm test regression tương ứng.

## 5. Quy trình thực hiện task

### Trước khi code

- [ ] Đọc `Agent.md` và phần liên quan trong README.
- [ ] Xác định split, sample/fixture và ToolEnv version.
- [ ] Kiểm tra file đang dirty; không ghi đè thay đổi có sẵn.
- [ ] Viết acceptance criteria và test command.
- [ ] Ước lượng rủi ro: state, schema, latency, model, Docker.

### Trong khi code

- [ ] Cập nhật status task.
- [ ] Chạy test nhỏ sau mỗi thay đổi logic.
- [ ] Giữ log debug ngoài `submission.jsonl`.
- [ ] Không dump toàn bộ state hoặc dữ liệu nhạy cảm vào log.
- [ ] Ghi lại quyết định khác với thiết kế ban đầu.

### Trước khi bàn giao

- [ ] Chạy unit test và integration test trong acceptance criteria.
- [ ] Chạy validator submission nếu task ảnh hưởng tool calls.
- [ ] Kiểm tra deterministic bằng ít nhất hai lần chạy.
- [ ] Đo latency nếu task ảnh hưởng ASR/LLM/agent loop.
- [ ] Cập nhật `worked.md` với files, commands, results và known issues.
- [ ] Ghi rõ phần nào chưa kiểm tra được.
- [ ] Trả về summary ngắn, không chỉ nói “đã xong”.

## 6. Template phản hồi bàn giao

```markdown
## Handoff result: <TASK-ID>

Status: READY_FOR_REVIEW | BLOCKED

### Changed
- `<path>` — <mô tả>

### Verified
- Command: `<command>`
  Result: PASS/FAIL — <tóm tắt>
- Metrics: <latency, error rate, score nếu có>

### Decisions
- <quyết định hoặc assumption>

### Known issues
- <issue hoặc `None`>

### Next action
- <bước review hoặc task tiếp theo>
```

## 7. Phân loại task khuyến nghị

- `FOUNDATION`: config, seed, paths, dependency và model loading.
- `TOOLENV`: wrapper, schema validation, replay và submission logging.
- `EVALUATION`: scorer nội bộ, metrics, split và error analysis.
- `ASR`: Gipformer preprocessing, ONNX/INT8 và transcript normalization.
- `AGENT`: prompt, planner, parser, tool loop và recovery policy.
- `INTEGRATION`: end-to-end audio → agent → submission.
- `PERFORMANCE`: latency, memory, batching và timeout.
- `DOCKER`: offline image, entrypoint, model assets và output path.

Mỗi task nên thuộc một nhóm chính, có một owner và một acceptance command chính.
Task khác nhóm chỉ được mở sau khi dependency đã ghi trong `worked.md`.

## 8. Quy tắc review

Reviewer kiểm tra theo thứ tự:

1. Có vi phạm luật không: đọc state trực tiếp, internet inference, nhiều ToolEnv,
   model vượt giới hạn hoặc output không deterministic.
2. Có làm sai ToolEnv logging/state không.
3. Có làm tăng tool calls thừa hoặc schema-error không.
4. Có regression trên validation/sample fixtures không.
5. Có đủ log, test và hướng dẫn tái lập không.

Nếu review phát hiện lỗi, chuyển task về `IN_PROGRESS` và tạo mục follow-up trong
`worked.md`; không xóa lịch sử kết quả cũ.

## 9. Mẫu task đầu tiên

```markdown
## Task: FOUNDATION-001 — Tạo runtime config và smoke test ToolEnv

### Objective
Tạo config tập trung cho split/root/model paths và smoke test một sample mà không
đọc state trực tiếp.

### Acceptance criteria
- [ ] Tạo đúng một ToolEnv cho sample.
- [ ] `env.validate` không ghi tool call.
- [ ] `env.call` ghi cả rejected call.
- [ ] Lấy được `get_tool_calls()` và hash 64 ký tự.
- [ ] Hai lần chạy deterministic.

### Required checks
```bash
python -m pytest -q tests
python -m zaic_tools --split public_test --root train+public_test --validate submission.jsonl
```
```

