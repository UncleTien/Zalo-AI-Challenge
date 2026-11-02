# LifeMate Worked Log

Đây là nhật ký append-only của các task đã thực hiện trong dự án. Mỗi entry phải
ghi bằng chứng đủ để người khác tái lập kết quả. Không ghi transcript đầy đủ,
state app hoặc dữ liệu cá nhân vào file này.

## 1. Quy ước entry

Mỗi entry có format:

```markdown
## YYYY-MM-DD — <TASK-ID> — <tên task>

Status: DONE | PARTIAL | BLOCKED | REVERTED
Owner: <agent/người thực hiện>
Commit/Revision: <git SHA, model SHA hoặc `working tree`>

### Objective
<mục tiêu>

### Changes
- `<path>` — <thay đổi>

### Commands
```bash
<command>
```

### Results
- PASS/FAIL: <kết quả>
- Metrics: <score, latency, memory, error rate nếu có>

### Decisions and assumptions
- <assumption>

### Known issues / risks
- <issue hoặc `None`>

### Next step
- <task tiếp theo>
```

## 2. Trạng thái hợp lệ

- `DONE`: acceptance criteria đạt và có command/result xác nhận.
- `PARTIAL`: có thay đổi chạy được nhưng còn acceptance criteria chưa đạt.
- `BLOCKED`: không thể tiếp tục do blocker đã ghi rõ.
- `REVERTED`: thay đổi bị loại bỏ; phải ghi nguyên nhân và bằng chứng.

Không dùng `DONE` cho một task chỉ mới tạo file hoặc chưa chạy test.

## 3. Chỉ số nên ghi

Tùy task, ghi các chỉ số sau:

- ASR: CER/WER, lỗi số/ngày giờ/tên riêng, sample rate và duration.
- Agent: tool-call precision/recall/F1, state-match rate, schema-error rate,
  noop-failure rate, parse-retry rate.
- End-to-end: p50/p95/p99/max latency, số agent turns, số tool calls.
- Runtime: peak VRAM, peak RAM, model load time, timeout/OOM count.
- Submission: số dòng, duplicate/missing IDs, validator errors, output checksum.
- Model: revision SHA, dtype, nominal parameter count và license.

## 4. Quy tắc ghi kết quả

- Ghi command chính xác, working directory và config quan trọng.
- Phân biệt `gold-transcript`, `full-ASR`, validation và public test.
- Không gọi lại ToolEnv để làm lại một sample trong cùng một run.
- Nếu có rejected call, ghi rõ lý do và số lượng; rejected call vẫn nằm trong
  `env.get_tool_calls()`.
- Nếu tool trả `ok=true, done=false`, ghi đây là nghiệp vụ không hoàn tất, không
  phải schema error.
- Nếu test không chạy được do dependency/hardware, status là `BLOCKED` hoặc
  `PARTIAL`, không ghi `DONE`.
- Mỗi entry chỉ bổ sung ở cuối file; không sửa lịch sử trừ typo hiển nhiên.

## 5. Initial setup — 2026-11-01

Status: DONE
Owner: Codex
Commit/Revision: working tree

### Objective
Tạo đặc tả kiến trúc và kiểm tra các contract quan trọng trước khi triển khai
coding project.

### Changes
- `Agent.md` — đặc tả Gipformer ASR + Qwen3.5-4B, audio/history policy,
  ToolEnv contract, parameter count, loop limits và failure handling.
- `handoff.md` — quy trình giao việc, acceptance criteria, review và template bàn giao.
- `worked.md` — tạo format nhật ký tái lập được.

### Commands
```bash
PYTHONPATH=train+public_test/public_test python3 - <<'PY'
from zaic_tools import ToolEnv
env = ToolEnv("public_test", "public_0003", root="train+public_test")
print(env.validate("music.add_to_playlist", {"track_id": "x"}))
print(env.get_tool_calls())
print(env.call("music.add_to_playlist", {"track_id": "x"}))
print(env.get_tool_calls())
print(len(env.get_state_hash()))
PY
```

### Results
- PASS: `env.validate` trả schema error và chưa ghi call.
- PASS: `env.call` trả schema error và `get_tool_calls()` chứa rejected call.
- PASS: `get_state_hash()` có độ dài 64 ký tự.
- PASS: Qwen revision `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` có
  `4,659,865,088` parameters theo HF Model API.
- PASS: train history có `audio_text`; public history chỉ có user audio và
  assistant text/tool results.

### Decisions and assumptions
- Dùng package local `v3.2.0` và `zaic_tools` làm runtime source of truth.
- Không dùng Qwen-Agent cloud API; planner chạy local.
- Dùng `MAX_TOOL_CALLS=8`, soft deadline 25s, hard deadline 29s làm mặc định.

### Known issues / risks
- Chưa có scorer chính thức trong workspace; cần giữ evaluator nội bộ tách biệt.
- Chưa benchmark Gipformer ONNX và Qwen local trên GPU chấm.
- Chưa build Docker offline.

### Next step
- `FOUNDATION-001`: tạo config/model paths và smoke-test harness.
- `EVALUATION-001`: dựng validation split và scorer nội bộ.

## 6. Blank entry template

Copy block sau cho task kế tiếp và thêm ở cuối file:

```markdown
## YYYY-MM-DD — TASK-ID — tên task

### Date
YYYY-MM-DD

### Features
<tính năng vừa làm>

### Files Changed
- `<path>` — <thay đổi>

### Packages Installed
- `<package/version>` hoặc `None`

### Test Status
- [ ] PASS — `<command>` — <kết quả>
- [ ] FAIL — `<command>` — <lỗi/nguyên nhân>

### Status
IN_PROGRESS | DONE | PARTIAL | BLOCKED | REVERTED

### Notes / Next step
<quyết định, rủi ro hoặc task tiếp theo>

```

