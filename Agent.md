# LifeMate Agent — Gipformer ASR + Qwen3.5-4B

Tài liệu này là đặc tả triển khai agent cho Zalo AI Challenge 2026 — LifeMate.
Mục tiêu là biến audio tiếng Việt thành chuỗi tool calls hợp lệ, thực thi chuỗi đó
qua `zaic_tools.ToolEnv`, rồi xuất `tool_calls` và `state_hash` theo đúng format của
bài thi.

## 1. Model được chọn

### ASR

- Model: [`g-group-ai-lab/gipformer1.5-68M-rnnt`](https://huggingface.co/g-group-ai-lab/gipformer1.5-68M-rnnt)
- Kiến trúc: Zipformer/RNNT.
- Kích thước công bố: 68M parameters (dùng làm upper bound khi kiểm tra tổng model).
- Runtime ưu tiên: ONNX Runtime; dùng bản INT8 sau khi benchmark chất lượng.
- License công bố: MIT.
- Local inference bắt buộc: không gọi Hugging Face Inference Provider hay API bên ngoài.
- Tham khảo runtime chính thức: [g-group-ai-lab/gipformer](https://github.com/ggroup-ai-lab/gipformer).

Model card cung cấp lệnh ONNX và tùy chọn `--quantize int8`. Trong project, model
weights và ONNX assets phải được tải trước khi build Docker, sau đó chỉ đọc từ local
path.

### LLM Agent

- Model: [`Qwen/Qwen3.5-4B`](https://huggingface.co/Qwen/Qwen3.5-4B), revision
  `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` tại thời điểm viết tài liệu.
- License công bố: Apache-2.0.
- Dùng text-only cho agent; không cần vision encoder.
- Runtime ưu tiên giai đoạn đầu: Hugging Face Transformers trực tiếp.
- Runtime tối ưu sau khi benchmark: vLLM/SGLang language-only nếu tương thích với
  Docker và latency.
- Không dùng DashScope, OpenAI-compatible cloud endpoint hoặc Qwen-Agent qua API.
- `enable_thinking=False`, greedy/deterministic decoding để giảm latency và bảo đảm
  output tái lập.
- Context thực tế của agent bị giới hạn ở `<= 16,384` token theo luật cuộc thi,
  dù model card công bố context native lớn hơn.

### Kết quả kiểm tra parameter count

HF Model API của revision trên công bố:

```text
BF16: 4,659,861,248
F32:          3,840
Tổng:  4,659,865,088 parameters
```

Đây là count của toàn bộ Qwen3.5-4B, gồm cả phần vision trong checkpoint; không
được giảm count chỉ vì inference text-only. Với upper bound Gipformer 68M, tổng
nominal count khoảng `4.728B`, nằm dưới giới hạn toàn hệ thống `<6B` và Qwen nằm
dưới giới hạn LLM `<5B`.

Trước khi freeze phải chạy lại count trên đúng thư mục model được đóng gói và lưu
revision SHA, `config.json`, dtype và kết quả kiểm tra. Không dùng dòng hiển thị
“Model size: 5B params” trên UI làm count thay cho tensor count của revision.

## 2. Ràng buộc cuộc thi

- Tổng số parameters của toàn hệ thống `< 6B`; riêng LLM `< 5B`.
- Mỗi sample xử lý trong tối đa 30 giây; mục tiêu nội bộ là p95 `< 20 giây`.
- Inference hoàn toàn offline.
- Fixed seeds và deterministic decoding.
- Không đọc, copy hoặc parse `*_environment/**/state.json`.
- Mỗi sample tạo đúng một `ToolEnv`.
- Chỉ gọi tool có trong `context.installed_apps`, cộng `sys.ask_missing_info`.
- Mọi call, kể cả call bị schema error, phải nằm trong `env.get_tool_calls()` và
  submission.
- `state_hash` luôn lấy trực tiếp từ `env.get_state_hash()`.
- `public_test` và `private_test` chỉ được dùng cho inference/evaluation cuối
  (và kiểm tra format/latency không làm thay đổi model); tuyệt đối không dùng
  audio, transcript, tool trace, state, output hoặc metric của hai tập này để
  train/fine-tune, tạo pseudo-label, chọn prompt, chọn hyperparameter, chọn
  checkpoint, điều chỉnh threshold/normalization hay chọn model.
- Không dùng nhãn thủ công, pseudo-label hoặc external model để gán nhãn/tune
  `public_test`/`private_test`. Mọi train và model selection phải dùng train
  split hoặc validation cố định tách từ train split; không được phản hồi ngược
  từ public/private vào quy trình tối ưu.
- Chỉ đóng gói model, code và dữ liệu có license hợp lệ; giữ lại license/NOTICE.

## 3. Kiến trúc hệ thống

```text
audio hiện tại + audio history
             |
             v
Gipformer ASR (local ONNX, 16 kHz mono)
             |
             v
transcript history + context + installed tool schemas
             |
             v
Qwen3.5-4B planner (local, JSON-only output)
             |
             v
schema validator -> env.call(tool, arguments)
             |
             v
tool result được đưa lại cho Qwen planner
             |
             v
env.get_tool_calls() + env.get_state_hash()
             |
             v
result/submission.jsonl
```

Agent không được giao quyền đọc state trực tiếp. Dữ liệu app chỉ xuất hiện trong
observation do tool trả về.

## 3.1. Quy tắc audio và transcript history

- `item["audio"]` là audio **lượt user cuối**, tức yêu cầu được chấm.
- Các lượt user trước nằm trong `item["history"]`, mỗi lượt có `role="user"` và
  đường dẫn `audio` dạng `<id>_u1.wav`, `<id>_u2.wav`, ... nếu có.
- Train có `audio_text` cho lượt cuối và `history[].audio_text` cho các lượt user
  trước. Có thể dùng transcript này cho transcript-only baseline và không cần ASR
  lại train history.
- Public test **không có `audio_text`**. Khi history có user audio, production
  phải ASR các lượt đó nếu nội dung cần để resolve reference; assistant history
  đã có `text`, `tool_calls` và `tool_results`.
- Luôn ASR `item["audio"]` ở public test. Ở train, tách hai benchmark:
  `gold-transcript` (dùng `audio_text`) và `full-ASR` (dùng Gipformer).
- Không replay `history[].tool_calls`: các thao tác đó đã được áp dụng trong
  `*_environment/<id>/state.json` trước khi sample hiện tại bắt đầu.
- Nếu history không cần cho yêu cầu cuối, bỏ qua ASR history để tiết kiệm latency.
- Cache transcript chỉ trong bộ nhớ của sample; không ghi/copy state hoặc dữ liệu
  cuộc thi ra dịch vụ ngoài.

## 4. Luồng xử lý một sample

1. Đọc một dòng input từ `<split>/<split>.jsonl`.
2. Khởi tạo đúng một `ToolEnv(split, item["id"], root=...)`.
3. ASR audio lượt hiện tại và các lượt `user` trong history nếu cần cho việc hiểu
   tham chiếu.
4. Ghép conversation gồm:
   - `current_time`, `timezone`, location, user profile.
   - installed apps và các tool được phép.
   - history đã có, không replay lại tool calls trong history.
   - transcript của lượt hiện tại.
5. Chỉ đưa các tool được cài trong sample vào prompt/schema của Qwen.
6. Yêu cầu Qwen trả về JSON duy nhất, không Markdown:

```json
{
  "action": "call | ask_missing_info | done",
  "tool": "app.tool",
  "arguments": {},
  "reason": "ngắn gọn, không bắt buộc"
}
```

7. Kiểm tra tool và arguments bằng `env.validate` hoặc validator tương đương.
8. Nếu hợp lệ, gọi `env.call(tool, arguments)` và đưa result vào vòng kế tiếp.
9. Dừng khi:
   - yêu cầu đã hoàn tất;
   - cần thông tin còn thiếu và đã gọi `sys.ask_missing_info`;
   - không có app/tool phù hợp;
   - đạt giới hạn số vòng.
10. Ghi `env.get_tool_calls()` và `env.get_state_hash()`; không tự tính hash.

## 4.1. Contract và logging behavior của `ToolEnv`

```python
env = ToolEnv(split, question_id, root=root)  # tạo một lần/sample
check = env.validate(name, arguments)          # schema-only, không execute, không log
result = env.call(name, arguments)             # execute hoặc reject, luôn log call
calls = env.get_tool_calls()                   # ordered calls, rejected included
state_hash = env.get_state_hash()              # hash state hiện tại
```

Chi tiết phải bảo toàn:

- `ToolEnv(...)` nạp state/catalog và tạo session mới; gọi lại sẽ reset session,
  nên production tuyệt đối không gọi lại để “thử lại”.
- `env.validate(...)` chỉ kiểm schema và không xuất hiện trong `tool_calls`.
- `env.call(...)` thêm call vào `Session.calls` trước khi execute. Vì vậy call bị
  từ chối vẫn xuất hiện trong `get_tool_calls()`.
- `get_tool_calls()` chỉ chứa `{name, arguments}` theo thứ tự gọi, trả deep copy;
  tool result không nằm trong submission.
- Runtime giữ `env.log` nội bộ gồm `{name, arguments, result}`, nhưng đây không
  phải output contract và không nên phụ thuộc vào field private này.
- Schema error trả `{"ok": false, "error": ...}` và state không đổi.
- Lỗi nghiệp vụ (ID không tồn tại, không đủ tiền, kết quả rỗng) thường trả
  `{"ok": true, "done": false, ...}` hoặc danh sách rỗng; đây không phải schema
  error.
- Exception trong app được simulator bắt và chuyển thành `ok=true, done=false`;
  agent phải xem đây là tool failure và không tự coi là hoàn tất.
- `sys.ask_missing_info` trả `{"ok": true, "waiting_for_user": true}` và không
  thay đổi state.
- `env.get_state()` chỉ dùng debug/train verification; không gọi để suy luận trong
  production vì agent bị cấm đọc app state trực tiếp.

## 4.2. Giới hạn vòng lặp, timeout và tool failure policy

Các giá trị mặc định, có thể override bằng config nhưng phải ghi vào run manifest:

```text
MAX_TOOL_CALLS       = 8       # gold train hiện tại tối đa 6
MAX_AGENT_TURNS      = 8       # một turn có tối đa một env.call
MAX_PARSE_RETRIES     = 2       # retry generation, chưa gọi ToolEnv
SOFT_DEADLINE_SEC     = 25.0    # elapsed time: ngừng mở rộng kế hoạch
HARD_DEADLINE_SEC     = 29.0    # elapsed time: luôn chừa biên dưới giới hạn 30s
MAX_SAME_CALL_REPEAT  = 2       # cùng name + arguments
MAX_NOOP_FAILURES     = 2       # liên tiếp ok=true, done=false
```

Policy thực thi:

1. Dùng `time.monotonic()` và deadline theo từng sample, không dùng wall clock.
2. Khi `elapsed >= SOFT_DEADLINE_SEC`, không bắt đầu nhánh kế hoạch mới; trả lại
   calls đã có và hash hiện tại.
3. Khi `elapsed >= HARD_DEADLINE_SEC`, dừng trước LLM/tool call tiếp theo; luôn cố
   xuất được một submission line.
4. Nếu JSON từ Qwen không parse được, retry tối đa `MAX_PARSE_RETRIES` với prompt
   sửa lỗi. Các retry này không tạo ToolEnv call.
5. Nếu `env.validate` trả lỗi, không gọi `env.call`; sửa arguments trong lượt planner
   kế tiếp hoặc kết thúc. Pre-validate giúp tránh rejected call không cần thiết.
6. Nếu `env.call` trả `ok=false`, call đã bị ghi log và phải được giữ trong output;
   không retry y hệt. Mặc định dừng.
7. Nếu `ok=true, done=false`, không gọi lại y hệt. Có thể dùng một read tool khác
   để phục hồi một lần; sau `MAX_NOOP_FAILURES` thì dừng.
8. Nếu `waiting_for_user=true`, dừng ngay; không gọi thêm tool trong sample đó.
9. Nếu cùng một `(name, canonical(arguments))` lặp `MAX_SAME_CALL_REPEAT` lần,
   dừng để tránh vòng lặp.
10. Khi đạt `MAX_TOOL_CALLS` hoặc `MAX_AGENT_TURNS`, dừng và xuất state hash hiện
    tại. Không tạo ToolEnv mới để tiếp tục.
11. Tool result phải được đưa lại vào observation dưới dạng JSON giới hạn kích
    thước; không đưa toàn bộ state hoặc log nội bộ vào prompt.

Mỗi sample phải ghi các counter `agent_turns`, `tool_calls`, `parse_retries`,
`schema_errors`, `noop_failures`, `elapsed_ms` vào log runtime riêng. Các counter
này không được ghi vào `submission.jsonl`.

## 5. Prompt policy cho Qwen

System prompt phải yêu cầu Qwen:

- Chỉ tạo tool call thuộc catalog được cung cấp.
- Không bịa ID; dùng read tool để lấy ID khi cần.
- Không tự coi một tool result là thành công nếu `ok=false`.
- Phân biệt read/write/meta.
- Không thực hiện write call khi thiếu required information.
- Dùng `sys.ask_missing_info` khi không thể suy ra tham số bắt buộc.
- Khi yêu cầu ngoài phạm vi installed apps, trả `done` không call.
- Không đưa reasoning dài vào output; chỉ JSON ngắn gọn.
- Không gọi lại cùng read tool nếu observation hiện tại đã đủ.

Prompt phải được cắt theo budget để tổng input và output không vượt 16K token. Tool
schema nên được rút gọn, chỉ giữ description, required, enum, type, `x-ref`,
`x-one-of` và `x-match` cần thiết.

## 6. Xử lý thời gian và dữ liệu tiếng Việt

- Luôn dùng `context.current_time` và `context.timezone` của sample.
- Chuyển “mai”, “ngày kia”, “tối nay”, “sau 2 tiếng” sang ISO-8601 trước khi call.
- Giữ đúng timezone trong datetime arguments.
- Không sửa số tiền, số điện thoại, ngày giờ chỉ vì ASR normalization.
- Với contact/device/event/order, ưu tiên read tool để lấy ID chính xác.
- Giữ nguyên nội dung fuzzy text ở dạng tự nhiên, không thêm giải thích vào
  `content`, `title`, `note`, `subject`.

## 7. Interface code đề xuất

```python
class ASR:
    def transcribe(self, wav_path: str) -> str:
        """Local Gipformer inference; deterministic."""


class Planner:
    def next_action(self, messages: list[dict], tools: list[dict]) -> dict:
        """Local Qwen3.5 generation; returns validated JSON intent."""


def infer(item: dict, root: Path) -> tuple[list[dict], str]:
    env = ToolEnv(SPLIT, item["id"], root=root)  # exactly once
    # ASR -> planner -> env.validate/env.call loop
    return env.get_tool_calls(), env.get_state_hash()
```

Các lớp này nên nằm trong `src/asr/`, `src/agent/` và `src/inference/`; không sửa
`zaic_tools` hoặc các file environment gốc.

## 8. Cấu trúc project đề xuất

```text
Agent.md
src/
  asr/gipformer_onnx.py
  agent/qwen_planner.py
  agent/prompts.py
  agent/schema.py
  inference/run.py
  common/config.py
  common/time_utils.py
scripts/
  run_train_transcript.py
  run_public_test.py
  benchmark.py
  check_parameters.py
evaluation/
  scorer.py
  error_analysis.py
models/
  gipformer1.5-68M-rnnt/
  Qwen3.5-4B/
tests/
Dockerfile
requirements.lock
```

## 9. Các mốc kiểm thử

### Baseline transcript

- Dùng `train.audio_text`, chưa dùng ASR.
- Chạy agent trên validation.
- Mục tiêu: schema-error rate bằng 0 và state-match rate có thể đo được.

### Baseline ASR

- Chạy Gipformer trên audio train.
- Đo CER/WER và lỗi riêng cho tên, số tiền, ngày giờ, địa danh, số điện thoại.
- So sánh điểm agent với gold transcript và transcript ASR.

### End-to-end

- ASR tất cả lượt user cần thiết.
- Chạy ToolEnv loop trên validation và public test.
- Kiểm tra deterministic bằng hai lần chạy liên tiếp.
- Ghi p50/p95/p99 latency, VRAM peak, RAM peak và số vòng tool.

### Docker

- Build image không cần network.
- Chạy với `--network none`.
- Tải model từ local image, không tải lúc runtime.
- Mount dataset tại `/data`.
- Ghi output vào `result/submission.jsonl`.
- Chạy lại ít nhất ba lần và so sánh checksum output.

## 10. Tiêu chí hoàn thành

- [ ] Parameter count của Qwen revision được xác minh `< 5B`.
- [ ] Tổng model count được xác minh `< 6B`.
- [ ] Gipformer và Qwen chạy local không cần Internet.
- [ ] Gold transcript baseline chạy được trên validation.
- [ ] ASR pipeline chạy đúng định dạng audio.
- [ ] Agent không đọc environment trực tiếp.
- [ ] Không có schema-error call ngoài chủ ý.
- [ ] `state_hash` luôn do `ToolEnv` sinh.
- [ ] Output có đúng một dòng cho mỗi sample.
- [ ] Inference deterministic.
- [ ] Docker chạy offline và tạo đúng output path.
- [ ] Model/code/data licenses và checksum được ghi lại.

## 11. Nguồn tham khảo

- Dataset/runtime: `train+public_test/README.md` và `train+public_test/**/zaic_tools/`.
- Gipformer model card: https://huggingface.co/g-group-ai-lab/gipformer1.5-68M-rnnt
- Gipformer runtime: https://github.com/ggroup-ai-lab/gipformer
- Qwen3.5-4B model card: https://huggingface.co/Qwen/Qwen3.5-4B
- Qwen revision/config and tensor count: https://huggingface.co/api/models/Qwen/Qwen3.5-4B
- Challenge portal: https://challenge.zalo.ai/portal/lifemate

