# Chạy Qwen3.5-4B trên Kaggle

Notebook sạch để import vào Kaggle: [`notebooks/kaggle_qwen35_clean.ipynb`](../notebooks/kaggle_qwen35_clean.ipynb). Bản này chỉ có một code cell tự chứa, tránh lỗi các cell bị dính thành `...import...from...` trong Kaggle Editor.

1. Mở Kaggle → **Code → New Notebook**, chọn accelerator **GPU T4 x2** (hoặc GPU tương đương).
2. Trong **Add-ons → Model**, attach model `Qwen3.5-4B` (hoặc mount một Dataset chứa checkpoint). Notebook tự dò `config.json` dưới `/kaggle/input`; không tải model qua mạng.
3. Nếu muốn kiểm tra `QwenPlanner`, upload project thành Kaggle Dataset, mount Dataset đó và đặt `PROJECT_ROOT` trong cell cuối, ví dụ `/kaggle/input/lifemate-project`.
4. Import notebook sạch và chạy code cell duy nhất. Cell load dùng `AutoTokenizer` cho chat template (không dùng `AutoProcessor.apply_chat_template`), chạy greedy smoke test và ghi `/kaggle/working/qwen35_smoke.json`.

Notebook không cài package và không cần Internet. Checkpoint không được tải về hoặc ghi vào máy local. `RUN_PROJECT_WRAPPER=False` mặc định vì nạp thêm `QwenPlanner` sẽ tạo bản sao model và có thể gây OOM trên T4. Khi chạy thật, nên giữ `do_sample=False`, `max_new_tokens` thấp và dùng cùng revision.

### Chạy public_test theo shard và resume

Qwen3.5-4B trên Tesla T4 mất khoảng 16--28 giây mỗi mẫu trong runtime hiện
tại. Để tránh mất toàn bộ tiến độ khi notebook hết thời gian, mỗi worker có
thể xử lý một shard độc lập (các shard không dùng chung GPU):

```bash
python scripts/run_public_test.py \
  --root "$PROJECT_ROOT" --dataset-root "$DATASET_ROOT" \
  --qwen-model-dir "$QWEN_DIR" --gipformer-model-dir "$GIP_DIR" \
  --device cuda --dtype bfloat16 \
  --start-index 0 --stride 2 \
  --output /kaggle/working/result/submission_0.jsonl \
  --report /kaggle/working/result/report_0.json \
  --errors /kaggle/working/result/errors_0.json
```

Worker thứ hai dùng `--start-index 1 --stride 2` và các file `*_1`. Có thể
chạy lại cùng lệnh để resume vì output hợp lệ đã tồn tại sẽ được bỏ qua. Sau
khi đủ shard, hợp nhất theo đúng thứ tự public-test rồi chạy validator độc lập:

```bash
python scripts/merge_submissions.py \
  --dataset-root "$DATASET_ROOT" \
  --output /kaggle/working/result/submission.jsonl \
  /kaggle/working/result/submission_0.jsonl \
  /kaggle/working/result/submission_1.jsonl
python scripts/validate_submission.py \
  --dataset-root "$DATASET_ROOT" \
  --submission /kaggle/working/result/submission.jsonl \
  --report /kaggle/working/result/submission_validation.json
```
