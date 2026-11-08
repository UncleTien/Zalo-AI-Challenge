# Báo cáo kỹ thuật LifeMate — Zalo AI Challenge 2026

Cập nhật ngày 08/11/2026. Mục tiêu hiện tại là đạt ít nhất **40/100 trên bản nộp đủ 634 mẫu**. Kết quả chính thức tốt nhất đã ghi nhận là **12,54/100**.

## Hệ thống và cách đánh giá

Gipformer 1.5 chuyển audio thành transcript. Qwen3.5-4B qua Ollama nhận yêu cầu hiện tại, lịch sử, context và schema các tool đã cài. Agent đề xuất từng lệnh; ToolEnv kiểm tra tham số, thực thi và trả kết quả để planner chọn bước tiếp theo. Submission JSONL chứa `id`, `tool_calls` và `state_hash` do ToolEnv sinh.

Bộ chấm nội bộ replay tool theo thứ tự để tính trạng thái cuối. Nếu trạng thái sai, mẫu có tool tham chiếu nhận 0 điểm; nếu đúng, bộ chấm ghép call một-một để tính F1. Trường fuzzy dùng token-F1 lớn hơn 0,6. Mẫu ngoài phạm vi cần trả danh sách rỗng. Cách tách token theo khoảng trắng là quy ước của bộ chấm nội bộ.

[EDA_LifeMate.ipynb](EDA_LifeMate.ipynb) và [nhãn Astra](astra_labels_v41_certified.jsonl) được dùng để tìm nhóm lỗi và đối chiếu. Astra có 629 mẫu và người dùng báo đạt **99,21/100** khi nộp. Nhãn Astra không được đưa vào suy luận hay huấn luyện. Kết quả trên Astra không đồng nhất với điểm chính thức.

## Kết quả đã xác nhận

| Lượt | Phạm vi | Điểm chính thức | Đối chiếu Astra |
|---|---:|---:|---:|
| Gipformer + Qwen3.5, bản tốt nhất | 634 mẫu | **12,54** | 9,06 trên 629 mẫu |
| Bản có gợi ý router, phản hồi khi gọi lặp và deadline | 634 mẫu | 12,39 | 9,62 trên 629 mẫu |
| Chạy lại nhóm chưa khớp hoàn toàn | 589 mẫu | 6,86 khi nộp file subset | 5,13 trên 589 mẫu; 11,17 khi ghép nội bộ trên 629 mẫu |
| Baseline của pilot mới | 100 mẫu đầu | — | 2,00 trên đúng 100 mẫu; 89 mẫu sai trạng thái |

File 589 mẫu thiếu 40 mẫu đã giữ nguyên và 5 mẫu không có nhãn Astra. Điểm 6,86 không phải phép so cùng độ phủ với 12,54. Báo cáo ghép nội bộ không xuất một file nộp 634 mẫu.

## Các lỗi cần ưu tiên

1. **Bỏ dở sau bước tra cứu.** Trên bản 12,54, 212/629 mẫu chọn đúng tool đầu nhưng sai trạng thái cuối. Trường hợp điển hình là tra được đơn nhưng chọn trả hàng thay vì hủy, hoặc tra thời tiết và lịch nhưng chưa sửa lịch và gửi tin.
2. **Context và thời gian.** Ollama được quan sát chạy context 4.096 token. Trên 24 mẫu train, prompt hệ thống đầy đủ có trung vị 13.622 và tối đa 23.763 ký tự, trước lịch sử và kết quả tool. Đây là nguy cơ thiếu ngữ cảnh, chưa có số token thực tế của mọi mẫu. Trong 48 lượt đầu của benchmark cũ, 19 lượt dừng do deadline.
3. **Thiếu thông tin không đồng nghĩa dừng toàn bộ.** Trong 78 mẫu Astra có `sys.ask_missing_info`, 54 mẫu đã gọi tool khác trước khi hỏi. Agent cần làm phần độc lập đủ dữ kiện và hỏi đúng phần còn thiếu.
4. **ASR ảnh hưởng đến đối tượng và tham số.** Trên 120 mẫu train, INT8 + greedy đạt WER 28,08%, còn FP32 + beam đạt 27,33%. Kết quả transcript tốt hơn chưa đảm bảo điểm replay tốt hơn. Lỗi tên, số, ngày giờ và điều kiện cần được đo riêng.

## Kiểm chứng trên train và thay đổi đang thử

Đã kiểm tra 1.545 mẫu train: đủ audio, transcript và môi trường; không có call tham chiếu bị từ chối. Cả 1.172 mẫu có trạng thái cuối trong nhãn đều khớp khi replay. Có 1.065 mẫu yêu cầu từ hai call trở lên.

Trong benchmark thiết kế cũ trên 24 mẫu, điểm nội bộ lần lượt là INT8 **6,25**, transcript chuẩn **13,63**, FP32 + beam **9,95**, và FP32 + beam với prompt state-first **1,67**. Nhánh transcript chuẩn cũ thay cả lịch sử nên chênh lệch chưa tách riêng được ASR. Benchmark mới giữ cùng cách chọn lịch sử, chỉ thay transcript yêu cầu hiện tại.

- **Giữ mục tiêu:** lưu mục tiêu, tool ghi dự kiến và các lệnh đã thành công của lượt hiện tại; kiểm tra thao tác ghi và dừng sớm. Diễn giải điều kiện vẫn phụ thuộc Qwen.
- **Schema rút gọn:** giữ toàn bộ tên tool, kiểu dữ liệu, trường bắt buộc và enum; giảm trung vị prompt hệ thống xuống 10.507 ký tự trên 24 mẫu. Chưa xác nhận tăng điểm.
- **Fine-tune Gipformer:** đã chuẩn bị 1.399 mẫu train và 146 mẫu validation. Người dùng yêu cầu dừng; môi trường Ubuntu WSL cài cho lượt này đã được gỡ trước khi cập nhật trọng số. Chưa có checkpoint mới.

## Trạng thái chạy và tiêu chí quyết định

| Lượt | Trạng thái tại thời điểm ghi báo cáo | Kết quả |
|---|---|---|
| A/B giữ mục tiêu, 24 mẫu train | Đang chạy; nhánh `gold_baseline` đạt 11,94, còn 18 mẫu sai trạng thái | [Báo cáo](result/train_goal_ab/benchmark.json) · [Log](result/train_goal_ab/progress.log) |
| A/B schema đầy đủ và rút gọn, 24 mẫu train | Xếp hàng sau A/B giữ mục tiêu | [Log](result/train_compact_ab/progress.log) |
| Pilot 100 mẫu đầu public, schema rút gọn | Xếp hàng sau benchmark train; đã xác nhận đủ 100 ID có nhãn Astra | [Log](result/astra_pilot_100/summary.log) |

Chọn cấu hình theo điểm replay trên cùng ID, số mẫu sai trạng thái, tỷ lệ đúng tool đầu nhưng sai trạng thái và p95. Pilot 100 mẫu chỉ dùng chẩn đoán vì lấy theo thứ tự dataset. Nếu thay đổi có lợi, kiểm tra trên tập train giữ riêng rộng hơn trước khi chạy public đủ 634 mẫu. Chỉ dùng file đã xác thực đủ ID để nộp.
