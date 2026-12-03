# Báo cáo Day 19 · Active learning

Giữ các đề mục và điền nội dung vào từng chỗ trống. Nếu chưa có dữ liệu, điền `N/A` và lý do. Giữ thông tin cá nhân ngoài báo cáo.

## 1. Dữ liệu

- **Weight khởi tạo** `yolo26n.pt` (trọng số COCO).
- **Môi trường chạy** Ultralytics `8.4.215`; baseline và round0 dùng PyTorch `2.11.0+cpu`, round1 dùng PyTorch `2.11.0+cu126` trên NVIDIA GeForce RTX 4050 Laptop GPU. Cấu hình của kit được giữ nguyên: 50 epoch, ảnh 640, `freeze=23`.
- **Số ảnh test và số box theo từng lớp** (`car`, `truck`, `pedestrian`) 30 ảnh test, tổng cộng 106 box: `car` 89, `truck` 7, `pedestrian` 10.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do** Danh sách được tạo bằng `python tools/al.py init --seed 42`, gồm 20 ảnh: R01, R02, R03, R07, R08 và R09 mỗi đoạn 3 ảnh; R10 có 2 ảnh. Công cụ lấy mẫu trải đều các đoạn ghi để tập đầu bao phủ nhiều đoạn hơn, đồng thời giữ khoảng cách ít nhất 3 giây giữa các ảnh trong cùng đoạn ghi.
- **Quy ước tôi tự thêm khi gán nhãn** (kèm ID ảnh nếu có) …

## 2. Kết quả từng phase

Dán bảng từ `results/summary.md` sau khi chạy `python3 tools/al.py summary`.

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.612 | 0.796 | 0.736 | 0.765 | 0.808 | 0.264 | 0.763 |
| round0 | 20 | 0.714 | 0.829 | 0.821 | 0.825 | 0.903 | 0.563 | 0.675 |
| round1 | 35 | 0.744 | 0.813 | 0.821 | 0.817 | 0.903 | 0.512 | 0.817 |

## 3. Từng vòng active learning

Dùng số ảnh trong `selections/roundN.txt` làm mẫu số. Lấy số box từ `labels/roundN.edits.json`. Nếu còn ảnh chưa duyệt, ghi lý do.

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15/15 | 64 / 8 / 0 / 9 / 10 | `d19_167.jpg`, điểm bất định 0,9428; nhận xét nguyên nhân: … |
| round2 | … | … | … |

Nếu đã hoàn thành vòng 3, thêm một dòng vào bảng.

## 4. Phân tích

- **So sánh model sau train với baseline COCO** (dùng AP50 theo từng lớp nếu có) …
- Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao? …
- **Lỗi theo ID ảnh** (một ví dụ bỏ sót và một ví dụ nhận nhầm nếu có, kèm giả thuyết cho từng lỗi) …
- Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0? …

Tìm dự đoán theo ID trong `results/roundN/test_predictions.csv`. Trong `preview.jpg`, box xanh là nhãn test và box đỏ là dự đoán. CSV và preview chỉ hiện dự đoán có độ tin cậy từ 0,25. AP50 còn tính dự đoán dưới ngưỡng này.

Nếu `fn = 0` (bỏ sót) hoặc `fp = 0` (nhận nhầm) trong `metrics.json`, ghi `N/A` cho loại lỗi tương ứng, ví dụ `N/A (FP = 0)`.

## 5. Giới hạn

- Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào? …
- Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ? …
