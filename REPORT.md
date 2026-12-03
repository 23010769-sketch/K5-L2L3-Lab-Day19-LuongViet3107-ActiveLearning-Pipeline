# Báo cáo Day 19 · Active learning

Bài thực hiện baseline COCO và ba vòng train round0, round1, round2. Các số liệu dưới đây lấy từ công cụ của kit; các giải thích nguyên nhân lỗi được trình bày như giả thuyết.

## 1. Dữ liệu

- **Weight khởi tạo** `yolo26n.pt` (trọng số COCO).
- **Môi trường chạy** Ultralytics `8.4.215`; baseline và round0 dùng PyTorch `2.11.0+cpu`, round1 và round2 dùng PyTorch `2.11.0+cu126` trên NVIDIA GeForce RTX 4050 Laptop GPU. Cấu hình của kit được giữ nguyên: 50 epoch, ảnh 640, `freeze=23`, seed train 19. Mỗi vòng train lại từ cùng weight COCO trên toàn bộ nhãn đã tích lũy.
- **Số ảnh test và số box theo từng lớp** (`car`, `truck`, `pedestrian`) 30 ảnh test, tổng cộng 106 box: `car` 89, `truck` 7, `pedestrian` 10.
- **Tập train cuối** 50 ảnh: round0 có 20 ảnh, round1 và round2 mỗi vòng 15 ảnh. Tổng cộng 186 box: `car` 160, `truck` 16, `pedestrian` 10. Các ID train không trùng test hoặc trùng giữa các vòng.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do** Danh sách được tạo bằng `python tools/al.py init --seed 42`, gồm 20 ảnh: R01, R02, R03, R07, R08 và R09 mỗi đoạn 3 ảnh; R10 có 2 ảnh. Công cụ lấy mẫu trải đều các đoạn ghi để tập đầu bao phủ nhiều đoạn hơn, đồng thời giữ khoảng cách ít nhất 3 giây giữa các ảnh trong cùng đoạn ghi.
- **Quy ước tôi tự thêm khi gán nhãn** Không thêm quy ước riêng; người gán xác nhận chỉ áp dụng `docs/GUIDELINE.md` cho test và các vòng train.

## 2. Kết quả từng phase

Bảng được tạo bằng `python tools/al.py summary` từ các tệp `metrics.json`, cùng bộ test đã chốt và cùng weight khởi tạo.

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.612 | 0.796 | 0.736 | 0.765 | 0.808 | 0.264 | 0.763 |
| round0 | 20 | 0.714 | 0.829 | 0.821 | 0.825 | 0.903 | 0.563 | 0.675 |
| round1 | 35 | 0.744 | 0.813 | 0.821 | 0.817 | 0.903 | 0.512 | 0.817 |
| round2 | 50 | 0.783 | 0.811 | 0.849 | 0.829 | 0.905 | 0.609 | 0.835 |

## 3. Từng vòng active learning

Mẫu số lấy từ `selections/roundN.txt`; thống kê box lấy từ `labels/roundN.edits.json`. Hai vòng đều hoàn thành toàn bộ ảnh được chọn.

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15/15 | 64 / 8 / 0 / 9 / 10 | `d19_167.jpg`, điểm bất định 0,9428. Có xe nhỏ, bóng cây và vùng sáng tối mạnh; ba box gợi ý chỉ cao khoảng 16,7–19 px. Đây là các yếu tố có thể gây phân vân, chưa khẳng định nguyên nhân của từng box. |
| round2 | 15/15 | 32 / 16 / 1 / 6 / 4 | `d19_192.jpg`, điểm bất định 0,8182, cao nhất trong các ảnh thực sự được chọn. Cảnh giao lộ có xe ở nhiều kích thước và người gần cột đèn; vật nhỏ, bóng râm và nền phức tạp có thể góp phần gây bất định. |

Qua hai vòng, 96/135 box gợi ý được công cụ xếp vào nhóm giữ nguyên (khoảng 71,1%); 24 box được chỉnh, 1 đổi lớp, 14 bị xóa và 15 box mới được thêm. Đây là thống kê ghép box bằng IoU của công cụ, không phải độ chính xác của model. Nó cho thấy vẫn cần thao tác của người gán bên cạnh pre-label.

## 4. Phân tích

- **So sánh với baseline COCO:** mAP50 tăng từ 0,611666 lên 0,782651 sau round2, khoảng 0,171 (17,1 điểm phần trăm). AP50 của `car` tăng từ 0,808132 lên 0,904711; `truck` từ 0,263734 lên 0,608522; `pedestrian` từ 0,763131 lên 0,834721. Đây là kết quả trên bộ test 30 ảnh của bài, chưa chứng minh model tốt hơn COCO trong mọi bối cảnh.
- **Lớp cải thiện và lớp còn yếu:** `truck` tăng AP50 nhiều nhất (+0,344788), nhưng vẫn có AP50 cuối thấp nhất (0,608522). Việc sửa nhãn theo quy ước riêng của lab có thể giúp phân biệt xe, nhưng chỉ có 7 box truck trong test nên chưa đủ để kết luận nguyên nhân cải thiện. `car` đạt AP50 cuối cao nhất (0,904711) và có nhiều nhãn train nhất. Không phải chỉ số nào cũng tăng: từ round0 sang round1, AP50 truck giảm 0,562629 → 0,511583 dù mAP tăng. Ở ngưỡng confidence 0,25, recall truck của round2 là 3/7, thấp hơn 4/7 của baseline; AP50 tính cả các dự đoán yếu nên cần phân biệt hai cách đo này.
- **Ví dụ bỏ sót ở round2 — `d19_042.jpg`:** người ở phía phải có nhãn `pedestrian` `[367,132,381,165]`, cao 33 px và rộng 14 px. CSV không có dự đoán pedestrian trong ảnh ở confidence ≥ 0,25. Người nhỏ, nằm trong vùng tối cạnh cây; kích thước nhỏ và tương phản thấp là giả thuyết cho lỗi này. CSV không đủ để khẳng định model không đưa ra dự đoán dưới 0,25.
- **Ví dụ nhận nhầm ở round2 — `d19_253.jpg`:** dự đoán pedestrian confidence 0,6439, box `[438.7,121.4,467.8,181.8]` (dòng 81 của CSV), IoU tối đa với mọi box test bằng 0. Vùng này có người cùng xe đạp ở mép phải, có vẻ đang ngồi/đi xe. Giả thuyết là model COCO vẫn nhận `person`, trong khi guideline lab loại người đang đạp xe; tư thế và quy ước lớp có thể giải thích sự khác biệt.
- **Ảnh active learning so với round0:** round0 dùng seed 42 để lấy mẫu trải đều các đoạn ghi. Round1 và round2 ưu tiên dự đoán bất định, đồng thời lọc khoảng cách thời gian và ảnh gần trùng; vì vậy ảnh điểm cao nhất toàn pool chưa chắc được chọn. Các ví dụ `d19_167.jpg` và `d19_192.jpg` có xe nhỏ, nền nhiều chi tiết hoặc sáng tối mạnh. Hai vòng vẫn phải thêm 15 box và xóa 14 box so với pre-label; dùng nhãn gợi ý không thay thế được việc kiểm cả ảnh. Chưa có nhóm đối chứng chọn ngẫu nhiên với cùng ngân sách nhãn, nên chưa thể kết luận active learning tốt hơn chọn ngẫu nhiên chỉ từ kết quả này.

Tìm dự đoán theo ID trong `results/roundN/test_predictions.csv`. Trong `preview.jpg`, box xanh là nhãn test và box đỏ là dự đoán. CSV và preview chỉ hiện dự đoán có độ tin cậy từ 0,25. AP50 còn tính dự đoán dưới ngưỡng này.

Ở confidence ≥ 0,25, round2 có TP/FP/FN lần lượt: car 81/17/8, truck 3/2/4, pedestrian 6/2/4. Tổng cộng TP 90, FP 21, FN 16; baseline tương ứng 78, 20, 28. Số bỏ sót giảm, nhưng tổng số nhận nhầm không giảm. Precision/recall/F1 tổng thay đổi từ 0,795918/0,735849/0,764706 lên 0,810811/0,849057/0,829493.

## 5. Giới hạn

- **Phạm vi bộ test:** chỉ có 30 ảnh từ R04, R05, R06, mỗi đoạn 10 ảnh. Các frame trong cùng đoạn có thể tương quan về cảnh và ánh sáng, nên kết quả chưa đại diện cho nhiều tuyến đường hoặc điều kiện ghi hình khác. Test cũng mất cân bằng: 89 car, 7 truck, 10 pedestrian. Một truck được phát hiện thêm/bớt làm recall lớp này thay đổi khoảng 14,3 điểm phần trăm; không quy trực tiếp con số này thành thay đổi AP.
- **Giới hạn phép đo:** mAP50 lấy trung bình AP của ba lớp, còn precision/recall tổng chịu ảnh hưởng nhiều từ lớp car có nhiều box. Ngưỡng chiều cao 16 px, cách phân lớp và sai lệch biên box nhỏ có thể tác động tới kết quả. Cần nhìn cả số liệu theo lớp và ảnh lỗi, thay vì chỉ nhìn một giá trị mAP.
- **Môi trường và quy trình:** baseline/round0 chạy CPU, round1/round2 chạy GPU; dù giữ weight, seed và cấu hình, thiết bị chạy chưa được kiểm soát hoàn toàn. Vì vậy không quy mọi chênh lệch chỉ cho việc thêm nhãn. Test và nhãn train được kiểm mã băm; test giữ nguyên sau khi chốt. Vòng cuối được tạo trong thư mục trung tính để checkpoint công khai không chứa đường dẫn họ tên/MSSV.
- **Điểm dừng và hướng làm thêm:** dừng sau round2 vì đã hoàn thành hai vòng active learning bắt buộc và có 50 ảnh train. Round3 tự chọn chưa thực hiện; giữ nguyên danh sách và pre-label round3 do công cụ sinh. Nếu có thêm hai giờ, ưu tiên rà nhóm lỗi xe/người nhỏ, bị che hoặc trong bóng râm, gán thêm ảnh round3 theo danh sách model rồi train và báo cáo đúng kết quả. Thí nghiệm cấu hình khác cần tập validation riêng, không dùng điểm test để chọn cấu hình.
