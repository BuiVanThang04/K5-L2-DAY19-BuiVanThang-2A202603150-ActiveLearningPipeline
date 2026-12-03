# Báo cáo Day 19 · Active learning

Giữ các đề mục và điền nội dung vào từng chỗ trống. Nếu chưa có dữ liệu, điền `N/A` và lý do. Giữ thông tin cá nhân ngoài báo cáo.

Đã đo baseline và train xong vòng 0, vòng 1 trên Colab. Người học đã duyệt cả 15 ảnh model chọn cho vòng 1. Khi nhập XML, trợ lý AI bỏ một box `car` ôm rơ-moóc lưới ở giữa ảnh `d19_029.jpg` theo quy ước gán nhãn. Bộ train vòng 1 có tổng cộng 35 ảnh. Sau vòng 1, model chọn 15 ảnh cho vòng 2 và tạo 39 box gợi ý. Nhãn test và vòng 0 được trợ lý AI tạo bằng quan sát ảnh, kiểm trên ảnh có box rồi import bằng công cụ của kit. Người học chưa rà độc lập các nhãn này. Repo public hiện tại được giữ theo lựa chọn của người học, dù hướng dẫn bài mặc định yêu cầu repo private.

## 1. Dữ liệu

- **Weight khởi tạo** `yolo26n.pt` cho baseline, vòng 0 và vòng 1.
- **Số ảnh test và số box theo từng lớp** Đã duyệt 30/30 ảnh, gồm 101 box, với 83 `car`, 7 `truck` và 11 `pedestrian`. Bốn ảnh không có vật đạt tiêu chí là `d19_035.jpg`, `d19_068.jpg`, `d19_139.jpg` và `d19_267.jpg`. Test được chốt bằng `labels/test.xml` và `labels/test.sha256`, rồi commit trước mọi kết quả model.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do** Dùng `python tools/al.py init --seed 42` và giữ nguyên danh sách gợi ý. Thuật toán lấy luân phiên từ các đoạn ghi, tạo phân bố R01, R02, R03, R07, R08 và R09 mỗi đoạn 3 ảnh, R10 có 2 ảnh. Các ảnh cùng đoạn cách nhau ít nhất 3 giây. Cách chọn này giúp tập đầu bao phủ nhiều đoạn đường, điều kiện nắng, bóng râm, ngược sáng và cảnh giao lộ. Đã duyệt 20/20 ảnh, gồm 34 `car`, 4 `truck` và 4 `pedestrian`. Có 5 ảnh không có vật đạt tiêu chí, gồm `d19_039.jpg`, `d19_116.jpg`, `d19_155.jpg`, `d19_195.jpg` và `d19_278.jpg`.
- **Quy ước tôi tự thêm khi gán nhãn** Áp dụng hướng dẫn gốc, với box XYXY theo pixel trên ảnh 480 × 300, chiều cao tối thiểu 16 px và box chỉ ôm phần nhìn thấy. Các quyết định cho ca khó được ghi dưới đây để đối chiếu.
  - `d19_037.jpg` và `d19_220.jpg` gán pickup là `car`, bỏ rơ-moóc. `d19_007.jpg` và `d19_047.jpg` bỏ phần rơ-moóc lưới che xe kéo vì không nhận diện chắc phần xe kéo.
  - `d19_084.jpg` bỏ hai xe buýt, gán các xe con và người còn nhìn thấy đủ kích thước. `d19_137.jpg` bỏ thiết bị bảng mũi tên công trường trên bánh xe vì không thấy cabin để xác định là xe thuộc lớp đích.
  - `d19_266.jpg` gán xe mở cốp là `car` và tách từng người cạnh xe, kể cả người bị che một phần.
  - Các xe quá nhỏ trong bốn ảnh test không có box được bỏ theo ngưỡng 16 px. Các vùng phản chiếu, lóe sáng và hình trên kính không được gán.

## 2. Kết quả từng phase

Bảng dưới đây lấy từ `results/summary.md`. Cả ba lượt đều được đánh giá trên cùng 30 ảnh test đã chốt.

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.667 | 0.796 | 0.772 | 0.784 | 0.867 | 0.364 | 0.769 |
| round0 | 20 | 0.740 | 0.886 | 0.772 | 0.825 | 0.887 | 0.683 | 0.651 |
| round1 | 35 | 0.789 | 0.887 | 0.851 | 0.869 | 0.930 | 0.667 | 0.771 |

## 3. Từng vòng active learning

Dùng số ảnh trong `selections/roundN.txt` làm mẫu số. Lấy số box từ `labels/roundN.edits.json`. Nếu còn ảnh chưa duyệt, ghi lý do.

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 63 giữ, 1 chỉnh, 0 đổi lớp, 7 thêm, 1 xóa | `d19_124.jpg` có điểm bất định cao nhất (0,9111). Model trả về 4 dự đoán ở ngưỡng 0,05. Độ tin cậy của ba dự đoán bất định nhất đều gần 0,5. |
| round2 | 15 / 15 | 39 giữ, 0 chỉnh, 0 đổi lớp, 9 thêm, 0 xóa | `d19_207.jpg` có điểm bất định 0,8028, cao nhất trong 15 ảnh được chọn. Một xe chỉ xuất hiện một phần ở mép trái ảnh. Đây có thể là một nguyên nhân khiến model khó nhận diện. |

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
