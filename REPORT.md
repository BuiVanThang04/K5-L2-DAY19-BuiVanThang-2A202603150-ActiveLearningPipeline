# Báo cáo Day 19 · Active learning

Đã đo baseline và train các vòng 0, 1, 2 trên Colab. Người học đã duyệt đủ 15 ảnh ở mỗi vòng 1 và 2. Khi nhập XML vòng 1, trợ lý AI bỏ một box `car` ôm rơ-moóc lưới ở giữa ảnh `d19_029.jpg` theo quy ước gán nhãn. Tập train cuối gồm 50 ảnh với 161 box. Tệp `models/final.pt` lấy từ vòng 2.

Nhãn test và vòng 0 được trợ lý AI tạo bằng quan sát ảnh, kiểm trên ảnh có box rồi import bằng công cụ của kit. Người học chưa rà độc lập các nhãn này. Trợ lý AI cũng hỗ trợ tổng hợp số liệu và đối chiếu các ví dụ lỗi dưới đây. Repo public hiện tại được giữ theo lựa chọn của người học, dù hướng dẫn bài mặc định yêu cầu repo private.

## 1. Dữ liệu

- **Weight khởi tạo** `yolo26n.pt` cho baseline và cả ba vòng train.
- **Số ảnh test và số box theo từng lớp** Đã duyệt 30/30 ảnh, gồm 101 box, với 83 `car`, 7 `truck` và 11 `pedestrian`. Bốn ảnh không có vật đạt tiêu chí là `d19_035.jpg`, `d19_068.jpg`, `d19_139.jpg` và `d19_267.jpg`. Test được chốt bằng `labels/test.xml` và `labels/test.sha256`, rồi commit trước mọi kết quả model.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do** Dùng `python tools/al.py init --seed 42` và giữ nguyên danh sách gợi ý. Thuật toán lấy luân phiên từ các đoạn ghi, tạo phân bố R01, R02, R03, R07, R08 và R09 mỗi đoạn 3 ảnh, R10 có 2 ảnh. Các ảnh cùng đoạn cách nhau ít nhất 3 giây. Cách chọn này giúp tập đầu bao phủ nhiều đoạn đường, điều kiện nắng, bóng râm, ngược sáng và cảnh giao lộ. Đã duyệt 20/20 ảnh, gồm 34 `car`, 4 `truck` và 4 `pedestrian`. Có 5 ảnh không có vật đạt tiêu chí, gồm `d19_039.jpg`, `d19_116.jpg`, `d19_155.jpg`, `d19_195.jpg` và `d19_278.jpg`.
- **Quy ước tôi tự thêm khi gán nhãn** Áp dụng hướng dẫn gốc, với box XYXY theo pixel trên ảnh 480 × 300, chiều cao tối thiểu 16 px và box chỉ ôm phần nhìn thấy. Các quyết định cho ca khó được ghi dưới đây để đối chiếu.
  - `d19_037.jpg` và `d19_220.jpg` gán pickup là `car`, bỏ rơ-moóc. `d19_007.jpg` và `d19_047.jpg` bỏ phần rơ-moóc lưới che xe kéo vì không nhận diện chắc phần xe kéo.
  - `d19_084.jpg` bỏ hai xe buýt, gán các xe con và người còn nhìn thấy đủ kích thước. `d19_137.jpg` bỏ thiết bị bảng mũi tên công trường trên bánh xe vì không thấy cabin để xác định là xe thuộc lớp đích.
  - `d19_266.jpg` gán xe mở cốp là `car` và tách từng người cạnh xe, kể cả người bị che một phần.
  - Các xe quá nhỏ trong bốn ảnh test không có box được bỏ theo ngưỡng 16 px. Các vùng phản chiếu, lóe sáng và hình trên kính không được gán.

## 2. Kết quả từng phase

Bảng dưới đây lấy từ `results/summary.md`. Cả bốn lượt đều được đánh giá trên cùng 30 ảnh test đã chốt.

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.667 | 0.796 | 0.772 | 0.784 | 0.867 | 0.364 | 0.769 |
| round0 | 20 | 0.740 | 0.886 | 0.772 | 0.825 | 0.887 | 0.683 | 0.651 |
| round1 | 35 | 0.789 | 0.887 | 0.851 | 0.869 | 0.930 | 0.667 | 0.771 |
| round2 | 50 | 0.827 | 0.896 | 0.851 | 0.873 | 0.934 | 0.774 | 0.773 |

## 3. Từng vòng active learning

Số ảnh được chọn lấy từ `selections/roundN.txt`. Số box giữ và sửa lấy từ `labels/roundN.edits.json`.

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 63 giữ, 1 chỉnh, 0 đổi lớp, 7 thêm, 1 xóa | `d19_124.jpg` có điểm bất định cao nhất (0,9111). Model trả về 4 dự đoán ở ngưỡng 0,05. Độ tin cậy của ba dự đoán bất định nhất đều gần 0,5. |
| round2 | 15 / 15 | 39 giữ, 0 chỉnh, 0 đổi lớp, 9 thêm, 0 xóa | `d19_207.jpg` có điểm bất định 0,8028, cao nhất trong 15 ảnh được chọn. Một xe chỉ xuất hiện một phần ở mép trái ảnh. Đây có thể là một nguyên nhân khiến model khó nhận diện. |

Model vòng 2 đã chọn thêm 15 ảnh và sinh 25 box gợi ý cho vòng 3 tự chọn.

## 4. Phân tích

- **So với baseline**, mAP50 tăng từ 0,667 lên 0,827. AP50 của `truck` tăng nhiều nhất, từ 0,364 lên 0,774. AP50 của `car` tăng từ 0,867 lên 0,934. Lớp `pedestrian` tăng ít nhất, từ 0,769 lên 0,773. Ở ngưỡng tin cậy 0,25, model vòng 2 tìm được 6/7 xe tải và 6/11 người đi bộ. Một số người trong ảnh chỉ rộng vài pixel, như ví dụ dưới đây.
- **Bỏ sót ở `d19_024.jpg`.** Nhãn test có một người đi bộ ở sát mép trái, rộng 9 px và cao 24 px. Vòng 2 không có dự đoán `pedestrian` nào cho ảnh này ở ngưỡng 0,25. Kích thước nhỏ và vùng nền tối có thể khiến người này khó tách khỏi nền.
- **Nhận nhầm ở `d19_070.jpg`.** Xe trắng bên phải mang thùng dụng cụ và được gán là `truck`. Model phát hiện đúng xe tải với độ tin cậy 0,4732, đồng thời tạo thêm một box `car` ở gần như cùng vị trí với độ tin cậy 0,2957. Phần đầu xe giống pickup có thể giải thích vì sao cả hai lớp cùng xuất hiện. Hai ví dụ được đối chiếu giữa ảnh gốc, `labels/test.xml` và `results/round2/test_predictions.csv`.
- **Cách chọn ảnh.** Vòng 0 lấy luân phiên từ bảy đoạn ghi. Sau khi duyệt, 5/20 ảnh vòng này trống, so với 0/15 ở vòng 1 và 2/15 ở vòng 2. Các lô do model chọn tập trung vào những cảnh nó phân vân. Trong hai lô này, người học bổ sung lần lượt 7 và 9 box mà model chưa gợi ý.

## 5. Giới hạn

- **Giới hạn phép đo.** Mỗi đoạn R04, R05 và R06 đóng góp 10 ảnh test. Các ảnh trong cùng đoạn có thể lặp lại cảnh đường và ánh sáng. Bộ test có 83 xe con nhưng chỉ có 7 xe tải và 11 người đi bộ. Chỉ một xe tải được tìm thấy thêm cũng làm recall của lớp này thay đổi khoảng 14 điểm phần trăm. Cần thêm ảnh từ các đoạn ghi khác để đánh giá mức cải thiện trên đường mới.
- **Quyết định dừng ở vòng 2.** Mình đã hoàn thành hai vòng active learning bắt buộc và muốn dành thời gian xem model còn sai ở đâu. Nếu có thêm hai giờ, mình sẽ rà các ảnh có người đi bộ nhỏ hoặc ở mép ảnh, vì ở ngưỡng tin cậy 0,25 model vẫn bỏ sót 5/11 người trong bộ test. Mình sẽ xem lại các ca bỏ sót rồi tìm những tình huống tương tự trong pool để bổ sung nhãn train.
