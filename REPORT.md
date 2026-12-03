# Báo cáo Day 19 · Active learning

Mình dùng YOLO để phát hiện xe con, xe tải và người đi bộ. Mình bắt đầu với 20 ảnh train, rồi ở mỗi vòng tiếp theo mình duyệt 15 ảnh mà model chọn. Sau vòng 2, tập train có 50 ảnh với 161 box. Trên cùng 30 ảnh test, mAP50 tăng từ 0,667 ở baseline lên 0,827. Model cuối của mình là `models/final.pt`, lấy từ vòng 2.

## 1. Dữ liệu

**Bộ test.** Ở phần test và vòng 0, mình dùng AI để gán nhãn, kiểm tra box trên ảnh và import XML bằng công cụ của bài. Mình chưa tự rà lại riêng hai bộ nhãn này. Bộ test đã chốt đủ 30 ảnh trước khi train. Nhãn và mã SHA-256 nằm trong `labels/test.xml` và `labels/test.sha256`, với commit riêng trước khi có kết quả model.

Bộ test có 101 box, gồm 83 `car`, 7 `truck` và 11 `pedestrian`. Bốn ảnh `d19_035.jpg`, `d19_068.jpg`, `d19_139.jpg` và `d19_267.jpg` để trống vì các xe nhìn thấy đều quá nhỏ để gán.

**20 ảnh đầu tiên.** Ở vòng 0, mình giữ danh sách gợi ý từ lệnh `python tools/al.py init --seed 42`. Mình chọn cách này để có cả cảnh nắng, bóng râm, ngược sáng và giao lộ ngay từ vòng đầu. Công cụ lấy luân phiên từ bảy đoạn ghi. Các đoạn R01, R02, R03, R07, R08 và R09 có 3 ảnh mỗi đoạn, còn R10 có 2 ảnh. Hai ảnh trong cùng đoạn cách nhau ít nhất 3 giây.

Cả 20 ảnh đều đã duyệt, với 34 box `car`, 4 `truck` và 4 `pedestrian`. Có 5 ảnh trống là `d19_039.jpg`, `d19_116.jpg`, `d19_155.jpg`, `d19_195.jpg` và `d19_278.jpg`.

**Các ca khó khi gán nhãn.** Mình theo quy ước của bài. Box dùng tọa độ XYXY theo pixel trên ảnh 480 × 300, cao ít nhất 16 px và chỉ ôm phần nhìn thấy. Mình ghi lại vài trường hợp để dùng cùng một cách gán giữa các vòng.

- Ở `d19_037.jpg` và `d19_220.jpg`, pickup mang nhãn `car`, còn rơ-moóc được bỏ qua. Ở `d19_007.jpg` và `d19_047.jpg`, khung lưới che xe kéo đến mức khó xác định loại xe nên phần này để trống.
- Ở `d19_084.jpg`, hai xe buýt nằm ngoài ba lớp của bài. Nhãn chỉ gồm những xe con và người còn nhìn rõ, đủ kích thước. Ở `d19_137.jpg`, bảng mũi tên công trường có bánh nhưng không thấy cabin nên cũng bỏ qua.
- Ở `d19_266.jpg`, xe đang mở cốp vẫn mang nhãn `car`. Mỗi người đứng cạnh xe có một box riêng, kể cả người bị che một phần.
- Với vùng phản chiếu trên kính hoặc chỗ bị lóe sáng, mình giữ quy ước bỏ qua.

Mình giữ repo ở chế độ public. Hướng dẫn nộp bài mặc định yêu cầu repo private.

## 2. Kết quả từng phase

Mình dùng cùng weight khởi tạo `yolo26n.pt` cho baseline và các vòng 0, 1, 2 trên Colab. Cả bốn lượt đều đo trên bộ test đã chốt. Bảng dưới đây lấy từ `results/summary.md`.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.667 | 0.796 | 0.772 | 0.784 | 0.867 | 0.364 | 0.769 |
| round0 | 20 | 0.740 | 0.886 | 0.772 | 0.825 | 0.887 | 0.683 | 0.651 |
| round1 | 35 | 0.789 | 0.887 | 0.851 | 0.869 | 0.930 | 0.667 | 0.771 |
| round2 | 50 | 0.827 | 0.896 | 0.851 | 0.873 | 0.934 | 0.774 | 0.773 |

Mình dùng AP50 để so từng lớp ở ngưỡng IoU 0,50 và mAP50 để xem kết quả chung. mAP50 là trung bình AP50 của các lớp có nhãn trong bộ test. Nếu một lớp không có nhãn test thì AP50 của lớp đó sẽ hiện dấu `–`.

## 3. Từng vòng active learning

Ở vòng 1 và 2, mình mở từng ảnh model chọn, soát box gợi ý, bổ sung vật còn thiếu rồi đánh dấu đã duyệt. Mình dùng danh sách trong `selections/roundN.txt` và thống kê trong `labels/roundN.edits.json` để ghi lại số ảnh và số box của mỗi vòng.

| Vòng | Ảnh mình đã duyệt / ảnh được chọn | Giữ | Chỉnh box | Đổi lớp | Thêm | Xóa |
|---|---:|---:|---:|---:|---:|---:|
| round1 | 15 / 15 | 63 | 1 | 0 | 7 | 1 |
| round2 | 15 / 15 | 39 | 0 | 0 | 9 | 0 |

Ở vòng 1, `d19_124.jpg` có điểm bất định cao nhất (0,9111). Model đưa ra 4 dự đoán ở ngưỡng tin cậy 0,05. Ba dự đoán mà model phân vân nhất đều có độ tin cậy gần 0,5. Khi nhập XML vòng này, mình có nhờ AI kiểm tra lại. AI bỏ một box `car` ôm rơ-moóc lưới ở giữa ảnh `d19_029.jpg` theo quy ước của bài.

Ở vòng 2, `d19_207.jpg` có điểm bất định cao nhất trong 15 ảnh được chọn (0,8028). Mép trái ảnh chỉ lộ một phần chiếc xe. Mình nghĩ đây có thể là một lý do khiến model khó nhận diện. Sau vòng này, model chọn thêm 15 ảnh với 25 box gợi ý cho vòng 3 tự chọn.

## 4. Phân tích

So với baseline, lớp cải thiện rõ nhất là `truck`. AP50 tăng từ 0,364 lên 0,774. Với `car`, AP50 tăng từ 0,867 lên 0,934. Riêng `pedestrian` chỉ nhích từ 0,769 lên 0,773. Ở ngưỡng tin cậy 0,25, model cuối tìm được 6/7 xe tải nhưng chỉ tìm được 6/11 người đi bộ. Vì vậy, dù mAP50 chung tăng qua từng vòng, người đi bộ vẫn là lớp mình muốn xem kỹ hơn.

Mình dùng AI hỗ trợ tổng hợp số liệu và đối chiếu ảnh gốc với `labels/test.xml` và `results/round2/test_predictions.csv`. Hai lỗi ở vòng 2 giúp mình thấy rõ model đang vướng ở đâu.

- **Bỏ sót người ở `d19_024.jpg`.** Sát mép trái ảnh có một người đi bộ, box nhãn chỉ rộng 9 px và cao 24 px. Ở ngưỡng 0,25, model không đưa ra box `pedestrian` nào trên ảnh này. Mình nghĩ người này dễ bị bỏ sót vì quá nhỏ và đứng trên nền tối.
- **Gán hai lớp cho cùng một xe ở `d19_070.jpg`.** Xe trắng bên phải có thùng dụng cụ nên nhãn test là `truck`. Model bắt đúng xe với độ tin cậy 0,4732 nhưng vẽ thêm một box `car` gần như trùng vị trí với độ tin cậy 0,2957. Nhìn phần đầu xe khá giống pickup, mình hiểu vì sao model có thể nhầm hai lớp ở ca này.

Cách chọn ảnh cũng cho kết quả khác nhau. Trong 20 ảnh đầu lấy từ bảy đoạn ghi, có 5 ảnh trống. Khi model chọn những cảnh nó còn phân vân, vòng 1 có 0/15 ảnh trống và vòng 2 có 2/15. Dù ảnh đã có nhãn gợi ý, mình vẫn tìm được thêm 7 box ở vòng 1 và 9 box ở vòng 2. Với mình, đó là lý do cần nhìn lại cả ảnh khi duyệt.

## 5. Giới hạn

Bộ test của mình chỉ có 30 ảnh, chia đều cho ba đoạn R04, R05 và R06. Các ảnh trong cùng đoạn có thể lặp lại cảnh đường và điều kiện ánh sáng. Số lượng từng lớp cũng lệch nhau. Với 7 xe tải, chỉ cần bắt đúng thêm một xe là recall của lớp này đã thay đổi khoảng 14 điểm phần trăm. Vì vậy, mình muốn thử trên các đoạn đường khác trước khi kết luận model cũng cải thiện tương tự ở cảnh mới.

Mình dừng ở vòng 2 vì đã hoàn thành hai vòng active learning bắt buộc và muốn dành thời gian xem model còn sai ở đâu. Nếu có thêm hai giờ, mình sẽ ưu tiên các ảnh có người đi bộ nhỏ hoặc ở mép ảnh. Ở ngưỡng 0,25, model vẫn bỏ sót 5/11 người trong bộ test. Mình sẽ xem lại các ca bỏ sót rồi tìm những cảnh tương tự trong pool để bổ sung nhãn train.
