# Nhật ký tiến độ

## Giai đoạn 0 · 2026-11-21

**Trạng thái** — Hoàn tất kiểm tra dữ liệu, pytest và MySQL. MediaPipe đã phát hiện landmark trên 20/20 ảnh mẫu và xuất 6/6 PNG sau khi người dùng tắt Smart App Control.

### Tệp và thư mục đã tạo

- `config.yaml`, `requirements.txt`, `.env.example`, `.gitignore` và `README.md`.
- `src/config.py` để đọc cấu hình và quy đổi đường dẫn từ thư mục gốc.
- `scripts/check_dataset.py` để kiểm tra bộ ảnh và chạy thêm phép thử landmark với `--landmarks`.
- `scripts/check_mysql.py` để báo phiên bản server, driver, charset mặc định và collation của `cbir_faces`.
- `tests/test_stage0.py` cho ba kiểm thử đơn vị.
- Khung `db/`, `models/`, `src/features/`, `src/viz/`, `outputs/queries/`, `outputs/eval/` và `outputs/diagrams/`.

### Kết quả kiểm tra

| Kiểm tra | Kết quả |
| --- | --- |
| Tên, giải mã và kích thước ảnh bằng System.Drawing của Windows | 1.500/1.500 ảnh được giải mã, đủ tên từ `1.jpg` đến `1500.jpg` và đều 224 × 224. Thiếu 0, tên ngoài danh sách 0, lỗi đọc 0, sai kích thước 0. Tổng dung lượng 26.010.133 byte (24,81 MiB). |
| `python -m compileall -q scripts src tests` | Đạt. |
| `python -m unittest discover -s tests -v` | 3/3 đạt với bộ giải mã và detector giả lập ở các test liên quan. |
| `python -m pytest` | Đã chạy bằng `.venv`, lỗi `No module named pytest`. |
| Lệnh Python kiểm tra ảnh và landmark | Dừng ở `No module named 'yaml'`. `.venv` dùng Python 3.14.7 và chưa có các thư viện dự án. |
| MediaPipe trên ảnh thật | Chưa có số ảnh phát hiện trong mẫu 20 và chưa có PNG. Model `models/face_landmarker.task` chưa có. |
| MySQL | Lệnh dừng ở `No module named 'yaml'` trước bước kết nối. Tệp `.env` chưa có. Windows ghi nhận cổng 3306 đang lắng nghe. Phiên bản server, phiên bản driver thực tế và charset database còn chờ xác minh qua driver. |

### Giả định và phần còn lại

- Giữ Python 3.14.7 của `.venv` hiện có. Các thư viện trực tiếp được ghim, với nhánh phiên bản riêng cho NumPy, SciPy và scikit-image trên Python 3.10. Bộ ghim còn chờ kiểm chứng bằng cài đặt thực tế.
- Chọn `mediapipe==0.10.31` và `mp.tasks.vision.FaceLandmarker` ở chế độ `IMAGE`, tối đa một mặt mỗi ảnh. Seed mặc định là 42. Lấy 20 ảnh khác nhau trong tập ảnh hợp lệ và lưu tối đa 6 ảnh phát hiện thành công đầu tiên. Tải model float16 phiên bản 1 thủ công theo README.
- Dung lượng báo cáo tính trên các tệp hiện có mang tên hợp lệ, kể cả ảnh hỏng và ảnh sai kích thước. Kiểm tra thực tế giai đoạn này dùng bộ giải mã Windows vì thiếu các gói Python.
- Lệnh MySQL chỉ chấp nhận database `cbir_faces`, dùng tài khoản từ `.env` và truy vấn chỉ đọc. Phiên bản MySQL Server 26.7.0 là thông tin do người dùng cung cấp. Bản ghim `mysql-connector-python==26.7.0` là phiên bản thư viện của dự án.
- Việc xác minh còn lại gồm chạy CLI với OpenCV, chạy `pytest`, thực hiện phép thử MediaPipe và sinh đủ 6 PNG, sau đó kiểm tra kết nối và charset mặc định của MySQL. Lệnh cài thư viện, vị trí đặt model và cách tạo `.env` có trong README.

### Xác minh lại sau khi cài thư viện và model

- Cài thành công các phiên bản đã ghim trong `requirements.txt` vào `.venv` Python 3.14.7. Tải model Google Face Landmarker float16 phiên bản 1 vào `models/face_landmarker.task` (3.758.596 byte).
- `pip check` báo `mediapipe 0.10.31 is not supported on this platform`. Wheel tải về có tên `py3-none-win_amd64`, nhưng metadata `WHEEL` bên trong khai báo `Tag: cp39-cp39-linux_x86_64`.
- CLI OpenCV giải mã 1.500/1.500 ảnh đúng tên và kích thước 224 × 224, tổng 26.010.133 byte. `pytest -q` đạt 3/3.
- MediaPipe 0.10.31 đã chọn 20 ảnh theo seed 42. Khi khởi tạo Face Landmarker, Windows trả về `[WinError 4551] An Application Control policy has blocked this file`. Nhật ký Code Integrity xác nhận `libmediapipe.dll` bị chặn vì yêu cầu ký của chính sách. Chưa có số phát hiện thật và chưa sinh PNG.
- Đã xác minh kết nối chỉ đọc tới `cbir_faces`. MySQL Server và driver đều là 26.7.0. Charset mặc định là `utf8mb4` và collation là `utf8mb4_unicode_ci`.

## Giai đoạn 1 · 2026-11-21

**Trạng thái** — Hoàn tất. Đã trích đủ bốn nhóm đặc trưng trên 1.500/1.500 ảnh, có thống kê R1–R5 và 30 PNG kiểm tra hình học.

### Tệp thay đổi

- Thêm `src/preprocess.py`, `src/features/{color,texture,shape,geometry}.py` và `src/extract_all.py`.
- Thêm `scripts/check_features.py`, `src/viz/geometry_check.py` và `tests/test_stage1.py`.
- Bổ sung cấu hình chỉ số landmark và thư mục kiểm tra hình học vào `config.yaml`. `scripts/check_dataset.py` dùng chung bộ đọc ảnh và hàm khởi tạo Face Landmarker.

### Kiểm tra

- `.\.venv\Scripts\python.exe -m pytest -q` đạt 17/17. LBP khớp từng pixel với `skimage.feature.local_binary_pattern` trên `1.jpg`, `229.jpg`, `52.jpg`, `564.jpg`, `1310.jpg`. Kiểm thử cũng đối chiếu Gabor và HOG với scikit-image, kiểm tra tổng histogram từng kênh, miền HSV, ảnh đen/trắng, công thức hình học, JSON tọa độ và mã hóa ảnh minh họa với landmark tổng hợp.
- `.\.venv\Scripts\python.exe -m scripts.check_features` đã trích đặc trưng cho 1.500/1.500 ảnh, không ghi MySQL. Lệnh trả mã 1 vì phần kiểm tra hình học và PNG chưa hoàn tất.

| Nhóm | Số chiều kỳ vọng | Quan sát trên 1.500 ảnh | Unit test |
| --- | ---: | ---: | ---: |
| Color | 96 | 96 | 96 |
| Texture | 260 | 260 | 260 |
| Shape | 1424 | 1424 | 1424, gồm HOG 1296 |
| Geometry | 5 | Chưa đo được | 5 với landmark tổng hợp |

MediaPipe 0.10.31, API `mp.tasks.vision.FaceLandmarker`, vẫn trả `[WinError 4551] An Application Control policy has blocked this file`. Có 1.500 ảnh chưa được đánh giá landmark. Tỷ lệ `landmark_ok` và danh sách `landmark_ok=0` đều chưa xác định. Thư mục `outputs/diagrams/geometry_check/` có 0/30 PNG.

| Tỷ lệ | Min | Max | Mean | Std |
| --- | --- | --- | --- | --- |
| R1 | N/A | N/A | N/A | N/A |
| R2 | N/A | N/A | N/A | N/A |
| R3 | N/A | N/A | N/A | N/A |
| R4 | N/A | N/A | N/A | N/A |
| R5 | N/A | N/A | N/A | N/A |

### Giả định và đối chiếu đặc tả

- Dùng LBP `nri_uniform` để giữ 59 bin với P=8, nội suy song tuyến tính và đệm 0 ở biên theo quy ước của scikit-image. LBP dùng ảnh xám BT.601 làm tròn về uint8.
- Gabor dùng phần thực của bộ lọc, đầu vào xám chia 255 và biên phản xạ. Edge Histogram dùng hướng 0–180° và chuẩn hóa L1 theo ô. HOG dùng gradient tích hợp của `skimage.feature.hog` cho cấu hình 9 bin, cell 32 × 32, block 2 × 2 và stride 1 cell.
- Đã đối chiếu chu trình contour mắt và face-oval với `FaceLandmarksConnections` trong gói 0.10.31. `W_f` là độ chênh hoành độ 234–454. `H_f` là đoạn 10–152 trên face-oval. `D_eyes`, `W_m` và `H_n` là khoảng cách Euclid giữa các cặp điểm đo. Đối chiếu vị trí trên ảnh thật còn chờ DLL. [Sơ đồ đánh số của Face Landmarker](https://storage.googleapis.com/mediapipe-assets/documentation/mediapipe_face_landmark_fullsize.png)
- Khi không có landmark hợp lệ, `extract_all()` cảnh báo và dùng trung bình hình học nếu caller cung cấp. Khi chưa có trung bình thực nghiệm, giá trị geometry để trống. Số chiều đã đo đều khớp đặc tả.

### Kết quả chạy lại sau khi người dùng tắt Smart App Control

- `scripts.check_dataset --landmarks` chạy thành công với MediaPipe 0.10.31, API `mp.tasks.vision.FaceLandmarker` ở chế độ `IMAGE`. Phát hiện 20/20 ảnh mẫu và xuất 6/6 tệp `outputs/diagrams/landmark_check_*.png`.
- `scripts.check_features` hoàn tất với mã thoát 0. Trích đủ bốn nhóm cho 1.500/1.500 ảnh, không ghi MySQL. Số chiều đo trên ảnh thật lần lượt là **96/260/1424/5**, đều khớp kỳ vọng.
- `landmark_ok=1` là **1.500/1.500 (100%)**. Danh sách ảnh `landmark_ok=0` rỗng.
- Đã kiểm tra đủ 30 PNG đọc được tại `outputs/diagrams/geometry_check/`. Hai ảnh kiểm tra trực quan là `1008.png` và `1114.png`. Cả hai vẽ `H_f` từ điểm 10 trên trán tới điểm 152 ở cằm.
- `pytest -q` đạt 17/17. Lần chạy lại không đổi mã trích đặc trưng hoặc phiên bản thư viện.

| Tỷ lệ | Min | Max | Mean | Std |
| --- | ---: | ---: | ---: | ---: |
| R1 | 0.791897 | 1.469313 | 1.011464 | 0.046988 |
| R2 | 0.416362 | 0.517752 | 0.464419 | 0.016448 |
| R3 | 0.278130 | 0.569544 | 0.429216 | 0.057080 |
| R4 | 0.176118 | 0.357148 | 0.293806 | 0.019936 |
| R5 | 0.000680 | 0.030994 | 0.017252 | 0.004508 |

## Giai đoạn 2 · 2026-11-21

**Trạng thái** — Hoàn tất. MySQL `cbir_faces` chứa 1.500 ảnh, 6.000 vector thô và 1.500 bản ghi hình học. Đã chạy cả lệnh mặc định lẫn `--rebuild` trên toàn bộ dữ liệu.

### Tệp và quy ước

- `db/schema.sql` tạo 7 bảng InnoDB/utf8mb4 và điền 11 hàng metadata. Chỉ số bắt đầu từ 0, bao gồm cả hai đầu. RGB 0–47, HSV 48–95, LBP 0–235, Gabor 236–259, EdgeHist 0–127, HOG 128–1423 và R1–R5 lần lượt là 0–4.
- `src/database.py` cung cấp FeatureDB, dùng `.env`, tham số SQL, context manager, `executemany`, vector float32 little-endian trong MEDIUMBLOB và khóa ngoại. ID tự tăng áp dụng cho `images` và `query_log`. Các bảng còn lại dùng khóa đơn hoặc khóa ghép theo đặc tả.
- `scripts/build_index.py` trích theo thứ tự ID ảnh, ghi mỗi lô 100 ảnh trong một giao dịch và giữ ID khi cập nhật cùng filename. `--rebuild` dọn bản ghi cũ vắng trong tập đã trích sau khi ghi các lô. Trường hợp thiếu landmark dùng trung bình từ các ảnh đo được của chính lượt dựng, lưu tọa độ NULL và giữ `landmark_ok=0`. Nếu cả lượt không có geometry hợp lệ, lệnh dừng trước khi ghi chỉ mục.
- `db/verify_index.sql` và `scripts/verify_index.py` kiểm tra dữ liệu đã lưu, phát hiện NaN/Inf trực tiếp trên BLOB bằng bit số mũ IEEE-754 và báo dung lượng. `tests/test_stage2.py` kiểm tra insert, upsert, get_matrix, get_by_id, phát hiện NaN/Inf và bù geometry. Dữ liệu test ghi vào MySQL được rollback.
- `docs/architecture.md` có ERD Mermaid. `README.md` có cách dựng và kiểm chứng. `config.yaml` bổ sung đường dẫn SQL kiểm chứng. `src/config.py` và `scripts/check_mysql.py` dùng chung logic đọc thông tin kết nối.
- `features_norm` tham chiếu cặp khóa của vector thô. Dựng chỉ mục vô hiệu hóa dữ liệu chuẩn hóa đã có vì Min-Max phụ thuộc toàn bộ tập ảnh. Giai đoạn này tạo bảng chuẩn hóa và nhật ký truy vấn để dùng về sau. Cú pháp alias trong upsert yêu cầu MySQL từ **8.0.19**. Kiểm thử thực hiện trên MySQL **26.7.0**.

### Kết quả trên MySQL thật

| Nhóm | Số vector | Min/Max số chiều | Byte vector |
| --- | ---: | ---: | ---: |
| Color | 1.500 | 96/96 | 576.000 |
| Texture | 1.500 | 260/260 | 1.560.000 |
| Shape | 1.500 | 1424/1424 | 8.544.000 |
| Geometry | 1.500 | 5/5 | 30.000 |

- Không có ảnh bị bỏ qua. 1.500/1.500 ảnh có landmark. Số nhóm thiếu hoặc sai chiều, số giá trị NaN/Inf và số bản ghi hình học sai đều là 0.
- Payload vector là **10.710.000 byte**. MySQL ước tính dữ liệu và chỉ mục InnoDB **19.333.120 byte**. Dung lượng được cấp trên đĩa cho các tablespace riêng của `cbir_faces` là **35.389.440 byte (33,75 MiB)**.
- So sánh trước và sau `--rebuild` cho kết quả **5/5 SHA-256 khớp tuyệt đối**, gồm bốn nhóm vector và ảnh/kích thước/cờ landmark/R1–R5/JSON. Kiểm chứng so sánh nội dung và ID. Timestamp không nằm trong dấu vân tay.
- `pytest -q` đạt **20/20**. `compileall` đạt. Cả hai lần dựng và cả hai lần xác minh SQL đều trả mã 0.

## Giai đoạn 3 · 2026-11-21

**Trạng thái** — Hoàn tất Min-Max, truy vấn Top-5, QueryTrace, CLI và đánh giá cân thang sơ bộ.

### Tệp và quy ước

- `src/normalizer.py` fit từ ma trận thô của CSDL, ghi `norm_stats` và `features_norm` trong một giao dịch. Query dùng cùng tham số và clip về [0,1]. Chiều không đổi luôn trả 0 và không cộng vào bộ đếm clip. Thêm truy cập bảng chuẩn hóa và `query_log` vào `src/database.py`.
- `src/similarity.py` tính Euclid bằng NumPy cho từng nhóm, dùng trọng số tổng bằng 1 và sắp xếp theo `D_total`, rồi theo `image_id` nếu hòa. Trường `D_color`, `D_texture`, `D_shape`, `D_geometry` trong Top-5 là khoảng cách sau cân thang thực sự dùng để xếp hạng.
- `src/explain.py` lưu ảnh gốc và ảnh tiền xử lý, landmark và số đo, vector truy vấn trước/sau Min-Max, tham số Min-Max, số chiều clip, các khoảng cách và đóng góp của cả 1.500 ảnh, Top-10 và Top-5. `exclude_self` loại ảnh theo đường dẫn khi xếp hạng và giữ hàng khoảng cách đó trong trace.
- `scripts/query_cli.py` in Top-5, ghi log và in bảng hạng 1 với `--explain`. `d_total_json` chứa hai mảng song song `image_ids` và `D_total`. `README.md` có lệnh chạy.
- `sqrt_dim` là mặc định. `median` dùng trung vị khoảng cách theo nhóm của truy vấn hiện tại, bỏ cặp tự khớp đã nhận diện. Nếu trung vị bằng 0 hoặc không có mẫu thì dùng √n. Đây là quy ước được chọn vì đặc tả chưa định nghĩa cách lấy trung vị.
- `tests/test_stage3.py` kiểm tra Min-Max, clip, chiều hằng, trọng số, scaling, tự khớp, thứ tự, tái lập và geometry trung bình. Giao diện và các tệp xuất B1–B5 thuộc phần trình bày ở giai đoạn sau.

### Kết quả

- MySQL có **1.785** hàng Min-Max và **6.000** vector chuẩn hóa. Các ma trận đọc lại đều hữu hạn và có giá trị trong [0,1].
- `pytest -q` đạt **25/25**. `compileall` đạt. CLI xác nhận `1310.jpg` đứng hạng 1 với `D_total=0`. CLI giải thích truy vấn `229.jpg --exclude-self` cho hạng 1 `202.jpg` với `D_total=0.128479974`, trùng lượt thử mẫu.
- `query_log` có 9 bản ghi gồm 7 truy vấn báo cáo và 2 lượt kiểm tra CLI, mỗi bản ghi chứa 5 kết quả và 1.500 khoảng cách. Hai ảnh biến đổi được lưu trong `outputs/queries/stage3_examples/` và đều tìm được ảnh nguồn ở hạng 1.
- [Báo cáo riêng](stage3_results.md) có bảng Top-5 của 7 truy vấn và phân bố 10.495 cặp/nhóm. Chia √n giảm tỷ lệ giữa trung vị lớn nhất và nhỏ nhất từ **27,74×** xuống **1,64×**.

## Giai đoạn 4 · 2026-11-21

**Trạng thái** — Hoàn tất hiển thị B1–B5 và xuất kết quả trung gian cho yêu cầu 2b.

### Tệp và quy ước

- `src/explain.py` mở rộng QueryTrace để giữ dữ liệu minh họa và cung cấp một hàm dựng bảng tính dùng chung cho B4, console và CSV. Nhận xét tự động dựa trên nhóm có khoảng cách cân thang nhỏ nhất và lớn nhất của từng ảnh.
- `src/preprocess.py`, `src/features/{texture,shape}.py` và `src/extract_all.py` giữ map LBP, đáp ứng Gabor, Sobel, histogram cạnh và ảnh HOG từ lần trích thực tế. `src/similarity.py` tách chuẩn bị truy vấn khỏi xếp hạng. Cả hai thang đo được tính sẵn để đổi trọng số chỉ cập nhật đóng góp, tổng và xếp hạng.
- `src/viz/intermediate.py` vẽ, lập bảng và xuất 12 mục đánh số gồm 17 tệp theo tên đặc tả. JSON giữ toàn bộ vector chuẩn hóa, ID, trọng số và hệ số chia để kiểm chứng độc lập. File demo `12_trace.json` khoảng 50,31 MiB. CSV xuất UTF-8 BOM. Biểu đồ dùng DejaVu Sans và đã kiểm tra dấu tiếng Việt.
- `app.py` hiển thị Top-5 và năm tab B1–B5, có các tab con của B2, selectbox B4, tải PNG/CSV theo bước và ZIP. Cache ma trận bằng `st.cache_resource`, cache chuẩn bị theo SHA-256 của ảnh. Ảnh tải lên được nhận diện để loại chính nó theo nội dung byte. Trọng số không hợp lệ vô hiệu hóa tìm kiếm. Query thiếu điểm mốc được cảnh báo và vẫn dùng trung bình hình học.
- `scripts/demo_query.py` chọn ảnh theo seed, crop giữa bằng hệ số cấu hình, in bảng tính hạng 1 và xuất đủ bộ. `scripts/query_cli.py` cũng xuất bộ trung gian. `config.yaml` thêm kích thước cache và tỷ lệ crop. `README.md` thêm hướng dẫn UI và demo.

### Kết quả

- `pytest -q` đạt **30/30**. `tests/test_stage4.py` xác nhận 17 tệp phủ đủ mục 01–12, tổng đóng góp khớp `D_total` dưới 1e-6, JSON tái tạo thứ hạng Top-5, hạng 1 của B4 khớp CSV và ZIP có đủ bộ tệp.
- AppTest nhập ảnh bằng dữ liệu ảnh thật, bấm tìm kiếm và xác nhận cả năm tab xuất hiện. Sau khi đổi trọng số, điểm xếp hạng thay đổi, tổng số lần trích đặc trưng vẫn là **1** và tổng số lần tính Euclid vẫn là **4**.
- `streamlit run app.py --server.headless true` trả HTTP 200 ở điểm kiểm tra sức khỏe và tiến trình thử đã được dừng.
- Demo lấy `1310.jpg`, crop giữa còn 213 × 213 và resize về 224 × 224. Top-1 là `1310.jpg` với `D_total=0.044542982` và `similarity=0.957356487`. Console đã in bảng hạng 1 và liệt kê toàn bộ file trong `outputs/queries/stage4_demo/`. Ảnh đầu vào là `outputs/queries/stage4_demo_input.png`.

## Giai đoạn 5 · 2026-11-21

**Trạng thái** — Hoàn tất đánh giá trên chỉ mục 1.500 ảnh. Kết quả chi tiết ở [docs/evaluation.md](evaluation.md).

- `scripts/run_eval.py` sinh bảy điều kiện thuộc năm nhóm biến đổi cho 200 ảnh seed 42. Mỗi biến thể được trích một lần rồi chấm trên 12 cấu hình. Bốn cấu hình chính là đề xuất √n, đồng đều √n, đề xuất median và đề xuất khoảng cách thô. Tám cấu hình còn lại gồm chỉ dùng một nhóm và lần lượt bỏ một nhóm.
- `src/viz/evaluation.py` tạo hai biểu đồ cột, 15 lưới định tính và sáu lưới phân tích ca. `outputs/eval/` lưu các bảng CSV, thông số hiệu năng, 10 lưới ảnh trong CSDL và năm lưới ảnh biến đổi ngoài chỉ mục. Năm ảnh ngoài là ảnh tổng hợp từ nguồn nằm ngoài mẫu 200. Chọn riêng sáu ca có nguồn xác định để kiểm tra số đo từng nhóm.
- `src/similarity.py` tách đo thời gian trích đặc trưng khỏi tính khoảng cách và xếp hạng, giữ hành vi truy vấn. `src/database.py` bổ sung đọc số byte tablespace. `config.yaml` giữ thiết lập biến đổi và số mẫu. `README.md` có lệnh chạy lại.
- Cấu hình mặc định đạt **Top-1 91,57%, Top-5 96,00%, MRR 0,9356** trên 1.400 truy vấn. Nhiễu Gauss có Top-1 44,50% và Top-5 72,00%. Ba trường hợp thiếu landmark vẫn được tính với geometry trung bình. Trong 12 cấu hình, bỏ kết cấu đạt Top-1 99,21%, Top-5 100,00%, MRR 0,9958. Trọng số vận hành giữ theo đặc tả.
- So với năm ảnh ngẫu nhiên trên cùng 200 truy vấn nội tại, Top-5 có sai khác trung bình thấp hơn cho độ sáng, tông màu, R1 và độ tương phản. Dùng trung bình ± độ lệch chuẩn mẫu và chênh lệch ghép cặp.
- Thời gian trung bình/p95 trích đặc trưng là **86,52/141,72 ms**. Tìm kiếm trong RAM trên 1.500 ảnh là **18,65/25,51 ms**. Tablespace MySQL trên đĩa là **57,00 MiB**.
- `pytest -q` đạt **35/35**. `compileall` đạt. Chạy đánh giá trả mã 0. Đối chiếu CSV xác nhận 1.400 lượt, đúng 12 cấu hình, 15 lưới định tính và 3 ca tốt + 3 ca xấu. Đã xem hai biểu đồ và cả sáu lưới phân tích để kiểm tra dấu tiếng Việt và mô tả trực quan.

## Giai đoạn 6 · 2026-11-21

**Trạng thái** — Hoàn tất tài liệu và chạy lại từ đầu trong venv mới.

### Tài liệu hoàn thiện

- `docs/architecture.md` có hai sơ đồ khối Mermaid, bảng module, quy trình offline/online, ERD 7 bảng và mục đối chiếu báo cáo gốc Nhóm 28 (mục 2.2.1–2.7, trang 8–12). Mục đối chiếu nêu rõ chia √n, kích thước lưới, cách tính R1–R5 và xử lý landmark lỗi.
- `outputs/diagrams/architecture.png` là bản ghép 2.512 × 1.104 pixel dựng bằng Matplotlib với nhãn từ hai sơ đồ Mermaid. Đã mở ảnh để kiểm tra dấu tiếng Việt và bố cục.
- `docs/modules.md` ghi hàm, tham số và ví dụ vào/ra theo lượt demo thật. `docs/pipeline.md` trình bày cùng lượt từ số đo và vector tới Min-Max, phép cộng có trọng số và Top-5. Đã kiểm tra liên kết tương đối và đối chiếu ERD với schema.
- `README.md` sắp lại thứ tự tạo venv, cài gói, chuẩn bị ảnh/model/MySQL, dựng chỉ mục, fit Min-Max, chạy CLI và Streamlit, kiểm thử, đánh giá.

### Môi trường kiểm chứng

- Tạo một `.venv` mới trong bản sao kiểm chứng, Python 3.14.7 x64 với `include-system-site-packages=false`. Cài lại đầy đủ `requirements.txt` qua pip cache. Dùng lại 1.500 ảnh, model có sẵn và kết nối `cbir_faces` đang chạy. Tệp thông tin kết nối gốc được tham chiếu từ cấu hình bản sao. Giữ nguyên `.venv` và kết quả đánh giá trong thư mục dự án.
- `pip check` vẫn báo wheel MediaPipe 0.10.31 khai báo nền tảng Linux trong metadata, như Giai đoạn 0. Face Landmarker trong venv mới chạy được trên Windows và phát hiện 20/20 ở phép thử mẫu.

### Kết quả chạy lại

| Lệnh hoặc phép kiểm | Kết quả |
| --- | --- |
| `pip install -r requirements.txt` | Cài thành công trong venv sạch. |
| `scripts.check_dataset`, `scripts.check_dataset --landmarks`, `scripts.check_mysql` | 1.500/1.500 ảnh hợp lệ. 20/20 mẫu có landmark và xuất 6 PNG. MySQL Server và driver 26.7.0, charset utf8mb4. |
| `scripts.build_index --rebuild`, `scripts.verify_index` | Ghi 1.500 ảnh và 6.000 vector, 0 ảnh lỗi. SQL báo 0 nhóm thiếu/sai chiều, 0 NaN/Inf và 0 bản ghi geometry lỗi. Cả năm SHA-256 của vector và hình học khớp Giai đoạn 2. |
| `src.normalizer` | Fit và lưu Min-Max cho 1.500 ảnh × 4 nhóm. |
| CLI với `229.jpg --exclude-self --explain`, `scripts.demo_query` | CLI trả `202.jpg` hạng 1, `D_total=0.128479974`. Demo trả `1310.jpg` hạng 1, `D_total=0.044542982`. Mỗi lệnh xuất 17 tệp. CSV số đo, bảng khoảng cách và bảng Top-10 của demo khớp từng byte với lượt dùng để viết tài liệu. |
| `streamlit run app.py --server.headless true` | Điểm kiểm tra sức khỏe trả HTTP 200. Tiến trình thử đã dừng và cổng kiểm thử đã hết listener. |
| `scripts.run_eval` | Hoàn tất 1.400 truy vấn. Top-1 91,57%, Top-5 96,00%, MRR 0,9356. Sáu CSV định lượng/định tính có SHA-256 trùng Giai đoạn 5. Có đủ 15 lưới định tính và sáu lưới ca. |
| `pytest -q` | **35/35** đạt trong 93,99 giây, mã thoát 0. |

### Cập nhật MediaPipe sau Giai đoạn 6

- Nâng `mediapipe` từ 0.10.31 lên 0.10.32. Wheel Windows x64 mới ghi `Tag: py3-none-win_amd64` trong metadata `WHEEL`, xử lý lỗi nền tảng của bản cũ.
- Thay `opencv-python` bằng `opencv-contrib-python==4.13.0.92` theo phụ thuộc của MediaPipe 0.10.32. Cả venv kiểm chứng và `.venv` dự án đều trả `No broken requirements found.` khi chạy `pip check`.
- Face Landmarker phát hiện 20/20 ảnh mẫu trong venv kiểm chứng. Bài kiểm tra chỉ số và contour landmark của phiên bản ghim đạt.
- Đã dựng lại 1.500 ảnh và 6.000 vector trong `cbir_faces` rồi fit lại Min-Max. SQL xác nhận không có nhóm thiếu, sai chiều, NaN/Inf hoặc dữ liệu hình học lỗi. Năm SHA-256 của dữ liệu chỉ mục khớp Giai đoạn 6.
- `pytest -q` trong `.venv` dự án đạt **35/35**. Cập nhật bộ ghim, hướng dẫn nâng cấp và tham chiếu phiên bản trong tài liệu, chú thích hình học và test.

## Sửa lỗi sau khi đối chiếu kế hoạch · 2026-11-21

- `src/preprocess.py` áp hướng EXIF trước khi resize. Bản JPEG xoay có thẻ EXIF của `229.jpg` trả lại `229.jpg` ở hạng 1, `D_total=0.009625045`.
- `src/viz/intermediate.py` giữ hạng và điểm, vẽ ô báo lỗi khi không đọc được ảnh kết quả. B3 và `06_feature_vector_summary.json` có min, max, mean của từng vector thô và chuẩn hóa. Bộ demo mới vẫn xuất đủ 17 tệp, hạng 1 là `1310.jpg` với `D_total=0.044542982`.
- `src/database.py` vô hiệu hóa Min-Max trong cùng giao dịch với cập nhật vector thô. Khóa chỉ mục được giữ tới commit hoặc rollback để lệnh fit đọc trạng thái nhất quán. `scripts/build_index.py` dùng cùng đường ghi. Streamlit giữ snapshot trong RAM và cần khởi động lại sau khi cập nhật chỉ mục.
- `src/features/texture.py` tạo kernel bằng `cv2.getGaborKernel` và lọc bằng `cv2.filter2D`. Tám kernel float32 khớp bản tham chiếu scikit-image. Trích lại cả 1.500 ảnh ở chế độ chỉ đọc và đối chiếu **6.000/6.000 vector** với MySQL, tất cả trùng. Vì vậy chỉ mục đang dùng vẫn hợp lệ.
- `scripts/run_eval.py`, `config.yaml` và `data/eval_external/` dùng năm ảnh chân dung độc lập có nguồn NASA. Lượt chạy mới xuất 10 lưới trong CSDL và 5 lưới ngoài CSDL, landmark hợp lệ cho 15/15. Trên 1.400 truy vấn biến đổi, Top-1 **91,57%**, Top-5 **96,00%**, MRR **0,9356**. Sáu bảng tổng hợp về biến đổi, ablation, nhất quán và ca phân tích giữ nguyên. `docs/evaluation.md` phản ánh dữ liệu định tính và thời gian của lượt chạy mới.
- `outputs/diagrams/erd_workbench.png` được xuất bằng MySQL Workbench sau khi đọc schema `cbir_faces` thật. Đã mở PNG và kiểm tra đủ bảy bảng. `docs/architecture.md` liên kết bản PNG và giữ ERD Mermaid.
- Mở rộng kiểm thử hồi quy cho EXIF, bảng Min-Max bị vô hiệu hóa, ảnh kết quả bị thiếu, thống kê JSON, đối chiếu Gabor và Euclid. `.venv` Python 3.14.7 đạt **38/38** và `pip check` sạch.
- Xuất ZIP với đường dẫn ảnh hạng 1 bị thiếu trong một `QueryTrace` thử. ZIP mở được và đủ 17 tệp.
- Theo xác nhận của người dùng, tạo `.venv` kiểm chứng riêng từ Python 3.12.10 x64, cài lại `requirements.txt`, `pip check` sạch và `pytest -q` đạt **38/38**. Streamlit khởi động và trả HTTP 200. README dùng Python 3.12 để tạo môi trường mới. `.venv` đang dùng của dự án vẫn là Python 3.14.7. [Gói Python 3.12.10](https://www.nuget.org/packages/python/3.12.10)
- Trong venv Python 3.12, kiểm tra lại bộ ảnh, MySQL và chỉ mục, rồi chạy demo và toàn bộ đánh giá. Bốn tệp số liệu demo và bảy CSV đánh giá có SHA-256 trùng với bản lưu trong dự án. Đã dừng tiến trình Streamlit thử.

## Thiết lập một lệnh sau khi clone · 2026-11-21

- Thêm `setup.ps1` và `scripts/setup_project.py`. Khi chạy, script dùng Python 3.12 để tạo venv mới, cài bộ ghim, kiểm tra ảnh, tạo `.env` nếu thiếu và chỉ tạo `cbir_faces` khi MySQL cục bộ báo database chưa tồn tại. Nếu thiếu model, script tải bản đã ghim và xác minh SHA-256 trước khi lưu.
- Script dựng chỉ mục khi thiếu ảnh trong MySQL và kiểm chứng chỉ mục sau đó. Nếu đủ ảnh, script kiểm tra dữ liệu đã lưu và nạp Min-Max, tự fit khi chưa có thống kê. Mặc định mở Streamlit. `-NoLaunch` chỉ chuẩn bị hệ thống. Điều kiện đầu vào là Python, MySQL Server đang chạy và đủ 1.500 ảnh. README có lệnh từ thư mục clone.
- Kiểm chứng `-NoLaunch` với MySQL thực, đủ 1.500 ảnh và 6.000 vector. Lệnh mặc định trả HTTP 200 trên cổng thử nghiệm. Bộ `pytest` đạt 38/38. Bảy phép thử mô phỏng kiểm tra bảo toàn `.env`, tạo schema khi thiếu, lỗi xác thực, kiểm tra model và lựa chọn dựng lại theo số ảnh. Nhánh database trống được kiểm tra bằng mô phỏng để giữ chỉ mục hiện có.

## Chuẩn hóa công thức toán học và LaTeX trên giao diện · 2026-11-23

- **Trạng thái**: Hoàn tất sửa đổi và vượt qua toàn bộ 38 kiểm thử đơn vị (`pytest`).
- **Nội dung sửa đổi**:
  - `app.py`:
    - Thẻ Top-5: thay thế chuỗi text thường `D_total` thành công thức toán học KaTeX `$D_{\text{total}} = ...$`.
    - Sidebar: bổ sung công thức tổng quát $D_{\text{total}} = \sum_g w_g \cdot D_{g,\text{norm}} = w_c D_{\text{c}} + w_t D_{\text{t}} + w_s D_{\text{s}} + w_g D_{\text{g}}$ và $\sum w = 1.0$.
    - B1 (Tiền xử lý): bổ sung bảng Markdown KaTeX `markdown_measurements_table` hiển thị 7 đại lượng hình học ($W_f, H_f, D_{\text{eyes}}, W_m, H_n, A_{\text{eyes}}, A_f$) kèm điểm mốc giải phẫu MediaPipe và đơn vị (px, px²).
    - B2 (Trích đặc trưng): bổ sung công thức LaTeX chuẩn hóa cho 4 tab con: $F_{\text{color}} \in \mathbb{R}^{96}$, LBP & Gabor ($F_{\text{texture}} \in \mathbb{R}^{260}$), Grayscale BT.601, Sobel & HOG ($F_{\text{shape}} = [F_{\text{EdgeHist}}, F_{\text{HOG}}] \in \mathbb{R}^{1424}$); tab Hình học bổ sung bảng Markdown KaTeX `markdown_geometry_table` thể hiện 5 tỷ lệ $R_1 \dots R_5$ với công thức phân số toán học, ý nghĩa giải phẫu, thế số pixel cụ thể của ảnh truy vấn, giá trị thô và sau Min-Max.
    - B3 (Chuẩn hóa): hiển thị công thức hàm chuẩn hóa Min-Max có hàm clip $[0, 1]$.
    - B4 (Tính độ tương đồng): bổ sung bảng Markdown KaTeX `markdown_distance_table` trình bày chi tiết khoảng cách cho từng nhóm đặc trưng ($\sum (Q-I)^2$, $D_g$, $n_g$, $D_{g,\text{norm}}$) và tổng hợp $D_{\text{total}}$, kèm kết luận độ tương đồng $\text{Similarity} = \frac{1}{1 + D_{\text{total}}}$; tự động đồng bộ công thức cân thang theo chế độ được chọn ở sidebar (`sqrt_dim` hoặc `median`); song song giữ DataFrame chuẩn bên dưới để hỗ trợ tải file CSV và đảm bảo kiểm thử tự động.
    - B5 (Xếp hạng): bổ sung công thức quy luật xếp hạng bằng LaTeX.
  - `src/viz/intermediate.py` và `src/viz/evaluation.py`: chuẩn hóa các nhãn trục và tiêu đề biểu đồ chứa `D_total` sang mathtext `$D_{\mathrm{total}}$`.
- **Kiểm tra lý thuyết & logic**: Đã đối chiếu toàn bộ công thức trên giao diện với mã nguồn tính toán (`src/features/*.py`, `src/similarity.py`, `src/normalizer.py`), tài liệu lý thuyết CBIR và đặc tả `AGENTS.md`. Toàn bộ kích thước vector, số bin, công thức khoảng cách Euclid, cân thang đo và hàm tương đồng khớp 100%.
- **Kiểm thử**: `.\.venv\Scripts\python.exe -m pytest` đạt **38/38 pass**; `scripts.demo_query` xuất đủ 17 tệp minh họa không lỗi.

## Thay đổi 5 ảnh đánh giá ngoài CSDL · 2026-12-02

- Thay thế 5 ảnh chân dung NASA (`nasa_*.jpg`) trong `data/eval_external/` bằng 5 ảnh chân dung độc lập do người dùng cung cấp (`external_01.jpg`–`external_05.jpg`).
- Cập nhật `config.yaml` (`evaluation.external_images`), `data/eval_external/README.md`, `docs/evaluation.md` và `README.md`.
- Chạy lại `.\.venv\Scripts\python.exe -m scripts.run_eval`: cả 5/5 ảnh ngoài CSDL đều phát hiện landmark hợp lệ (`landmark_ok=True`), `D_total` hạng 1 đạt 0,1497–0,1920, xuất đủ 5 lưới `outputs/eval/qualitative/outside_01.png`–`outside_05.png` và cập nhật `outputs/eval/qualitative.csv`. Trên 1.400 truy vấn biến đổi, kết quả định lượng giữ nguyên: Top-1 **91,57%**, Top-5 **96,00%**, MRR **0,9356**.
