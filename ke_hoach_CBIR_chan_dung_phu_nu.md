# KẾ HOẠCH TRIỂN KHAI HỆ THỐNG TÌM KIẾM ẢNH CHÂN DUNG PHỤ NỮ (CBIR)

Tài liệu này dùng cho **OpenAI Codex app** trên Windows (CLI hoặc IDE extension dùng tương tự). CSDL là **MySQL Server cài trực tiếp trên máy (phiên bản 26.7.0, dịch vụ `MySQL267`, cổng 3306), quản trị bằng MySQL Workbench 8.0 CE**. Gồm các phần:
- **Phần 1:** Kế hoạch tổng thể (mục tiêu, quyết định, kiến trúc, đặc tả, đánh giá, rủi ro).
- **Phần 1B:** Cách làm việc với Codex app (chuẩn bị môi trường từng bước kèm lệnh, quyền và mạng, quy trình mỗi giai đoạn, dùng Workbench).
- **Phần 2:** Nội dung file `AGENTS.md` (Codex tự đọc ở thư mục gốc project, không cần dán lại mỗi phiên).
- **Phần 3:** Prompt riêng cho từng giai đoạn 0 đến 6 (dán lần lượt, duyệt xong mới sang giai đoạn sau).
- **Phần 4:** Lưu ý khi làm việc. **Phần 5:** Công cụ, công nghệ và thuật toán.

---

# PHẦN 1. KẾ HOẠCH TỔNG THỂ

## 1.1. Mục tiêu

1. Trích rút các đặc trưng đã xác định trong báo cáo (màu sắc, kết cấu, hình dạng, hình học khuôn mặt) từ 1500 ảnh và quản trị bằng một CSDL.
2. Xây dựng hệ thống nhận ảnh chân dung phụ nữ mới (có thể không thuộc bộ dữ liệu), trả về **5 ảnh giống nhất, xếp giảm dần theo độ tương đồng**.
3. Trình bày sơ đồ khối, chức năng và dữ liệu vào/ra từng module, quy trình, minh họa kết quả trung gian, đánh giá kết quả.

## 1.2. Các quyết định đã chốt

| Mục | Quyết định |
|---|---|
| Dữ liệu | 1500 ảnh `1.jpg`…`1500.jpg`, 224×224, một khuôn mặt nữ chụp thẳng ở giữa |
| File `list_attr_celeba.txt` | Không có, bỏ đánh giá theo thuộc tính CelebA |
| Chuẩn hóa khoảng cách | Chia D_group cho √n_g trước khi cộng trọng số (bổ sung so với báo cáo, ghi rõ trong docs) |
| Phát hiện landmark | Dùng thư viện **MediaPipe** (công cụ có sẵn) |
| Tính R1…R5 và toàn bộ so khớp | **Tự cài** bằng numpy |
| Gabor, HOG | Dùng `skimage`/`cv2`, có unit test đối chiếu |
| Giao diện | Streamlit |
| Công cụ lập trình bằng AI | OpenAI Codex app (chế độ Local), cấu hình bằng `AGENTS.md` |
| Môi trường chạy | Windows, PowerShell, Python 3.10–3.12 trong venv `.venv` |
| CSDL | MySQL Server 26.7.0 cài trực tiếp (InnoDB, utf8mb4; mọi tính năng dùng đều có từ 8.0), kết nối bằng `mysql-connector-python`, quản trị và xuất ERD bằng MySQL Workbench 8.0 CE. Không dùng Docker |

## 1.3. Vai trò thư viện và phần tự cài

| Phần | Cách làm | Lý do |
|---|---|---|
| Phát hiện landmark | MediaPipe | Là bài toán học máy riêng, công cụ có sẵn chính xác hơn nhiều so với tự làm |
| R1…R5 từ landmark | Tự cài | Đặc trưng hình học của riêng bạn, giải thích được công thức |
| Histogram RGB/HSV, LBP, Edge Histogram | Tự cài (numpy/OpenCV) | Đơn giản, giải thích được thuật toán |
| Gabor, HOG | Thư viện + test đối chiếu | Cài tay tốn thời gian, không thêm giá trị |
| Min-Max, Euclid, D_total, xếp hạng | Tự cài | Cốt lõi của đề bài |

Câu ghi trong báo cáo: *"MediaPipe Face Landmarker được dùng làm công cụ phát hiện điểm mốc; các tỉ lệ R1–R5 do nhóm tự tính từ các điểm mốc đó."*

## 1.4. Kiến trúc hệ thống

### Sơ đồ khối

```mermaid
flowchart LR
  subgraph OFFLINE[Luồng OFFLINE - xây chỉ mục]
    A[M1 Dataset Loader] --> B[M2 Preprocess + Landmark]
    B --> C[M3 Feature Extractors<br/>Color / Texture / Shape / Geometry]
    C --> D[M4 Normalizer<br/>fit Min-Max]
    D --> E[(M5 Feature DB<br/>MySQL)]
  end
  subgraph ONLINE[Luồng ONLINE - truy vấn]
    Q[Ảnh truy vấn mới] --> B2[M2 Preprocess + Landmark]
    B2 --> C2[M3 Feature Extractors]
    C2 --> D2[M4 Normalizer<br/>transform]
    D2 --> S[M6 Similarity Engine]
    E --> S
    S --> U[M7 UI và Visualizer<br/>Top-5 + kết quả trung gian]
  end
```

### Bảng module

| Module | Chức năng | Dữ liệu vào | Dữ liệu ra |
|---|---|---|---|
| M1 Dataset Loader | Quét thư mục, kiểm tra số lượng, kích thước, ảnh lỗi | Thư mục `data/images/` | Danh sách (id, filename, path) |
| M2 Preprocess | Đọc ảnh, resize 224×224, chuyển RGB/HSV/Gray, phát hiện landmark | Ảnh gốc | Ảnh RGB chuẩn hóa, ảnh xám, landmarks, cờ `landmark_ok` |
| M3 Feature Extractors | Trích 4 nhóm đặc trưng | Ảnh chuẩn hóa, landmarks | F_color (96), F_texture (260), F_shape (1424), F_geometry (5) |
| M4 Normalizer | Fit Min-Max trên CSDL, transform vector truy vấn, clip [0,1] | Vector thô | Vector trong [0,1], bảng min/max |
| M5 Feature DB | Lưu, quản trị, truy xuất đặc trưng | Vector thô, vector chuẩn hóa, metadata | Ma trận numpy theo nhóm, truy vấn SQL |
| M6 Similarity Engine | Tính D_group, chia √n, D_total, xếp hạng | Vector truy vấn đã chuẩn hóa, ma trận CSDL | Top-5 (id, D_total, D từng nhóm, similarity) |
| M7 UI và Visualizer | Giao diện, xuất hình/bảng trung gian | Kết quả M3 và M6 | Giao diện Streamlit, file PNG/CSV/JSON |

### Quy trình thực hiện yêu cầu

**Offline:** quét 1500 ảnh → tiền xử lý và phát hiện landmark → trích 4 nhóm đặc trưng → fit Min-Max (min/max từng chiều) → lưu vector thô, tham số chuẩn hóa, vector chuẩn hóa vào CSDL.

**Online:** nhận ảnh mới → resize 224×224 → trích 4 nhóm đặc trưng → chuẩn hóa bằng tham số đã fit rồi clip [0,1] → tính D_group với toàn bộ 1500 ảnh bằng numpy → chia √n_g → D_total theo trọng số → sắp xếp tăng dần → lấy 5 ảnh nhỏ nhất → hiển thị kèm điểm và kết quả trung gian.

## 1.5. Đặc tả đặc trưng và số chiều

| Nhóm | Đặc trưng | Cấu hình | Số chiều |
|---|---|---|---|
| Color | Histogram RGB | 16 bin/kênh, H_i = n_i/N | 48 |
| Color | Histogram HSV | H,S,V chuẩn hóa [0,1], 16 bin/kênh | 48 |
| Texture | Uniform LBP | P=8, R=1, 59 bin, lưới 2×2 | 236 |
| Texture | Gabor | 4 hướng × 2 tần số = 8 bộ lọc, mỗi bộ: mean, std, energy | 24 |
| Shape | Edge Histogram | Sobel, lưới 4×4, 8 hướng/ô, trọng số theo độ lớn gradient | 128 |
| Shape | HOG | 9 bin (0°–160°), cell 32×32, block 2×2, stride 1 cell, L2-Hys | 1296 |
| Geometry | R1…R5 | Tính từ landmark MediaPipe | 5 |
| | **Tổng** | | **1785** |

Công thức hình học (tự cài):
- R1 = W_f / H_f (rộng/cao khuôn mặt)
- R2 = D_eyes / W_f (khoảng cách hai tâm mắt / rộng mặt)
- R3 = W_m / W_f (rộng miệng / rộng mặt)
- R4 = H_n / H_f (cao vùng mũi / cao mặt)
- R5 = A_eyes / A_f (tổng diện tích hai mắt / diện tích khuôn mặt)

Gợi ý chỉ số landmark MediaPipe 468 điểm (**agent phải kiểm tra lại theo phiên bản đang dùng**):
- Viền mặt (face oval): 10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109
- Đỉnh trán 10, cằm 152; rộng mặt: 234 và 454
- Mắt trái: 33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246
- Mắt phải: 362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398
- Khóe miệng 61 và 291; mũi: gốc mũi 168, chân mũi 2
- Tâm mắt: trung bình các điểm contour mắt

Lưu ý H_f lấy theo landmark (trán đến cằm), không lấy theo tóc hoặc khung ảnh.

## 1.6. Thiết kế CSDL (MySQL)

Lưu ý khi chuyển sang MySQL: dùng `ENGINE=InnoDB`, `utf8mb4`; khóa chính `AUTO_INCREMENT`; vector lưu cột `MEDIUMBLOB` (float32, vector lớn nhất khoảng 5,7 KB nên không vượt giới hạn); `landmarks_json` dùng kiểu `JSON`; `group_name` dùng `ENUM('color','texture','shape','geometry')`; thời gian dùng `DATETIME DEFAULT CURRENT_TIMESTAMP`. Thông tin kết nối (host, user, password, database) đặt trong file `.env`, không ghi vào `config.yaml` và không commit lên Git. Khi chạy truy vấn, ma trận đặc trưng được nạp từ MySQL vào RAM một lần (1500 × 1785 float32 ≈ 10,7 MB) rồi tính bằng numpy, nên không phải đọc DB cho từng ảnh.

| Bảng | Cột chính | Mục đích |
|---|---|---|
| `images` | id PK, filename UNIQUE, path, width, height, landmark_ok, created_at | Quản lý ảnh |
| `features` | image_id FK, group_name (color/texture/shape/geometry), dim, vector BLOB float32; PK(image_id, group_name) | Vector thô theo nhóm |
| `features_norm` | image_id FK, group_name, vector BLOB float32 | Vector đã Min-Max (hoặc cache `.npz`) |
| `geometry_ratios` | image_id PK, r1…r5, landmarks_json | Truy vấn SQL trực tiếp, vẽ minh họa |
| `norm_stats` | group_name, dim_index, min_val, max_val | Tham số Min-Max |
| `feature_meta` | group_name, sub_feature, start_idx, end_idx, description | Mô tả vị trí từng đặc trưng con (vd RGB 0–47) |
| `query_log` | id, query_path, ts, top5_json, d_total_json | Nhật ký truy vấn |

Lớp `FeatureDB`: `insert_image`, `upsert_features`, `get_matrix(group)`, `get_by_id`, `stats()`.

## 1.7. Công thức so khớp

1. Min-Max từng chiều: x' = (x − x_min)/(x_max − x_min). Fit **chỉ trên CSDL**. Ảnh truy vấn dùng cùng tham số rồi clip [0,1]. Nếu x_max = x_min thì đặt 0.
2. Euclid từng nhóm: D_g = √Σ(Q_j − I_j)².
3. Cân thang đo (bổ sung): D_g_norm = D_g / √n_g.
4. D_total = 0.20·D_color + 0.25·D_texture + 0.35·D_shape + 0.20·D_geometry (assert tổng trọng số = 1).
5. Sắp xếp tăng dần, lấy Top-5. Điểm tương đồng hiển thị: similarity = 1/(1 + D_total).

## 1.8. Kế hoạch theo giai đoạn

| GĐ | Công việc | Sản phẩm | Điểm kiểm tra (bạn duyệt) |
|---|---|---|---|
| 0 | Khởi tạo project, môi trường, kiểm tra bộ ảnh | `requirements.txt`, `config.yaml`, `check_dataset.py` | Đủ 1500 ảnh, đúng 224×224, MediaPipe chạy được |
| 1 | 4 module trích đặc trưng và unit test | `color.py`, `texture.py`, `shape.py`, `geometry.py`, `extract_all.py` | Số chiều đúng (96/260/1424/5), tổng mỗi histogram = 1, tỉ lệ phát hiện landmark cao, ảnh vẽ landmark đúng vị trí |
| 2 | CSDL MySQL và nạp toàn bộ ảnh | `schema.sql`, `database.py`, `build_index.py` | DB đủ 4 nhóm cho mỗi ảnh |
| 3 | Min-Max, tương đồng, truy vấn Top-5 | `normalizer.py`, `similarity.py`, `query_cli.py` | Truy vấn ảnh có sẵn: Top-1 là chính nó, D ≈ 0 |
| 4 | Streamlit và hiển thị kết quả trung gian (5 bước) | `explain.py`, `viz/intermediate.py`, `app.py`, `demo_query.py` | Giao diện hiển thị đủ 5 bước B1–B5, xuất đủ 12 file, số trên màn hình khớp D_total |
| 5 | Đánh giá định lượng và định tính | `run_eval.py`, `outputs/eval/`, `docs/evaluation.md` | Có bảng số liệu, biểu đồ, ca tốt/xấu |
| 6 | Sơ đồ khối, mô tả module, quy trình, README | `docs/*.md`, `architecture.png` | Tài liệu khớp code thực tế |

## 1.9. Kết quả trung gian của hệ thống tìm kiếm (yêu cầu 2b)

**Ba nguyên tắc bắt buộc:**
1. Mọi kết quả trung gian được **hiển thị ngay trên giao diện** (không giấu trong mục đóng, không chỉ lưu file), đồng thời xuất ra thư mục để đưa vào báo cáo.
2. Mọi con số lấy từ một đối tượng `QueryTrace` do chính hàm tìm kiếm tạo ra, giao diện **không tính lại riêng**. Nhờ vậy số trên màn hình đúng bằng số đã dùng để xếp hạng.
3. Có **bảng tính chi tiết** từ vector đặc trưng đến điểm D_total, với số thế vào công thức, để người xem tự kiểm tra bằng tay.

### Năm bước hiển thị trên giao diện (tab "Quy trình truy vấn")

| Bước | Hiển thị gì | Chứng minh điều gì |
|---|---|---|
| B1. Tiền xử lý và điểm mốc | Ảnh gốc, ảnh 224×224, ảnh vẽ landmark kèm các đoạn đo; bảng số đo pixel W_f, H_f, D_eyes, W_m, H_n, A_eyes, A_f; cờ `landmark_ok` | Ảnh được chuẩn hóa và đo đúng vị trí |
| B2. Trích đặc trưng (4 tab con) | **Màu:** 6 histogram RGB/HSV, bảng 16 bin, kiểm tra tổng = 1. **Kết cấu:** ảnh LBP, histogram LBP từng ô lưới, 8 đáp ứng Gabor, bảng 24 giá trị. **Hình dạng:** ảnh xám, bản đồ Sobel, heatmap Edge Histogram 4×4, hình HOG. **Hình học:** bảng R1…R5 kèm thế số (ví dụ R1 = W_f/H_f = 120/150 = 0,80) | Giá trị đặc trưng thật của ảnh truy vấn |
| B3. Vector tổng hợp và chuẩn hóa | Bảng số chiều từng nhóm (96/260/1424/5); biểu đồ vector trước và sau Min-Max; bảng 10 chiều đầu mỗi nhóm gồm min, max, giá trị thô, giá trị chuẩn hóa; số chiều bị clip | Min-Max đưa mọi chiều về [0,1] |
| B4. Tính độ tương đồng | Bảng tính chi tiết cho ảnh được chọn (mặc định hạng 1, chọn được ảnh khác); biểu đồ phân bố D_total của cả 1500 ảnh, đánh dấu Top-5 | Cách đi từ vector đến điểm số |
| B5. Xếp hạng và kết quả | Bảng 10 ảnh đầu (hạng, D từng nhóm, D_total, similarity); Top-5 ảnh; stacked bar đóng góp của 4 nhóm; nhận xét tự động ("giống về hình dạng, khác về màu sắc") | Thứ tự giảm dần độ tương đồng |

Mỗi bước có nút tải CSV/PNG, và có nút tải toàn bộ kết quả trung gian (.zip).

### Mẫu bảng tính chi tiết ở B4 (số liệu minh họa)

| Nhóm | Σ(Q_j − I_j)² | D_g = √Σ | n_g | D_g/√n_g | Trọng số | Đóng góp |
|---|---|---|---|---|---|---|
| Màu sắc | 2,10 | 1,45 | 96 | 0,148 | 0,20 | 0,0296 |
| Kết cấu | 6,80 | 2,61 | 260 | 0,162 | 0,25 | 0,0405 |
| Hình dạng | 31,5 | 5,61 | 1424 | 0,149 | 0,35 | 0,0522 |
| Hình học | 0,09 | 0,30 | 5 | 0,134 | 0,20 | 0,0268 |
| **D_total** | | | | | | **0,1491** |

similarity = 1/(1 + 0,1491) = 0,870. Giao diện hiển thị đúng khuôn này với số thật của truy vấn.

### 12 file xuất cho mỗi truy vấn (`outputs/queries/<query_id>/`)

| File | Nội dung |
|---|---|
| `01_preprocess_landmarks.png`, `01_measurements.csv` | Ảnh tiền xử lý, landmark, đoạn đo và bảng số đo |
| `02_color.png`, `02_color_values.csv` | Histogram RGB/HSV và giá trị 96 bin |
| `03_texture.png`, `03_texture_values.csv` | Ảnh LBP, histogram LBP, 8 đáp ứng Gabor, 24 giá trị Gabor |
| `04_shape.png` | Xám, Sobel, Edge Histogram, HOG |
| `05_geometry.csv`, `05_geometry.png` | R1…R5 của ảnh truy vấn và Top-5, trước và sau Min-Max |
| `06_vectors_before_after.png`, `06_feature_vector_summary.json` | Vector trước/sau Min-Max, số chiều, min/max/mean, số chiều bị clip |
| `07_distance_breakdown.csv` | Bảng tính chi tiết (như mẫu trên) cho từng ảnh Top-5 |
| `08_distance_distribution.png` | Phân bố D_total của 1500 ảnh, đánh dấu Top-5 |
| `09_ranking_top10.csv` | Hạng, D từng nhóm, D_total, similarity của 10 ảnh đầu |
| `10_top5.png` | Ảnh truy vấn và 5 kết quả, ghi hạng và D_total |
| `11_contribution_bar.png` | Stacked bar đóng góp của 4 nhóm |
| `12_trace.json` | Tóm tắt toàn bộ QueryTrace để kiểm tra và tái lập |

## 1.10. Kế hoạch đánh giá (không dùng nhãn CelebA)

1. **Truy vấn biến đổi:** chọn ngẫu nhiên 200 ảnh (seed cố định), biến đổi (lật ngang, đổi sáng ±30%, nhiễu Gauss, crop/resize 90–95%, xoay ±5°), đo Top-1, Top-5 và MRR cho việc tìm lại ảnh gốc. Báo cáo riêng theo từng loại biến đổi, vì lật ngang sẽ khó hơn với HOG và Gabor.
2. **Ablation:** từng nhóm riêng lẻ; bỏ từng nhóm; trọng số bằng nhau (0.25 mỗi nhóm); trọng số đề xuất (0.20, 0.25, 0.35, 0.20). Có bảng và biểu đồ.
3. **Nhất quán nội tại:** với mỗi ảnh truy vấn, so sánh Top-5 với 5 ảnh ngẫu nhiên về các đại lượng đo trực tiếp (độ sáng trung bình, tông màu trung bình, R1, độ tương phản). Top-5 cần gần ảnh truy vấn hơn rõ rệt so với ngẫu nhiên.
4. **Hiệu năng:** thời gian trích đặc trưng/ảnh (trung bình, p95), thời gian truy vấn trên 1500 ảnh, dung lượng DB.
5. **Định tính:** 15 truy vấn (10 ảnh trong CSDL, 5 ảnh ngoài CSDL), lưới Top-5, phân tích ca tốt và ca xấu.
6. **Nhận xét trung thực:** đặc trưng ở Level 2–3 nên giống về màu, kết cấu, hình dạng, chưa chắc là cùng người; nhạy với kiểu tóc và ánh sáng.
7. **Đề xuất cải tiến:** face alignment, tách vùng da/tóc, embedding học sâu, học trọng số.

## 1.11. Rủi ro và cách giảm thiểu

| Rủi ro | Cách xử lý |
|---|---|
| Landmark không phát hiện được (tóc che, kính, góc nghiêng) | Cờ `landmark_ok=0`, thay R1–R5 bằng trung bình CSDL, thống kê tỉ lệ lỗi |
| API và chỉ số landmark MediaPipe đổi theo phiên bản | Ghim phiên bản, ghi chú chỉ số trong code, xuất ảnh vẽ landmark kiểm tra |
| OpenCV có H ∈ [0,179] | Unit test kiểm tra miền [0,1] của HSV |
| Nhóm có nhiều chiều lấn át nhóm ít chiều | Chia D_g cho √n_g |
| Chiều có phương sai bằng 0 | Min-Max đặt 0 khi x_max = x_min |
| Rò rỉ dữ liệu (fit Min-Max cả ảnh truy vấn) | Chỉ fit trên CSDL |
| Agent làm lệch đặc tả | Làm từng giai đoạn, duyệt sau mỗi giai đoạn, yêu cầu liệt kê mọi chỗ khác báo cáo |
| Sandbox Codex mặc định không có mạng (không `pip install`, không tải model MediaPipe, có thể không kết nối được MySQL) | Tự chuẩn bị môi trường trước (mục 1B.2), hoặc bật `network_access` khi cần, hoặc duyệt từng lệnh |
| MySQL Server chưa chạy hoặc chưa cài (máy mới có Workbench) | Kiểm tra `Get-Service *mysql*` ở Bước 5 mục 1B.2, cài MySQL Server nếu thiếu |
| Dùng tài khoản root nên Codex có quyền rộng trên toàn MySQL | Quy tắc trong `AGENTS.md` giới hạn chỉ thao tác trong `cbir_faces`; xuất bản sao lưu bằng Workbench (Server → Data Export) trước khi chạy `build_index.py --rebuild` |
| Driver hoặc cơ chế xác thực không khớp MySQL phiên bản mới (26.7.0 dùng `caching_sha2_password`) | Dùng bản `mysql-connector-python` mới nhất đang hỗ trợ; Giai đoạn 0 kiểm tra kết nối; nếu lỗi xác thực, báo nguyên văn thông báo, không đổi sang plugin xác thực cũ |
| Codex dùng nhầm Python hệ thống thay vì venv | Quy tắc trong `AGENTS.md`: luôn chạy qua `.venv\Scripts\python.exe -m ...` |
| Codex mất ngữ cảnh khi mở phiên mới | `AGENTS.md` giữ quy tắc cố định, `docs/PROGRESS.md` giữ tiến độ và giả định đã chốt |

---

# PHẦN 1B. CÁCH LÀM VIỆC VỚI CODEX APP (WINDOWS)

## 1B.1. Môi trường dự kiến

| Thành phần | Lựa chọn |
|---|---|
| Công cụ AI | Codex app (tải từ Microsoft Store), đăng nhập tài khoản ChatGPT, mở project ở chế độ **Local** |
| Hệ điều hành, shell | Windows, PowerShell |
| Python | 3.10 đến 3.12, môi trường ảo `.venv` trong thư mục project |
| CSDL | MySQL Server 26.7.0 cài trực tiếp (dịch vụ `MySQL267`, cổng 3306, đã chạy), đã có MySQL Workbench 8.0 CE. Không dùng Docker |
| Quản lý mã nguồn | Git |

(macOS/Linux: thay lệnh PowerShell bằng lệnh tương ứng, vd `source .venv/bin/activate`.)

## 1B.2. Chuẩn bị trước (tự làm một lần, vì sandbox của Codex mặc định không có mạng)

**Bước 1. Cài Codex app.** Tải từ Microsoft Store, mở app, đăng nhập bằng tài khoản ChatGPT.

**Bước 2. Tạo project và chép ảnh** (PowerShell; tránh đường dẫn có dấu tiếng Việt hoặc khoảng trắng):
```powershell
cd D:\
mkdir cbir_faces
cd cbir_faces
git init
mkdir data\images
copy "C:\duong_dan_anh_goc\*.jpg" data\images\
(Get-ChildItem data\images -Filter *.jpg).Count
```
Dòng cuối phải ra **1500**.

**Bước 3. Tạo `AGENTS.md`.** Chép nội dung khối trong Phần 2 (bỏ hai dòng rào bốn dấu huyền) vào `cbir_faces\AGENTS.md`, lưu UTF-8:
```powershell
code AGENTS.md
```

**Bước 4. Tạo môi trường ảo Python:**
```powershell
python --version
python -m venv .venv
.venv\Scripts\Activate.ps1
```
Nếu PowerShell chặn script: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`. Thấy `(.venv)` đầu dòng là xong. Chưa cài thư viện ở bước này; sau Giai đoạn 0, khi Codex đã tạo `requirements.txt`, chạy `pip install -r requirements.txt`.

**Bước 5. Kiểm tra MySQL Server và tạo database bằng Workbench.**
```powershell
Get-Service *mysql*
```
- Dịch vụ ở trạng thái Running thì tiếp tục. Tên dịch vụ tùy phiên bản (vd `MySQL80`, `MySQL267`). Nếu Stopped, mở PowerShell quyền Administrator và chạy `net start <tên dịch vụ>`.
- Không thấy dịch vụ nào nghĩa là máy mới có Workbench mà chưa có server: cài thêm MySQL Server bằng MySQL Installer.

Mở Workbench, kết nối `127.0.0.1:3306` bằng user `root`, mở tab truy vấn mới (mật khẩu root chỉ nằm trong `.env`, không ghi vào mã nguồn, prompt hay tài liệu). Kiểm tra phiên bản và cổng:
```sql
SELECT VERSION() AS phien_ban, @@port AS cong, @@character_set_server AS charset;
```
Sau đó tạo database (dự án dùng luôn tài khoản `root` hiện có, không tạo user riêng):
```sql
CREATE DATABASE cbir_faces CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
SHOW DATABASES;
```
Danh sách phải có `cbir_faces`.

**Bước 6. Cho phép Codex dùng mạng** (để kết nối MySQL). Sửa file `%USERPROFILE%\.codex\config.toml` (app và CLI dùng chung thư mục này):
```toml
[sandbox_workspace_write]
network_access = true
```
Chỉ bật khi cần. Nếu không bật, bạn duyệt từng lệnh khi Codex xin quyền.

**Bước 7. Mở project trong app.** Chọn thư mục `cbir_faces`, chọn **Local** (không chọn Worktree, vì worktree không có các file ngoài Git như `data/images`, `.env`, `.venv`).

Sau Giai đoạn 0, sao chép `.env.example` thành `.env` và điền, đúng tên biến trong mẫu, thường dạng:
```
MYSQL_HOST=127.0.0.1
MYSQL_PORT=3306
MYSQL_USER=root
MYSQL_PASSWORD=<mật khẩu root của bạn>
MYSQL_DATABASE=cbir_faces
```

## 1B.3. Quyền và mạng

- Mặc định, Codex chỉ sửa file trong thư mục project và hỏi quyền khi cần lệnh nâng quyền như dùng mạng. Lần đầu trên Windows, app có thể hỏi thiết lập Windows sandbox, hãy đồng ý.
- Nếu Codex không kết nối được MySQL: kiểm tra dịch vụ MySQL đang chạy, kiểm tra `network_access`, hoặc duyệt lệnh khi được hỏi.
- Tránh chế độ toàn quyền (`danger-full-access`).
- Tên menu và nút trong app có thể đổi theo phiên bản; đối chiếu với giao diện thực tế.

## 1B.4. Quy trình mỗi giai đoạn

1. Tạo **thread mới** trong app (cho gọn ngữ cảnh).
2. Dán prompt của giai đoạn (Phần 3), thêm cuối: *"Chỉ nêu kế hoạch 5–10 dòng, chưa sửa file."* Đọc và duyệt kế hoạch.
3. Nói: *"Triển khai kế hoạch trên."* Codex viết code, chạy `pytest`, báo cáo và cập nhật `docs/PROGRESS.md`.
4. Bạn kiểm tra kết quả theo bảng ở mục 1.8 (xem ảnh, đọc số liệu), đạt thì `git add .` và `git commit -m "GDn"`, rồi sang giai đoạn kế tiếp.

## 1B.5. Dùng MySQL Workbench trong dự án

| Công dụng | Dùng lúc nào |
|---|---|
| Xem bảng và dữ liệu | Sau Giai đoạn 2, xem `images`, `features`, `geometry_ratios` |
| Truy vấn kiểm tra | `SELECT COUNT(*) FROM images;` phải ra 1500, `SELECT COUNT(*) FROM features;` phải ra 6000 |
| Xuất sơ đồ ERD cho báo cáo | Database → Reverse Engineer, chọn schema `cbir_faces`, rồi File → Export → Export as PNG. ERD này phản ánh CSDL thật, dùng song song với sơ đồ Mermaid |
| Sao lưu | Server → Data Export, xuất `cbir_faces` ra `.sql` trước khi chạy `build_index.py --rebuild` |

## 1B.6. Khác biệt cần nhớ

- Quy tắc cố định nằm trong `AGENTS.md` (Codex tự nạp, mặc định tối đa 32 KiB), không dán prompt nền mỗi phiên.
- Tiến độ giữa các thread giữ bằng `docs/PROGRESS.md`, vì thread mới không nhớ thread cũ.
- Ảnh chụp giao diện Streamlit cho báo cáo: bạn tự chụp. App có trình duyệt tích hợp nên có thể thử mở `http://localhost:8501` ở đó.

---

# PHẦN 2. NỘI DUNG FILE `AGENTS.md`

Tạo file `cbir_faces/AGENTS.md` với nội dung trong khối dưới đây (bỏ dòng rào bốn dấu huyền). Nếu Codex báo file vượt giới hạn dung lượng, tách phần đặc tả chi tiết sang `docs/SPEC.md` và để `AGENTS.md` chỉ trỏ tới file đó.

````
# VAI TRÒ
Bạn là kỹ sư Computer Vision/CBIR. Hãy xây dựng hệ thống tìm kiếm ảnh chân dung phụ nữ tương đồng (Content-Based Image Retrieval) bằng Python theo đặc tả dưới đây. Làm theo từng GIAI ĐOẠN (tôi sẽ giao từng giai đoạn một). Ở mỗi giai đoạn: nêu kế hoạch ngắn 5–10 dòng trước khi sửa code, viết code, chạy test, rồi báo cáo (việc đã làm, file đã tạo, kết quả test, các giả định, mọi chỗ khác với đặc tả) và DỪNG chờ tôi duyệt. Không tự làm sang giai đoạn kế tiếp.

# BỐI CẢNH
- Dữ liệu: `data/images/` gồm 1500 ảnh `1.jpg`…`1500.jpg`, kích thước 224x224, mỗi ảnh 1 khuôn mặt phụ nữ chụp thẳng ở giữa (lấy từ CelebA). KHÔNG có file nhãn thuộc tính hay nhãn danh tính.
- Ảnh truy vấn mới có thể không thuộc bộ dữ liệu và có thể khác kích thước: phải tự resize về 224x224.
- Stack: Python 3.10+, numpy, opencv-python, scikit-image, scipy, mediapipe (GHIM phiên bản, ghi rõ API đang dùng: Face Landmarker hay solutions.face_mesh), mysql-connector-python, python-dotenv, pandas, matplotlib, streamlit, pytest, tqdm, pyyaml. CSDL là MySQL Server (phiên bản 26.7.0, tương thích 8.0 trở lên) đã cài và chạy sẵn trên máy tại 127.0.0.1:3306, database `cbir_faces` (do tôi tạo bằng MySQL Workbench), kết nối bằng user `root` với thông tin trong file `.env` (mật khẩu KHÔNG được ghi vào mã nguồn, prompt hay tài liệu). KHÔNG dùng Docker. Môi trường: Windows, PowerShell.
- Mọi tham số (số bin, lưới, tần số Gabor, trọng số, đường dẫn, seed) nằm trong `config.yaml`, không hard-code.
- Phân vai: dùng MediaPipe CHỈ để phát hiện landmark. Mọi thứ khác (R1–R5, histogram màu, LBP, Edge Histogram, Min-Max, Euclid, D_total, xếp hạng) TỰ CÀI bằng numpy/OpenCV. Gabor và HOG được phép dùng skimage/cv2 nhưng phải có unit test đối chiếu.

# CẤU TRÚC PROJECT
cbir_faces/
├─ config.yaml
├─ requirements.txt
├─ .env.example              # mẫu thông tin kết nối MySQL (không commit .env)
├─ README.md
├─ data/images/
├─ db/ (schema.sql)
├─ src/
│  ├─ preprocess.py          # M2: đọc/resize, RGB/HSV/Gray, landmark
│  ├─ features/{color.py, texture.py, shape.py, geometry.py}   # M3
│  ├─ extract_all.py         # gộp 4 nhóm -> dict
│  ├─ normalizer.py          # M4: Min-Max fit/transform
│  ├─ database.py            # M5: FeatureDB
│  ├─ similarity.py          # M6
│  ├─ explain.py             # QueryTrace: gom mọi kết quả trung gian của một truy vấn
│  └─ viz/{intermediate.py, evaluation.py}
├─ scripts/{check_dataset.py, build_index.py, query_cli.py, demo_query.py, run_eval.py}
├─ app.py                    # Streamlit
├─ tests/
├─ outputs/{queries/, eval/, diagrams/}
└─ docs/{architecture.md, modules.md, pipeline.md, evaluation.md}

# ĐẶC TẢ ĐẶC TRƯNG (M3)
Hàm nào cũng trả numpy float32, có type hint, docstring, unit test.

1. COLOR (`color.py`)
   - RGB histogram: mỗi kênh 16 bin trên [0,255], H_i = n_i/N, nối 3 kênh -> 48 chiều (tổng mỗi kênh = 1).
   - HSV histogram: chuyển HSV rồi chuẩn hóa H,S,V về [0,1] (OpenCV: H∈[0,179], S,V∈[0,255]), 16 bin/kênh -> 48 chiều, chuẩn hóa tương tự.
   - F_color = concat(RGB, HSV) = 96 chiều.
2. TEXTURE (`texture.py`)
   - LBP tự cài: P=8, R=1, LBP = Σ s(g_p − g_c)·2^p với s(x)=1 nếu x≥0, ngược lại 0. Dùng Uniform LBP (59 bin), chia lưới 2x2 (cấu hình được), histogram mỗi ô chuẩn hóa L1 -> 236 chiều.
   - Gabor: ảnh xám, θ∈{0°,45°,90°,135°} × 2 tần số (mặc định 0.1 và 0.25) = 8 bộ lọc; mỗi đáp ứng tính mean, std, energy (Σr²/N) -> 24 chiều.
   - F_texture = concat(LBP, Gabor) = 260 chiều.
3. SHAPE (`shape.py`)
   - Gray = 0.299R + 0.587G + 0.114B (ITU-R BT.601), tự cài.
   - Edge Histogram: Sobel -> Gx, Gy, G = sqrt(Gx²+Gy²), hướng; lưới 4x4, mỗi ô histogram 8 hướng có trọng số theo G, chuẩn hóa -> 128 chiều.
   - HOG: θ = arctan2(Gy,Gx) (unsigned), 9 bin (0°…160°, mỗi bin 20°), cell 32x32, block 2x2 cell, stride 1 cell, L2-Hys (skimage.feature.hog, visualize=True để minh họa) -> 1296 chiều.
   - F_shape = concat(EdgeHist, HOG) = 1424 chiều.
4. GEOMETRY (`geometry.py`) – dùng landmark MediaPipe
   - R1 = W_f/H_f; R2 = D_eyes/W_f; R3 = W_m/W_f; R4 = H_n/H_f; R5 = A_eyes/A_f.
   - W_f: khoảng cách ngang giữa hai điểm biên mặt (gợi ý 234 và 454); H_f: từ đỉnh trán (gợi ý 10) đến cằm (gợi ý 152), KHÔNG lấy theo tóc hay khung ảnh.
   - D_eyes: khoảng cách giữa hai tâm mắt (trung bình các điểm contour mắt). W_m: khoảng cách hai khóe miệng (gợi ý 61, 291). H_n: từ gốc mũi (gợi ý 168) đến chân mũi (gợi ý 2).
   - A_eyes: tổng diện tích hai đa giác contour mắt (công thức shoelace). A_f: diện tích đa giác face-oval.
   - Các chỉ số landmark ở trên chỉ là gợi ý: PHẢI kiểm tra theo phiên bản MediaPipe đang dùng và ghi chú vào code.
   - Nếu không phát hiện landmark: `landmark_ok=0`, dùng giá trị trung bình toàn CSDL, cảnh báo trong log.
   - Lưu toạ độ landmark chính (JSON) để vẽ minh họa.
   - F_geometry = [R1..R5] = 5 chiều.

# CƠ SỞ DỮ LIỆU (M5) – MySQL
Yêu cầu riêng cho MySQL: ENGINE=InnoDB, CHARSET utf8mb4; khoá chính AUTO_INCREMENT; vector lưu MEDIUMBLOB (float32, dùng numpy tobytes/frombuffer); landmarks_json kiểu JSON; group_name kiểu ENUM('color','texture','shape','geometry'); created_at/ts kiểu DATETIME DEFAULT CURRENT_TIMESTAMP. Dùng mysql-connector-python (SQL thuần có tham số hoá, KHÔNG nối chuỗi, KHÔNG dùng ORM), đọc kết nối từ file .env (python-dotenv) với .env.example làm mẫu; ghi nhiều bản ghi bằng executemany theo lô (vd 100 ảnh/lô) và commit theo lô; có context manager đóng kết nối. MySQL đã chạy sẵn trên máy (không dùng Docker); chỉ cần `db/schema.sql` để tạo bảng trong database `cbir_faces` đã có. Khi truy vấn, nạp ma trận đặc trưng từ DB vào RAM một lần và tính bằng numpy.
Viết `db/schema.sql` có khoá chính, khoá ngoại, index:
- images(id PK, filename UNIQUE, path, width, height, landmark_ok, created_at)
- features(image_id FK, group_name CHECK IN ('color','texture','shape','geometry'), dim, vector BLOB float32, PRIMARY KEY(image_id, group_name))
- features_norm(image_id FK, group_name, vector BLOB float32)  (hoặc cache .npz)
- geometry_ratios(image_id PK, r1..r5, landmarks_json)
- norm_stats(group_name, dim_index, min_val, max_val)
- feature_meta(group_name, sub_feature, start_idx, end_idx, description)
- query_log(id, query_path, ts, top5_json, d_total_json)
Lớp `FeatureDB`: insert_image, upsert_features, get_matrix(group) -> (ids, ndarray), get_by_id, stats(). `build_index.py --rebuild` dựng lại toàn bộ, có progress bar, ảnh lỗi thì ghi log và bỏ qua.

# TÌM KIẾM TƯƠNG ĐỒNG (M4, M6)
1. Min-Max: x' = (x − x_min)/(x_max − x_min) từng chiều, fit CHỈ trên CSDL, lưu vào norm_stats; vector truy vấn dùng cùng tham số rồi clip [0,1]; x_max = x_min thì đặt 0.
2. D_g(Q,I) = sqrt(Σ_j (Q_j − I_j)²) cho từng nhóm g.
3. CÂN THANG ĐO (bổ sung so với báo cáo gốc, ghi rõ trong docs): D_g_norm = D_g / sqrt(n_g), với n_g là số chiều nhóm g. Tùy chọn trong config: "sqrt_dim" (mặc định) hoặc "median".
4. D_total = w_c·D_color + w_t·D_texture + w_s·D_shape + w_g·D_geometry, w = (0.20, 0.25, 0.35, 0.20), assert tổng = 1.
5. Vector hóa bằng numpy (không vòng lặp từng ảnh). Sắp xếp tăng dần D_total, trả Top-5 gồm: rank, image_id, filename, D_total, D_color, D_texture, D_shape, D_geometry, similarity = 1/(1+D_total).
6. Tùy chọn `exclude_self` khi ảnh truy vấn có sẵn trong CSDL.
7. `search()` trả về đối tượng `QueryTrace` (xem mục KẾT QUẢ TRUNG GIAN) chứ không chỉ Top-5, để mọi bước đều hiển thị được.

# KẾT QUẢ TRUNG GIAN (BẮT BUỘC hiển thị trên giao diện VÀ xuất file)
Nguyên tắc:
- `similarity.search()` trả về `QueryTrace` (dataclass trong `src/explain.py`) chứa: ảnh gốc và ảnh tiền xử lý; landmark và số đo pixel (W_f, H_f, D_eyes, W_m, H_n, A_eyes, A_f); vector thô và vector đã chuẩn hóa từng nhóm; min/max đã dùng; số chiều bị clip; D_g thô và D_g/sqrt(n_g) của ảnh truy vấn với TOÀN BỘ 1500 ảnh; đóng góp có trọng số; Top-10 và Top-5; cờ landmark_ok. Giao diện và file xuất đều đọc từ QueryTrace, KHÔNG tính lại riêng, để số hiển thị đúng bằng số đã dùng để xếp hạng.
- Giao diện hiển thị 5 bước (st.tabs), mở sẵn, không giấu trong expander đóng:
  B1. Tiền xử lý và điểm mốc: ảnh gốc, ảnh 224x224, ảnh vẽ landmark và các đoạn đo, bảng số đo pixel, cờ landmark_ok.
  B2. Trích đặc trưng (4 tab con). Màu: 6 histogram RGB/HSV, bảng 16 bin, kiểm tra tổng = 1. Kết cấu: ảnh LBP, histogram LBP từng ô lưới, 8 đáp ứng Gabor, bảng 24 giá trị. Hình dạng: ảnh xám, Sobel, heatmap Edge Histogram 4x4, hình HOG. Hình học: bảng R1..R5 kèm thế số công thức (vd R1 = W_f/H_f = 120/150 = 0.80).
  B3. Vector và chuẩn hóa: bảng số chiều từng nhóm; biểu đồ vector trước/sau Min-Max; bảng 10 chiều đầu mỗi nhóm gồm min, max, giá trị thô, giá trị chuẩn hóa; số chiều bị clip.
  B4. Tính độ tương đồng: BẢNG TÍNH CHI TIẾT cho ảnh được chọn (selectbox, mặc định hạng 1) với các cột: nhóm, Σ(Q_j−I_j)², D_g = sqrt(Σ), n_g, D_g/sqrt(n_g), trọng số, đóng góp có trọng số; dòng cuối D_total và similarity = 1/(1+D_total). Kèm biểu đồ phân bố D_total của 1500 ảnh với Top-5 được đánh dấu.
  B5. Xếp hạng và kết quả: bảng 10 ảnh đầu (rank, filename, D_color, D_texture, D_shape, D_geometry, D_total, similarity); Top-5 ảnh; stacked bar đóng góp 4 nhóm; nhận xét tự động ngắn cho từng ảnh dựa trên D từng nhóm (vd "giống về hình dạng, khác về màu sắc").
- Mỗi bước có nút tải CSV/PNG; có nút "Tải toàn bộ kết quả trung gian (.zip)".
Xuất file vào `outputs/queries/<query_id>/` (hàm `export_all(trace, out_dir)` trong `viz/intermediate.py`):
01_preprocess_landmarks.png + 01_measurements.csv; 02_color.png + 02_color_values.csv; 03_texture.png + 03_texture_values.csv; 04_shape.png; 05_geometry.csv + 05_geometry.png (R1..R5 của truy vấn và Top-5, trước và sau Min-Max); 06_vectors_before_after.png + 06_feature_vector_summary.json; 07_distance_breakdown.csv (bảng tính chi tiết cho từng ảnh Top-5); 08_distance_distribution.png; 09_ranking_top10.csv; 10_top5.png; 11_contribution_bar.png; 12_trace.json.
Mọi biểu đồ có tiêu đề, nhãn trục, chú thích tiếng Việt (kiểm tra font hiển thị dấu).
Tạo `scripts/demo_query.py` chạy end-to-end 1 truy vấn mẫu và sinh đủ file trên.

# GIAO DIỆN (Streamlit `app.py`)
Bố cục: sidebar (4 trọng số w, kiểu chuẩn hóa D_g, tùy chọn exclude_self); khu chính: upload ảnh -> ảnh gốc và ảnh tiền xử lý -> nút "Tìm kiếm" -> Top-5 (5 cột, mỗi ảnh ghi hạng, similarity, D_total, nhận xét ngắn) -> mục "Quy trình truy vấn" gồm 5 tab B1–B5 -> nút tải kết quả.
Hiệu năng: cache kết quả trích đặc trưng của ảnh truy vấn theo hash ảnh; khi đổi trọng số ở sidebar chỉ tính lại D_total và xếp hạng từ dữ liệu đã cache (không trích lại đặc trưng). Cache việc nạp ma trận CSDL bằng st.cache_resource.
Kiểm tra và lỗi: chặn tìm kiếm và cảnh báo nếu tổng w khác 1; xử lý file không phải ảnh; không phát hiện mặt thì cảnh báo, vẫn tìm với geometry thay bằng trung bình CSDL.

# ĐÁNH GIÁ (`scripts/run_eval.py`, kết quả vào `outputs/eval/`) – KHÔNG có nhãn thuộc tính
1. Truy vấn biến đổi: 200 ảnh ngẫu nhiên (seed cố định); biến đổi: lật ngang, đổi sáng ±30%, nhiễu Gauss, crop/resize 90–95%, xoay ±5°. Đo Top-1, Top-5, MRR cho việc tìm lại ảnh gốc; báo cáo riêng từng loại biến đổi.
2. Ablation: từng nhóm riêng lẻ, bỏ từng nhóm, trọng số bằng nhau (0.25), trọng số đề xuất; bảng và biểu đồ.
3. Nhất quán nội tại: so Top-5 với 5 ảnh ngẫu nhiên về độ sáng trung bình, tông màu trung bình, R1, độ tương phản.
4. Hiệu năng: thời gian trích đặc trưng/ảnh (trung bình, p95), thời gian truy vấn trên 1500 ảnh, kích thước DB.
5. Định tính: 15 truy vấn (10 trong CSDL, 5 ngoài CSDL), lưới Top-5, phân tích ca tốt và xấu.
6. `docs/evaluation.md`: số liệu, phân tích, giới hạn (đặc trưng mức thấp Level 2–3, chưa nắm danh tính/cảm xúc, nhạy kiểu tóc và ánh sáng), đề xuất cải tiến.

# TÀI LIỆU
`docs/architecture.md`: sơ đồ khối Mermaid (offline và online) + `outputs/diagrams/architecture.png`, bảng module (chức năng, dữ liệu vào, dữ liệu ra), mô tả quy trình từng bước, sơ đồ ERD của CSDL. `README.md`: hướng dẫn cài đặt và chạy.

# TIÊU CHÍ CHUNG
- `python scripts/build_index.py` nạp đủ 1500 ảnh, mỗi ảnh có đủ 4 nhóm đặc trưng.
- `python scripts/query_cli.py --image <path>` in Top-5 giảm dần độ tương đồng và sinh đủ file trung gian.
- `pytest` pass: số chiều từng nhóm (96/260/1424/5), tổng histogram = 1, giá trị sau Min-Max trong [0,1], tổng trọng số = 1, truy vấn ảnh có sẵn thì Top-1 là chính nó với D≈0.
- Kết quả trung gian: giao diện hiển thị đủ 5 bước B1–B5; xuất đủ 12 file; tổng đóng góp có trọng số của 4 nhóm = D_total (sai số < 1e-6); tính lại D_total từ vector trong `12_trace.json` cho đúng thứ hạng Top-5.
- Code có type hint, docstring, logging rõ ràng; seed cố định để tái lập.
- Cuối mỗi giai đoạn: tóm tắt, danh sách file, kết quả test, giả định, và MỌI chỗ khác với đặc tả hoặc báo cáo gốc. Rồi DỪNG.

# QUY TẮC LÀM VIỆC
- Đầu mỗi phiên: đọc `docs/PROGRESS.md` để biết giai đoạn đã xong và các giả định đã chốt. Cuối mỗi giai đoạn: cập nhật `docs/PROGRESS.md` (việc đã làm, file, kết quả test, giả định, chỗ khác đặc tả).
- Chỉ làm đúng giai đoạn tôi giao, không tự sang giai đoạn kế tiếp, không tự thêm tính năng ngoài đặc tả.
- Sandbox có thể không có mạng: không tự tải gói hay model từ internet. Nếu thiếu thứ gì thì dừng và nói rõ tôi cần cài/tải gì và đặt ở đâu.
- Không ghi mật khẩu vào mã nguồn, không commit `.env`. Không xóa hay ghi đè `data/images/`. Chỉ thao tác trên database `cbir_faces`.
- Chạy `pytest` trước khi báo hoàn thành giai đoạn. Nếu test lỗi thì sửa hoặc báo rõ, không bỏ qua test.
- Không tự `git commit`; tôi sẽ yêu cầu khi cần.
- Luôn chạy Python, pip, pytest, streamlit qua `.venv\Scripts\python.exe -m ...` (Windows), không dùng Python hệ thống.
- Không tự cài, gỡ hay cấu hình lại MySQL Server. Nếu không kết nối được hoặc lỗi xác thực, báo lỗi nguyên văn và dừng (MySQL phiên bản mới dùng `caching_sha2_password`, không tự đổi sang plugin cũ). Kết nối bằng tài khoản trong `.env` (root) nên chỉ được thao tác trong database `cbir_faces`: không tạo/xóa/sửa database hay user khác, không đổi mật khẩu, không chạy DROP/TRUNCATE ngoài `cbir_faces`.
````

---

# PHẦN 3. PROMPT TỪNG GIAI ĐOẠN

Mỗi giai đoạn làm theo quy trình ở mục 1B.4: tạo thread mới, duyệt kế hoạch trước, rồi mới cho triển khai. Codex tự đọc `AGENTS.md`; prompt dưới đây nhắc thêm `docs/PROGRESS.md`.

## Giai đoạn 0. Khởi tạo và kiểm tra dữ liệu

````
Đọc AGENTS.md. Thực hiện GIAI ĐOẠN 0.
1. Tạo cấu trúc thư mục như đặc tả, `docs/PROGRESS.md` (nhật ký tiến độ, ghi các giả định), `requirements.txt` (ghim phiên bản), `config.yaml` (đủ tham số: bin màu, lưới LBP, tần số Gabor, lưới edge histogram, tham số HOG, trọng số, kiểu chuẩn hóa D_g, seed, đường dẫn).
2. Viết `scripts/check_dataset.py`: kiểm tra đủ 1500 ảnh đặt tên 1.jpg…1500.jpg, đọc được, kích thước 224x224, in tóm tắt (số ảnh lỗi, ảnh sai kích thước, tổng dung lượng).
3. Kiểm tra MediaPipe: chạy phát hiện landmark trên 20 ảnh ngẫu nhiên, báo số ảnh phát hiện được, nêu rõ API và phiên bản đang dùng, nếu cần tải file model thì hướng dẫn tôi tải thủ công và đặt vào đâu.
4. Xuất `outputs/diagrams/landmark_check_*.png` cho 6 ảnh có vẽ landmark để tôi kiểm bằng mắt.
5. MySQL Server (phiên bản 26.7.0) đã chạy sẵn trên máy tại 127.0.0.1:3306 (cài trực tiếp, không dùng Docker); database `cbir_faces` do tôi tạo sẵn bằng Workbench; kết nối bằng user `root` với thông tin trong `.env` (host 127.0.0.1, port 3306), không ghi mật khẩu vào mã nguồn. Hãy tạo `.env.example` (host, port, user, password, database), viết đoạn kiểm tra kết nối bằng mysql-connector-python sau khi tôi điền `.env`, kiểm tra database dùng utf8mb4, báo phiên bản MySQL và driver đang dùng. Nếu không kết nối được, báo lỗi nguyên văn và dừng, không tự cài hay cấu hình lại MySQL.
Dừng và báo cáo.
````

## Giai đoạn 1. Trích rút đặc trưng

````
Đọc AGENTS.md và docs/PROGRESS.md. Thực hiện GIAI ĐOẠN 1: cài đặt `preprocess.py`, `features/color.py`, `texture.py`, `shape.py`, `geometry.py`, `extract_all.py` đúng đặc tả.
Yêu cầu bắt buộc:
- Unit test: số chiều (96/260/1424/5); tổng mỗi histogram RGB/HSV từng kênh = 1; HSV nằm trong [0,1]; LBP tự cài đối chiếu với skimage.feature.local_binary_pattern trên 5 ảnh (cùng P, R, method); Edge Histogram không NaN; HOG đúng 1296 chiều; R1..R5 là số thực hữu hạn trong khoảng hợp lý; ảnh toàn đen/toàn trắng không gây lỗi chia cho 0.
- Chạy trên toàn bộ 1500 ảnh ở chế độ thử (chưa ghi DB): thống kê tỉ lệ landmark_ok, bảng min/max/mean/std của R1..R5, danh sách ảnh landmark_ok=0.
- Xuất `outputs/diagrams/geometry_check/` gồm 30 ảnh có vẽ landmark và các đoạn đo W_f, H_f, D_eyes, W_m, H_n, contour mắt, để tôi kiểm tra chỉ số landmark có đúng không (đặc biệt H_f không bị lấy theo tóc).
- In kích thước vector thật của từng nhóm và đối chiếu với con số kỳ vọng.
Dừng và báo cáo, nêu rõ mọi chỗ lệch số chiều.
````

## Giai đoạn 2. CSDL và nạp dữ liệu

````
Đọc AGENTS.md và docs/PROGRESS.md. Thực hiện GIAI ĐOẠN 2.
1. Viết `db/schema.sql` và `src/database.py` (lớp FeatureDB) đúng đặc tả, gồm cả bảng feature_meta được điền sẵn (RGB 0–47, HSV 48–95, LBP, Gabor, EdgeHist, HOG, R1..R5 với chỉ số bắt đầu/kết thúc).
2. Viết `scripts/build_index.py` (--rebuild, progress bar, bỏ qua ảnh lỗi kèm log): trích đặc trưng 1500 ảnh, lưu vector thô vào `features`, R1..R5 và landmarks vào `geometry_ratios`.
3. Chạy thật trên 1500 ảnh. Viết truy vấn SQL kiểm chứng: mỗi ảnh có đủ 4 nhóm, dim đúng, không NaN/Inf; thống kê kích thước DB.
4. Test: insert/upsert/get_matrix, tái xây dựng chỉ mục cho kết quả giống nhau (tính tái lập).
Dừng và báo cáo, kèm sơ đồ ERD (Mermaid).
````

## Giai đoạn 3. Chuẩn hóa và tìm kiếm Top-5

````
Đọc AGENTS.md và docs/PROGRESS.md. Thực hiện GIAI ĐOẠN 3.
1. `src/normalizer.py`: fit Min-Max trên ma trận CSDL cho từng nhóm, lưu vào `norm_stats`, lưu vector đã chuẩn hóa (bảng features_norm hoặc .npz). transform cho truy vấn + clip [0,1]; xử lý x_max = x_min.
2. `src/similarity.py`: Euclid từng nhóm vector hóa bằng numpy, chia sqrt(n_g) (cấu hình được), D_total theo trọng số, Top-5 với đủ trường (rank, image_id, filename, D_total, D_color, D_texture, D_shape, D_geometry, similarity). Có tham số weights và exclude_self, trả về `QueryTrace` đầy đủ (dựng trong `src/explain.py`, gồm D_g của ảnh truy vấn với cả 1500 ảnh và đóng góp có trọng số).
3. `scripts/query_cli.py --image <path> [--exclude-self] [--explain]`: in Top-5 dạng bảng, ghi query_log; với `--explain` in thêm bảng tính chi tiết của hạng 1 (Σ bình phương, D_g, chia sqrt(n_g), trọng số, đóng góp, D_total).
4. Test: ảnh có sẵn thì Top-1 là chính nó với D≈0; Top-5 sắp tăng dần D_total; trọng số tổng = 1; vector sau chuẩn hóa trong [0,1]; kết quả không đổi khi chạy lại.
5. Chạy thử 5 ảnh trong CSDL (exclude_self) và 2 ảnh ngoài CSDL (tôi sẽ cung cấp, hoặc dùng ảnh lật/crop của ảnh có sẵn), báo bảng kết quả.
6. Báo cáo riêng: phân bố D_g thô của 4 nhóm trước và sau khi chia sqrt(n_g), để chứng minh việc cân thang đo có tác dụng.
Dừng và báo cáo.
````

## Giai đoạn 4. Hiển thị kết quả trung gian và giao diện Streamlit

````
Đọc AGENTS.md và docs/PROGRESS.md. Thực hiện GIAI ĐOẠN 4: HIỂN THỊ KẾT QUẢ TRUNG GIAN của hệ thống tìm kiếm. Đây là yêu cầu bắt buộc của đề bài (2b), phải hiển thị được trên giao diện, không chỉ lưu file.
1. `src/explain.py`: dataclass QueryTrace đúng mục KẾT QUẢ TRUNG GIAN; hàm dựng bảng tính chi tiết (Σ bình phương, D_g, n_g, D_g/sqrt(n_g), trọng số, đóng góp, D_total, similarity) và hàm sinh nhận xét tự động từ D từng nhóm. Nếu Giai đoạn 3 chưa trả QueryTrace đầy đủ thì bổ sung trong similarity.search.
2. `src/viz/intermediate.py`: các hàm vẽ cho B1–B5 (nhận QueryTrace, trả Figure hoặc DataFrame) và `export_all(trace, out_dir)` sinh đủ 12 file 01…12. Biểu đồ có tiêu đề, nhãn trục, chú thích tiếng Việt, kiểm tra hiển thị dấu.
3. `app.py` (Streamlit): upload ảnh -> ảnh gốc và ảnh tiền xử lý -> nút "Tìm kiếm" -> Top-5 kèm similarity, D_total, nhận xét ngắn -> mục "Quy trình truy vấn" gồm 5 tab B1–B5 mở sẵn -> nút tải từng bước và tải .zip. Selectbox chọn ảnh kết quả để xem bảng tính chi tiết ở B4. Sidebar chỉnh 4 trọng số (chặn tìm kiếm nếu tổng khác 1). Cache trích đặc trưng theo hash ảnh: đổi trọng số chỉ tính lại D_total và xếp hạng. Xử lý lỗi: file không phải ảnh, không phát hiện mặt (cảnh báo, geometry dùng trung bình).
4. `scripts/demo_query.py`: chạy end-to-end 1 truy vấn mẫu (ảnh trong CSDL đã biến đổi nhẹ) và sinh đủ file trung gian.
5. Test: (a) đủ 12 file 01…12 tồn tại; (b) tổng đóng góp có trọng số = D_total (sai số < 1e-6); (c) tính lại D_total từ vector trong 12_trace.json cho đúng thứ hạng Top-5; (d) bảng B4 hạng 1 khớp 07_distance_breakdown.csv; (e) đổi trọng số không gọi lại hàm trích đặc trưng (đếm số lần gọi).
6. Kiểm tra app khởi động được (`streamlit run app.py --server.headless true`, dừng sau vài giây). Tôi sẽ tự chụp màn hình giao diện cho báo cáo.
7. Chạy thử 1 truy vấn, liệt kê các file sinh ra, và in bảng tính chi tiết của hạng 1 ra console để tôi đối chiếu bằng tay.
Dừng và báo cáo.
````

## Giai đoạn 5. Đánh giá

````
Đọc AGENTS.md và docs/PROGRESS.md. Thực hiện GIAI ĐOẠN 5 theo mục ĐÁNH GIÁ trong đặc tả (không có nhãn thuộc tính, không dùng Precision theo thuộc tính).
1. `scripts/run_eval.py`: (a) truy vấn biến đổi trên 200 ảnh (seed cố định), báo Top-1, Top-5, MRR tổng và theo từng loại biến đổi; (b) ablation 4 cấu hình + từng nhóm riêng + bỏ từng nhóm; (c) nhất quán nội tại: so Top-5 với 5 ảnh ngẫu nhiên về độ sáng, tông màu, R1, độ tương phản (kèm kiểm định đơn giản hoặc trung bình ± độ lệch chuẩn); (d) hiệu năng.
2. `viz/evaluation.py`: biểu đồ cột cho ablation và theo loại biến đổi; lưới Top-5 cho 15 truy vấn định tính (10 trong CSDL, 5 ngoài CSDL) lưu `outputs/eval/qualitative/`.
3. Chọn 3 ca tốt và 3 ca xấu, giải thích nguyên nhân dựa trên D từng nhóm (ví dụ tóc, ánh sáng, kính).
4. Viết `docs/evaluation.md`: bảng số liệu, phân tích, giới hạn, đề xuất cải tiến. Nhận xét trung thực: không khẳng định "cùng người", chỉ khẳng định "tương đồng về màu, kết cấu, hình dạng, tỉ lệ hình học".
Dừng và báo cáo.
````

## Giai đoạn 6. Tài liệu và đóng gói

````
Đọc AGENTS.md và docs/PROGRESS.md. Thực hiện GIAI ĐOẠN 6.
1. `docs/architecture.md`: sơ đồ khối Mermaid (offline, online), xuất `outputs/diagrams/architecture.png`; bảng module (chức năng, dữ liệu vào, dữ liệu ra); mô tả quy trình offline và online từng bước; ERD CSDL.
2. `docs/modules.md`: với từng module, mô tả hàm chính, tham số, ví dụ vào/ra thực tế lấy từ một truy vấn mẫu (kích thước vector, vài giá trị).
3. `docs/pipeline.md`: ví dụ số liệu một truy vấn từ đầu đến cuối (giá trị đặc trưng, sau Min-Max, D từng nhóm, D_total, Top-5).
4. Một mục "Khác biệt so với báo cáo gốc": liệt kê chuẩn hóa D_g chia sqrt(n_g), số ô lưới LBP/Edge/HOG, cách tính R1..R5 bằng landmark MediaPipe, xử lý landmark lỗi; để tôi cập nhật báo cáo cho đồng nhất.
5. `README.md`: cài đặt, build index, chạy CLI, chạy Streamlit, chạy test, chạy đánh giá.
6. Chạy lại toàn bộ từ đầu trong venv mới (nếu sandbox không có mạng thì báo tôi để tôi bật network_access hoặc tự chạy) để xác nhận các lệnh trong README đúng, `pytest` pass.
Dừng và báo cáo cuối cùng.
````

---

# PHẦN 4. LƯU Ý KHI LÀM VIỆC

- Sau Giai đoạn 4, tự tính tay một dòng trong bảng tính chi tiết (ví dụ D_color của hạng 1 từ các vector đã in) và đối chiếu với số trên giao diện. Nếu khớp thì cả chuỗi tính toán đáng tin.
- Với Codex app: mỗi giai đoạn dùng một thread mới, duyệt kế hoạch trước rồi mới cho ghi file. Chọn **Local**, không chọn Worktree. Đừng để một thread chạy qua nhiều giai đoạn.
- Sau Giai đoạn 2, mở Workbench kiểm tra số dòng các bảng; cuối dự án xuất ERD thật bằng Workbench cho báo cáo.
- Mỗi giai đoạn xong, kiểm tra tay rồi `git commit`, để có thể quay lại nếu giai đoạn sau làm hỏng.
- Phiên mới không nhớ phiên cũ: luôn bảo Codex đọc `docs/PROGRESS.md` và kiểm tra file đó có đủ giả định đã chốt.

- Sau Giai đoạn 1, tự mở thư mục `geometry_check/` để kiểm bằng mắt landmark và các đoạn đo trước khi cho đi tiếp. Nếu sai chỉ số, các giai đoạn sau đều sai theo.
- Nếu tỉ lệ `landmark_ok=0` cao (trên khoảng 5%), yêu cầu agent thử ngưỡng phát hiện thấp hơn hoặc dùng phương án dự phòng, và ghi rõ trong báo cáo.
- Cuối cùng, cập nhật báo cáo gốc cho khớp mục "Khác biệt so với báo cáo gốc" (chuẩn hóa √n, số ô lưới, nguồn landmark).


---

# PHẦN 5. CÔNG CỤ, CÔNG NGHỆ VÀ THUẬT TOÁN

## 5.1. Công cụ và công nghệ

| Công cụ / công nghệ | Vai trò | Lý do chọn |
|---|---|---|
| Python 3.10+, venv, pip | Ngôn ngữ chính và môi trường | Hệ sinh thái xử lý ảnh đầy đủ, ghim phiên bản bằng `requirements.txt` để tái lập |
| NumPy | Mọi phép tính vector/ma trận | Vector hóa để so khớp 1500 ảnh trong mili-giây, nền tảng của các thư viện khác |
| OpenCV (`opencv-python`) | Đọc/ghi ảnh, resize, chuyển không gian màu, Sobel, bộ lọc Gabor, vẽ minh họa | Hàm chuẩn, nhanh, đã được kiểm chứng |
| scikit-image | HOG, LBP chuẩn để đối chiếu unit test | Cài đặt HOG tham chiếu đáng tin cậy |
| MediaPipe | Phát hiện 468 điểm mốc khuôn mặt | Là bài toán học máy riêng, cài bằng pip, không cần biên dịch như dlib |
| MySQL Server 26.7.0 cài trực tiếp (InnoDB, utf8mb4) | Cơ sở dữ liệu quản trị đặc trưng | Theo yêu cầu, hỗ trợ khóa ngoại, JSON, ENUM, CHECK |
| mysql-connector-python | Driver kết nối MySQL | Driver chính thức của Oracle, thuần Python (dễ cài), hỗ trợ `executemany` ghi theo lô |
| python-dotenv | Đọc thông tin kết nối từ `.env` | Không để mật khẩu trong mã nguồn |
| Docker (không dùng trong kế hoạch này) | Chỉ là dự phòng nếu không cài được MySQL Server trực tiếp | Máy đã có MySQL Server và Workbench nên không cần |
| MySQL Workbench 8.0 CE (đã có sẵn) | Tạo database/user, xem dữ liệu, chạy truy vấn kiểm tra, xuất sơ đồ ERD, sao lưu | Có chức năng reverse-engineer ERD từ schema, phục vụ báo cáo |
| Streamlit | Giao diện tải ảnh, hiển thị Top-5 | Viết giao diện bằng Python thuần, đủ cho yêu cầu |
| Matplotlib | Vẽ histogram, HOG, Gabor, biểu đồ đóng góp, biểu đồ đánh giá | Kiểm soát chi tiết hình minh họa |
| pandas | Bảng kết quả (CSV), thống kê đánh giá | Xuất bảng gọn cho báo cáo |
| PyYAML | Đọc `config.yaml` | Tham số không hard-code |
| tqdm, logging | Thanh tiến trình, nhật ký | Theo dõi nạp 1500 ảnh, truy vết ảnh lỗi |
| pytest | Unit test | Kiểm tra số chiều, tổng histogram, miền giá trị, độ đúng của truy vấn |
| Mermaid (Markdown) | Sơ đồ khối, ERD | Viết bằng text, đưa thẳng vào tài liệu. Xuất PNG bằng mermaid-cli hoặc vẽ lại bằng draw.io/matplotlib |
| Git, VS Code, OpenAI Codex app | Quản lý mã nguồn, môi trường làm việc | Theo dõi thay đổi từng giai đoạn |

Không cần scikit-learn hay SQLAlchemy. Scipy chỉ dùng trong test để đối chiếu khoảng cách.

## 5.2. Thuật toán: tự xây dựng hay dùng thư viện

| Bước / thuật toán | Cách làm | Lý do |
|---|---|---|
| Đọc, resize ảnh về 224×224 | Thư viện (OpenCV) | Thao tác I/O chuẩn, không có giá trị học thuật khi tự làm |
| Phát hiện landmark khuôn mặt | **Thư viện (MediaPipe)** | Cần mô hình đã huấn luyện, tự làm phải có dữ liệu gán nhãn điểm mốc và huấn luyện, ngoài phạm vi đề bài |
| Chuyển RGB → HSV | Thư viện (`cv2.cvtColor`) | Công thức chuẩn, chỉ cần test miền giá trị (H ∈ [0,179] trong OpenCV phải chuẩn hóa về [0,1]) |
| Chuyển RGB → xám BT.601 | **Tự xây dựng** | Một công thức trong báo cáo (0,299R + 0,587G + 0,114B), dễ giải thích |
| Histogram RGB/HSV 16 bin, chuẩn hóa H_i = n_i/N | **Tự xây dựng** (numpy) | Là đặc trưng cốt lõi, công thức đơn giản, test được tổng = 1 |
| LBP (P=8, R=1) và Uniform LBP | **Tự xây dựng** (numpy vector hóa), đối chiếu `skimage` trong test | Báo cáo nêu công thức rõ, tự cài để giải thích được, test đối chiếu để bảo đảm đúng |
| Bộ lọc Gabor | Thư viện tạo kernel (`cv2.getGaborKernel`, `cv2.filter2D`); **tự tính** mean, std, energy | Tạo kernel Gabor là công thức chuẩn, phần thống kê đặc trưng là của đề tài |
| Gradient Sobel | Thư viện (`cv2.Sobel`) | Toán tử tích chập chuẩn |
| Độ lớn/hướng gradient, Edge Histogram theo lưới 4×4 | **Tự xây dựng** | Là đặc trưng hình dạng của đề tài, cấu hình lưới do bạn quyết định |
| HOG | Thư viện (`skimage.feature.hog`) | Chuẩn hóa block L2-Hys và gom bin phức tạp, tự cài dễ sai mà không thêm giá trị. Có test số chiều (1296) và dùng chế độ `visualize` để minh họa |
| R1…R5 từ landmark, diện tích đa giác (công thức shoelace) | **Tự xây dựng** | Đặc trưng hình học của riêng đề tài, phải giải thích được |
| Xử lý ảnh không có landmark (thay bằng trung bình) | **Tự xây dựng** | Quy tắc nghiệp vụ của hệ thống |
| Chuẩn hóa Min-Max | **Tự xây dựng** (numpy) | Công thức trong báo cáo, cần quản lý tham số fit trên CSDL và áp lại cho ảnh truy vấn (có thể đối chiếu `MinMaxScaler` trong test) |
| Khoảng cách Euclid từng nhóm | **Tự xây dựng** (numpy vector hóa), đối chiếu `scipy.spatial.distance.cdist` trong test | Công thức trong báo cáo, vector hóa để tránh vòng lặp |
| Cân thang đo D_g/√n | **Tự xây dựng** | Là bổ sung của đề tài, ghi rõ trong docs |
| D_total theo trọng số, xếp hạng Top-5 | **Tự xây dựng** (`argsort`/`argpartition`) | Cốt lõi của hệ thống tìm kiếm |
| Độ tương đồng 1/(1+D_total) | **Tự xây dựng** | Quy đổi để hiển thị |
| Biến đổi ảnh khi đánh giá (lật, đổi sáng, nhiễu, crop, xoay) | Thư viện (OpenCV/NumPy) | Chỉ là công cụ tạo dữ liệu thử |
| Chỉ số Top-1, Top-5, MRR, ablation | **Tự xây dựng** | Công thức đơn giản, kiểm soát được cách tính |
| Vẽ biểu đồ, giao diện | Thư viện (Matplotlib, Streamlit) | Không phải phần thuật toán |

## 5.3. Nguyên tắc phân chia

- **Dùng thư viện** khi bước đó là hạ tầng chuẩn (I/O, chuyển màu, tích chập) hoặc cần mô hình đã huấn luyện (landmark), hoặc cài tay dễ sai và không thêm giá trị (HOG).
- **Tự xây dựng** khi bước đó là đặc trưng, công thức hoặc quy tắc nghiệp vụ thể hiện đóng góp của đề tài (histogram, LBP, Edge Histogram, R1–R5, Min-Max, so khớp, xếp hạng).
- **Đối chiếu bằng test** mỗi phần tự cài với bản thư viện tương đương, để chứng minh phần tự làm đúng.
