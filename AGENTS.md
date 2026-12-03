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