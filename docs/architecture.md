# Kiến trúc CBIR

## Luồng offline và online

![Sơ đồ khối dựng chỉ mục và tìm kiếm ảnh](../outputs/diagrams/architecture.png)

### Offline · dựng chỉ mục

```mermaid
flowchart LR
    O1["Ảnh gốc<br/>data/images · 1.500 ảnh"]
    O2["Tiền xử lý<br/>224 × 224 và landmark"]
    O3["Trích bốn nhóm<br/>96 / 260 / 1.424 / 5"]
    O4["Ghi MySQL theo lô<br/>ảnh, vector thô, tỷ lệ"]
    O5["Fit Min-Max<br/>từng chiều trong CSDL"]
    O6["Chỉ mục sẵn sàng<br/>norm_stats, features_norm"]
    O1 --> O2 --> O3 --> O4 --> O5 --> O6
```

1. `scripts.check_dataset` kiểm tra tên, số lượng và kích thước ảnh. `scripts.build_index` đọc ảnh theo cấu hình, bỏ qua ảnh hỏng kèm ghi log.
2. `preprocess()` đọc ảnh, đưa về 224 × 224, tạo RGB, HSV và ảnh xám BT.601. Face Landmarker chỉ phát hiện landmark. Các điểm chuẩn hóa được đổi sang tọa độ pixel.
3. `extract_all()` trích RGB/HSV, LBP/Gabor, Edge Histogram/HOG và R1–R5. Khi hình học lỗi, quy trình offline lấy trung bình từ những ảnh có kết quả hợp lệ trong tập đang dựng, gắn `landmark_ok=0` và lưu landmark SQL `NULL`.
4. `FeatureDB` ghi ảnh, vector thô và tỷ lệ theo lô 100 ảnh. Một lỗi ghi trong lô làm rollback lô đó. `verify_index` đối chiếu số ảnh, số nhóm, độ dài BLOB và NaN/Inf.
5. `fit_index()` fit Min-Max từ bốn ma trận thô của CSDL. Mỗi chiều hằng ánh xạ về 0. Hai bảng `norm_stats` và `features_norm` được thay trong cùng một giao dịch. Dựng lại chỉ mục làm mất hiệu lực các giá trị chuẩn hóa cũ.

### Online · truy vấn ảnh

```mermaid
flowchart LR
    N1["Ảnh truy vấn<br/>CLI hoặc Streamlit"]
    N2["Tiền xử lý và trích<br/>cùng pipeline offline"]
    N3["Min-Max và clip<br/>dùng tham số CSDL"]
    N4["Euclid và cân thang<br/>xếp hạng D_total"]
    N5["QueryTrace<br/>1.500 điểm và Top-5/10"]
    N6["Kết quả B1–B5<br/>CLI, Streamlit và tệp"]
    R["Snapshot MySQL trong RAM"]
    N1 --> N2 --> N3 --> N4 --> N5 --> N6
    R --> N3
    R --> N4
```

1. CLI nhận đường dẫn ảnh. Streamlit nhận byte tải lên, kiểm tra ảnh và hiển thị bản gốc cùng bản resize. Streamlit giữ chỉ mục trong `st.cache_resource`. CLI nạp một snapshot theo lần chạy.
2. Mã truy vấn tái sử dụng quy trình xây chỉ mục. Khi thiếu landmark hợp lệ, dùng vector hình học trung bình của CSDL. Truy vấn giữ cờ `landmark_ok=0` để người xem phân biệt kết quả thay thế.
3. Dùng Min-Max đã fit từ CSDL để chuẩn hóa truy vấn, clip các giá trị ngoài [0,1] và lưu số chiều bị clip.
4. NumPy tính khoảng cách Euclid theo nhóm với toàn bộ ảnh trong RAM. Chia cho √n mặc định, hoặc trung vị khi chọn `median`. Cộng theo trọng số, xếp tăng dần theo `D_total`, rồi theo ID nếu đồng điểm. `exclude_self` chỉ loại ứng viên khỏi danh sách xếp hạng.
5. `QueryTrace` lưu vector, ảnh và số đo, khoảng cách của tất cả ứng viên, đóng góp từng nhóm, Top-5 và Top-10. Khi đổi trọng số trên Streamlit, hệ thống dùng lại đặc trưng và Euclid đã cache theo SHA-256 của ảnh.
6. Streamlit hiển thị B1–B5 và cho tải tệp. CLI in Top-5, ghi `query_log` và xuất 17 tệp thuộc 12 mục đánh số. Bảng B4, console và CSV đọc cùng số liệu từ trace.

## Bảng module

| Module | Chức năng | Dữ liệu vào | Dữ liệu ra |
| --- | --- | --- | --- |
| `src/config.py` | Đọc cấu hình và thông tin kết nối | `config.yaml`, `.env` | Cấu hình và đường dẫn dự án |
| `src/preprocess.py` | Giải mã, resize, đổi hệ màu và phát hiện landmark | Đường dẫn hoặc byte ảnh, kích thước chuẩn, detector | `PreprocessedImage` |
| `src/features/color.py` | Histogram xác suất RGB và HSV | RGB uint8, HSV [0,1], số bin | 96 giá trị float32 |
| `src/features/texture.py` | LBP, Gabor | Ảnh xám, lưới và bộ lọc | 260 giá trị float32 và dữ liệu minh họa |
| `src/features/shape.py` | Sobel, Edge Histogram, HOG | Ảnh xám, lưới, cell/block | 1.424 giá trị float32 và dữ liệu minh họa |
| `src/features/geometry.py` | Đo đoạn, diện tích và R1–R5 | Landmark pixel, chỉ số và contour | 5 tỷ lệ, phép đo, tọa độ JSON |
| `src/extract_all.py` | Gộp bốn nhóm, xử lý hình học thiếu | `PreprocessedImage`, cấu hình, trung bình nếu có | Bốn vector theo nhóm và trạng thái landmark |
| `src/database.py` | Lưu và nạp chỉ mục MySQL | Ảnh, vector, tỷ lệ hoặc tên nhóm | ID, BLOB, ma trận, thống kê và nhật ký |
| `src/normalizer.py` | Fit, lưu và nạp Min-Max | Ma trận thô, `FeatureDB` | `MinMaxStats`, `NormalizedIndex` |
| `src/similarity.py` | Tính Euclid, cân thang, xếp hạng | Ảnh, snapshot trong RAM, trọng số | `PreparedQuery`, `QueryTrace` |
| `src/explain.py` | Kiểu dữ liệu và phép diễn giải kết quả | Khoảng cách, đóng góp, hàng xếp hạng | Bảng B4, nhận xét, Top-5/10 |
| `src/viz/geometry_check.py` | Vẽ landmark và đoạn đo | Ảnh RGB, landmark, `FaceGeometry` | Ảnh BGR có lớp vẽ |
| `src/viz/intermediate.py` | Vẽ và xuất B1–B5 | `QueryTrace`, thư mục xuất | Figure, DataFrame, PNG, CSV, JSON |
| `src/viz/evaluation.py` | Vẽ kết quả đánh giá | Bảng chỉ số, `QueryTrace` | Biểu đồ cột và lưới Top-5 |
| `scripts/check_*.py`, `scripts/verify_index.py` | Kiểm chứng dữ liệu, MySQL, vector và landmark | Ảnh, cấu hình, SQL kiểm tra | Thống kê, ảnh kiểm tra và mã thoát |
| `scripts/build_index.py`, `db/schema.sql` | Dựng chỉ mục và tạo bảng | Bộ ảnh, cấu hình, MySQL | Ảnh, vector thô, tỷ lệ và metadata |
| `scripts/query_cli.py`, `scripts/demo_query.py` | Truy vấn bằng terminal, minh họa đầu-cuối | Đường dẫn truy vấn hoặc ảnh crop theo seed | Top-5, bảng chi tiết, log, tệp minh họa |
| `app.py` | Tìm ảnh, xem và tải giải thích | Tệp tải lên và cài đặt tìm kiếm | Top-5, năm tab và ZIP |
| `scripts/run_eval.py` | Đánh giá tìm lại ảnh nguồn và ablation | Chỉ mục, seed và cấu hình biến đổi | CSV, biểu đồ, lưới định tính và thời gian |

Xem [tham số và ví dụ từng module](modules.md), [truy vấn mẫu từ đầu đến cuối](pipeline.md) và [báo cáo đánh giá](evaluation.md).

## ERD MySQL

[ERD xuất trực tiếp từ schema `cbir_faces` bằng MySQL Workbench](../outputs/diagrams/erd_workbench.png)

```mermaid
erDiagram
    IMAGES ||--o{ FEATURES : "có vector thô"
    IMAGES ||--o| GEOMETRY_RATIOS : "có tỷ lệ và landmark"
    FEATURES ||--o| FEATURES_NORM : "có vector chuẩn hóa"

    IMAGES {
        bigint id PK
        varchar filename UK
        varchar path
        smallint width
        smallint height
        tinyint landmark_ok
        datetime created_at
    }
    FEATURES {
        bigint image_id PK,FK
        enum group_name PK
        smallint dim
        mediumblob vector
    }
    FEATURES_NORM {
        bigint image_id PK,FK
        enum group_name PK,FK
        mediumblob vector
    }
    GEOMETRY_RATIOS {
        bigint image_id PK,FK
        float r1
        float r2
        float r3
        float r4
        float r5
        json landmarks_json
    }
    NORM_STATS {
        enum group_name PK
        smallint dim_index PK
        float min_val
        float max_val
    }
    FEATURE_META {
        enum group_name PK
        varchar sub_feature PK
        smallint start_idx
        smallint end_idx
        varchar description
    }
    QUERY_LOG {
        bigint id PK
        varchar query_path
        datetime ts
        json top5_json
        json d_total_json
    }
```

Chỉ số trong `feature_meta` bắt đầu từ 0 và bao gồm cả `start_idx` lẫn `end_idx`. Vector raw và vector chuẩn hóa dùng IEEE-754 float32 little-endian. Khóa ngoại của `features_norm` gồm cả `image_id` và `group_name` để trỏ tới đúng vector thô. `norm_stats` và `feature_meta` dùng khóa theo nhóm. `query_log` dùng khóa độc lập.

## Khác biệt so với báo cáo gốc

Đối chiếu với báo cáo bài tập lớn Nhóm 28, mục 2.2.1–2.7, trang 8–12. Cột cấu hình triển khai ghi các tham số đã chốt hoặc các bước bổ sung cho bản cập nhật báo cáo.

| Hạng mục | Báo cáo gốc | Cấu hình triển khai |
| --- | --- | --- |
| Khoảng cách và Min-Max | Mục 2.7 dùng Min-Max, Euclid và tổng trọng số cho bốn nhóm | Fit Min-Max trên CSDL, clip truy vấn và đưa chiều hằng về 0. Mặc định chia mỗi `D_g` cho √`n_g` trước khi cộng trọng số 0,20 / 0,25 / 0,35 / 0,20. Tùy chọn `median` dùng trung vị trên ứng viên, bỏ cặp tự khớp và dùng √`n_g` nếu mẫu rỗng hoặc trung vị bằng 0. |
| LBP | Mục 2.2.1 nêu histogram 256 bin hoặc Uniform LBP | Chốt `nri_uniform`, P=8, R=1, 59 bin mỗi ô. Lưới 2 × 2 có 4 ô, mỗi histogram chuẩn L1, tổng 236 chiều LBP. |
| Edge Histogram | Mục 2.3.1 nêu Sobel và histogram theo ô lưới | Lưới 4 × 4 có 16 ô, mỗi ô 8 bin hướng unsigned có trọng số độ lớn Sobel, chuẩn L1. Tổng 128 chiều. |
| HOG | Mục 2.3.2 nêu 9 bin hướng và chuẩn hóa theo block | Ảnh 224 × 224 có 7 × 7 cell (49 cell) kích thước 32 × 32. Block 2 × 2 cell và stride 1 cell tạo 6 × 6 block (36 block). L2-Hys, 36 × 4 × 9 = 1.296 chiều. |
| R1–R5 | Mục 2.4 đưa ra năm công thức tỷ lệ theo điểm mốc | Dùng MediaPipe 0.10.32 Face Landmarker cho tọa độ. R1 dùng chênh lệch ngang 234–454 chia đoạn trán–cằm 10–152. R2 dùng khoảng cách hai tâm contour mắt chia chiều rộng mặt. R3 dùng đoạn 61–291 chia chiều rộng mặt. R4 dùng đoạn 168–2 chia chiều cao mặt. R5 dùng tổng diện tích hai contour mắt chia diện tích face-oval. Diện tích tính bằng shoelace. |
| Landmark lỗi | Mục 2.4 giả định mặt gần tâm ảnh | Gắn `landmark_ok=0`, ghi cảnh báo. Offline điền trung bình từ các ảnh hợp lệ trong lần dựng. Truy vấn dùng trung bình vector hình học thô của chỉ mục. Tọa độ lưu `NULL` khi thiếu. Nếu cả tập dựng thiếu hình học hợp lệ, lệnh dừng trước khi nạp chỉ mục. |

Cân thang mặc định giúp giảm chênh lệch do số chiều. Trên phép đo Giai đoạn 3, tỷ lệ giữa trung vị lớn nhất và nhỏ nhất của bốn nhóm giảm từ 27,74× xuống 1,64×. Các kết quả đánh giá nhiều cấu hình nằm trong [báo cáo Giai đoạn 5](evaluation.md).
