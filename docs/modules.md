# Tham chiếu module

Các ví dụ dùng cùng lượt demo với ảnh crop 213 × 213 từ `1310.jpg`, đưa về 224 × 224. Kết quả hạng 1 là `1310.jpg` (ID 1313). Số thập phân bên dưới được làm tròn để đọc. Chỉ số chiều bắt đầu từ 0. [Ảnh đầu vào](../outputs/queries/stage4_demo_input.png) · [Trace đầy đủ](../outputs/queries/stage4_demo/12_trace.json)

## Cấu hình và tiền xử lý

| Module và hàm | Tham số chính | Đầu vào và đầu ra mẫu |
| --- | --- | --- |
| `config.load_config()`, `project_path(value)`, `read_connection_settings(env_file)` | Đường dẫn cấu hình dự án hoặc `Path` của tệp môi trường | Cấu hình cho ảnh 224 × 224, seed 42, nhóm MySQL `cbir_faces`. Đường dẫn tương đối được tính từ thư mục dự án. |
| `preprocess.decode_image(path)`, `decode_image_bytes(data, source=...)` | Đường dẫn hoặc byte ảnh và tên nguồn để báo lỗi | PNG demo giải mã thành BGR uint8 kích thước `(213, 213, 3)`. JPEG được chỉnh theo hướng EXIF trước khi resize. |
| `preprocess.preprocess(path, size, detector)`, `prepare_image(bgr, size, detector)` | Ảnh BGR hoặc đường dẫn, `size=(width,height)`, detector tùy chọn | `PreprocessedImage` có RGB gốc `(213, 213, 3)`, RGB và HSV `(224, 224, 3)`, xám `(224, 224)`. HSV là float32 trong [0,1]. |
| `preprocess.open_landmark_detector(model_path, settings)` | Tệp `.task`, ngưỡng và số mặt từ cấu hình | Context manager trả detector. Ảnh demo cho 478 điểm XY. Điểm 10 ở khoảng `[113.802307, 79.060898]` px và điểm 152 ở `[112.302971, 193.577133]` px. |

## Trích đặc trưng

| Module và hàm | Tham số chính | Đầu vào và đầu ra mẫu |
| --- | --- | --- |
| `features.color.channel_histograms(image, bins, upper)`, `color_features(rgb, hsv, rgb_bins, hsv_bins)` | Mảng ba kênh, 16 bin/kênh, cận trên 255 cho RGB hoặc 1 cho HSV | Ba histogram RGB nối ba histogram HSV, tổng 96 chiều float32. Chiều 0 (bin R đầu) = 0,006776148, chiều 48 (bin H đầu) = 0,382134885. Tổng mỗi histogram xấp xỉ 1. |
| `features.texture.uniform_lbp(gray, points, radius)`, `lbp_histograms(codes, grid, bins)` | Ảnh xám uint8, P=8, R=1, lưới 2 × 2 và 59 bin | Map mã `(224, 224)`, histogram `(4, 59)`. Bin đầu ô trên trái = 0,006058673, tổng đoạn LBP có 236 chiều. |
| `features.texture.gabor_responses(gray, orientations, frequencies)`, `gabor_statistics(responses)`, `texture_details(gray, settings)` | Ảnh xám, bốn góc, hai tần số | `cv2.getGaborKernel` và `cv2.filter2D` cho đáp ứng `(8, 224, 224)` và thống kê `(8, 3)`. Bộ lọc 0°/0,1 cho mean 0,000325318, std 0,007638133, energy 0,000058447. Vector kết cấu gồm 260 chiều. |
| `features.shape.edge_histogram(gray, grid, bins)`, `hog_features(gray, settings, visualize=False)`, `shape_details(gray, settings, visualize=...)` | Ảnh xám, lưới cạnh 4 × 4, 8 hướng, tham số cell và block HOG | Edge Histogram 128 chiều có chiều đầu = 0,182158098. HOG 1.296 chiều có chiều đầu = 0,140721798. Vector nối có 1.424 chiều, ảnh HOG minh họa có kích thước `(224, 224)`. |
| `features.geometry.measure_geometry(points, settings)`, `polygon_area(points)` | XY pixel và chỉ số landmark, contour có thứ tự | `FaceGeometry` chứa `W_f=110.086227` px, `H_f=114.526047` px và `R1=0.961233079`. `polygon_area()` cho face-oval khoảng 10.379,151439 px². |
| `extract_all.extract_all(image, config, geometry_mean=..., landmark_evaluated=True, include_details=False)` | `PreprocessedImage`, cấu hình, trung bình dự phòng và cờ giữ dữ liệu minh họa | Dict có bốn vector float32 theo kích thước 96/260/1.424/5 và `landmark_ok=True` ở demo. Bật `include_details=True` để giữ map LBP, đáp ứng Gabor, Sobel và ảnh HOG từ lần trích. |

## MySQL, Min-Max và truy vấn

| Module và hàm | Tham số chính | Đầu vào và đầu ra mẫu |
| --- | --- | --- |
| `database.FeatureDB(env_file=None)`, `insert_image(filename, path, width, height, landmark_ok)`, `upsert_features(image_id, features)` | Tệp kết nối, metadata, ID và vector theo nhóm | `1310.jpg` tương ứng ID 1313 trên chỉ mục đã kiểm chứng. Vector geometry có 5 float32 và BLOB 20 byte. |
| `FeatureDB.get_matrix(group, normalized=False)`, `get_by_id(image_id)`, `stats()` | Tên nhóm, cờ đọc chuẩn hóa hoặc ID | `get_matrix("shape", normalized=True)` trả ID `(1500,)` và ma trận `(1500,1424)` cùng thứ tự. `get_by_id(1313)` có bốn vector cùng tỷ lệ và landmark JSON. |
| `normalizer.MinMaxStats.fit(matrix)`, `transform(values)`, `fit_index(db, batch_size)`, `load_index(db, batch_size)` | Ma trận thô, vector hoặc ma trận cần chuẩn hóa, kết nối và kích thước lô | Chiều R1 của truy vấn chuyển từ 0,961233079 thành 0,249973476. `transform()` trả cả vector và số chiều bị clip, bằng 0 ở cả bốn nhóm của demo. `load_index()` nạp bốn ma trận đã chuẩn hóa. |
| `similarity.extract_query(image, geometry_mean, config)`, `prepare_distances(features, index, self_row=...)`, `prepare_query(image, index, config, self_row=...)` | Ảnh đã xử lý, chỉ mục và hàng tự khớp nếu có | Bốn vector trích, bốn vector chuẩn hóa và hai bộ khoảng cách đã cân thang lưu dưới dạng `PreparedQuery`. Mỗi mảng khoảng cách có 1.500 phần tử. |
| `similarity.search(image_path, index, config, detector, weights=..., exclude_self=..., distance_scaling=...)`, `rank_query(prepared, source, index, config, ...)` | Đường dẫn hoặc truy vấn đã chuẩn bị, chỉ mục, detector và tùy chọn xếp hạng | `QueryTrace` với Top-5, Top-10 và `D_total` dài 1.500. Hạng 1 demo có `D_total=0.044542982` và `similarity=0.957356487`. |
| `explain.distance_table(trace, candidate)`, `trace.breakdown(image_id)`, `similarity_comment(candidate)` | Trace và hàng ứng viên hoặc ID | Với ID 1313, bảng có 4 dòng nhóm và dòng tổng. Đóng góp hình dạng là 0,026697253. Nhận xét cho hạng 1 là “Giống nhất về hình học, khác nhất về hình dạng.” |

## Giao diện, kiểm tra và đánh giá

| Module và hàm | Tham số chính | Đầu vào và đầu ra mẫu |
| --- | --- | --- |
| `viz.geometry_check.draw_geometry(rgb, points, geometry)` | Ảnh RGB, tất cả điểm và phép đo | Lớp vẽ BGR chỉ rõ trán 10, cằm 152, các đoạn đo và contour. Hiển thị ở hình B1. |
| `viz.intermediate.plot_preprocess(trace)`, `plot_texture(trace)`, `geometry_table(trace)`, `export_all(trace, out_dir)` | Trace và thư mục xuất | B1 lấy trực tiếp ảnh và số đo. B2 đọc 4 histogram LBP và 8 đáp ứng Gabor. CSV hình học có 30 dòng cho truy vấn và Top-5. Cả bộ có 17 tệp. |
| `app.corpus(config)`, `cached_query(digest, index_key, config, self_row, _preview, _index)`, `show_steps(trace, digest)` | Cấu hình, SHA-256 tệp, chỉ mục và ảnh xem trước | Hiển thị Top-5 và B1–B5 cho PNG demo. Sau đổi trọng số, dùng lại cache đặc trưng và Euclid, cập nhật tổng và thứ hạng. |
| `scripts.build_index.extract_dataset(config)`, `write_index(db, records, batch_size, rebuild=...)` | Cấu hình, các bản ghi trích, lô 100 và cờ dựng lại | Offline ghi 1.500 ảnh, 6.000 vector thô và 1.500 hàng hình học. `verify_index` xác nhận mỗi ảnh có đủ bốn nhóm. |
| `scripts.query_cli.run_query(db, path, index, config, detector, exclude_self=...)`, `print_trace(trace, explain)`, `scripts.demo_query.main()` | Đường dẫn ảnh hoặc tham số demo `--out-dir` | Demo crop 95% của cạnh 224 thành 213 pixel, truy vấn ảnh crop, ghi nhật ký và xuất bảng tính Top-1. |
| `scripts.check_dataset.check_dataset(images_dir, expected_names, expected_size)`, `check_landmarks(valid_images, config)`, `scripts.check_mysql.main()`, `scripts.check_features.main()`, `scripts.verify_index.main()` | Đường dẫn, danh sách tên ảnh, kích thước, cấu hình và SQL kiểm chứng | Dataset có 1.500 ảnh hợp lệ. Mẫu landmark theo seed phát hiện 20/20 và ghi 6 PNG. Kiểm chứng hình học ghi 30 PNG. MySQL 26.7.0 dùng utf8mb4. |
| `scripts.run_eval.run_eval(config, output)`, `viz.evaluation.plot_transform_metrics(frame)`, `plot_ablation(frame)`, `plot_qualitative(trace, title, source_row=...)` | Cấu hình biến đổi, bảng chỉ số hoặc trace | Báo cáo từ 1.400 truy vấn, 12 cấu hình và 15 lưới định tính. Các mẫu đánh giá và số đo ở [báo cáo đánh giá](evaluation.md). |

Xem [ví dụ tính toán từng bước](pipeline.md) để đối chiếu các giá trị trước và sau Min-Max với điểm xếp hạng.
