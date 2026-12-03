# Một truy vấn từ ảnh đầu vào đến Top-5

Ví dụ dùng `scripts.demo_query` với seed 42. Ảnh nguồn là `1310.jpg`. Demo crop giữa còn 213 × 213 pixel, sau đó pipeline resize về 224 × 224. Ảnh crop nằm ngoài chỉ mục, vì vậy ảnh nguồn được giữ làm ứng viên. Chỉ mục có 1.500 ảnh. Các số trong bảng được làm tròn để đọc. [Ảnh truy vấn](../outputs/queries/stage4_demo_input.png) · [Thư mục kết quả demo](../outputs/queries/stage4_demo/)

```powershell
.\.venv\Scripts\python.exe -m scripts.demo_query
```

## B1 · Tiền xử lý và landmark

OpenCV giải mã byte ảnh, đổi BGR sang RGB, tạo HSV chuẩn hóa và ảnh xám BT.601. Face Landmarker tìm được 478 điểm, `landmark_ok=1`. Các độ dài và diện tích tính trong hệ tọa độ của ảnh 224 × 224.

| Đại lượng | Giá trị | Đơn vị |
| --- | ---: | --- |
| W_f | 110,086227 | px |
| H_f | 114,526047 | px |
| D_eyes | 50,028477 | px |
| W_m | 51,014946 | px |
| H_n | 33,169235 | px |
| A_eyes | 193,832784 | px² |
| A_f | 10.379,151439 | px² |

[Ảnh và lớp vẽ landmark](../outputs/queries/stage4_demo/01_preprocess_landmarks.png) · [CSV số đo](../outputs/queries/stage4_demo/01_measurements.csv)

## B2 · Đặc trưng trích được

| Nhóm | Kích thước | Giá trị thô của truy vấn |
| --- | ---: | --- |
| Màu sắc | 96 | Chiều 0 (R, bin 0) = 0,006776148. Chiều 48 (H, bin 0) = 0,382134885. |
| Kết cấu | 260 | Chiều 0 (LBP ô đầu, bin 0) = 0,006058673. Các chiều 236–238 (Gabor 0°/0,1) = [0,000325318, 0,007638133, 0,000058447]. |
| Hình dạng | 1.424 | Chiều 0 (Edge Histogram) = 0,182158098. Chiều 128 (HOG) = 0,140721798. |
| Hình học | 5 | R1–R5 = [0,961233079, 0,454448104, 0,463408977, 0,289621770, 0,018675204]. |

Ví dụ, R1 = W_f/H_f = 110,086227 / 114,526047 ≈ 0,961233079. R5 = A_eyes/A_f = 193,832784 / 10.379,151439 ≈ 0,018675204. [Giá trị histogram màu](../outputs/queries/stage4_demo/02_color_values.csv) · [LBP và Gabor](../outputs/queries/stage4_demo/03_texture_values.csv) · [Hình học](../outputs/queries/stage4_demo/05_geometry.csv)

## B3 · Min-Max

Mỗi chiều dùng min/max đã fit trên 1.500 ảnh. Công thức là `x' = (x − min) / (max − min)`, sau đó clip về [0,1]. Nếu max bằng min thì `x' = 0`. Demo có 0 chiều bị clip ở cả bốn nhóm. Cột cuối là giá trị đã chuẩn hóa của ứng viên `1310.jpg`, lấy từ cùng chỉ mục.

| Nhóm và chiều | x thô | Min | Max | x′ truy vấn | x′ ứng viên 1310 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Color 0 | 0.006776148 | 0 | 0.637834847 | 0.010623672 | 0.019747531 |
| Texture 0 | 0.006058673 | 0.002471301 | 0.071986608 | 0.051605504 | 0.084862381 |
| Texture 237 | 0.007638133 | 0.002874307 | 0.027389530 | 0.194321126 | 0.225956380 |
| Shape 128 | 0.140721798 | 0 | 0.553089380 | 0.254428685 | 0.425001949 |
| Geometry 0 (R1) | 0.961233079 | 0.791896939 | 1.469313383 | 0.249973476 | 0.254544884 |

Với R1, thế số được `(0.961233079 − 0.791896939) / (1.469313383 − 0.791896939) ≈ 0.249973476`. [Biểu đồ vector trước và sau](../outputs/queries/stage4_demo/06_vectors_before_after.png) · [Min/max và 10 chiều đầu mỗi nhóm](../outputs/queries/stage4_demo/06_feature_vector_summary.json)

## B4 · Phép tính với hạng 1

Từ các cặp vector chuẩn hóa, cộng bình phương sai khác qua **toàn bộ** chiều của từng nhóm. Lấy căn để được Euclid thô `D_g`, chia √`n_g`, rồi nhân trọng số. Ví dụ, riêng chiều đầu của Color đóng góp khoảng 0,00008324 vào Σ bình phương của nhóm Color.

| Nhóm | Σ(Q′−I′)² | Euclid thô | n_g | D_g/√n_g | Trọng số | Đóng góp |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Color | 0.007013419 | 0.083746157 | 96 | 0.008547306 | 0.20 | 0.001709461 |
| Texture | 0.907492104 | 0.952623800 | 260 | 0.059079220 | 0.25 | 0.014769805 |
| Shape | 8.285277454 | 2.878415789 | 1424 | 0.076277866 | 0.35 | 0.026697253 |
| Geometry | 0.000233403 | 0.015277520 | 5 | 0.006832315 | 0.20 | 0.001366463 |

`D_total = 0.001709461 + 0.014769805 + 0.026697253 + 0.001366463 ≈ 0.044542982`.

`similarity = 1 / (1 + 0.044542982) ≈ 0.957356487`.

B4, console và CSV lấy các giá trị chưa làm tròn từ cùng QueryTrace. [CSV tính chi tiết Top-5](../outputs/queries/stage4_demo/07_distance_breakdown.csv) · [Phân bố trên 1.500 ảnh](../outputs/queries/stage4_demo/08_distance_distribution.png)

## B5 · Xếp hạng

| Hạng | ID | Ảnh | D_total | Similarity |
| ---: | ---: | --- | ---: | ---: |
| 1 | 1313 | `1310.jpg` | 0.044542982 | 0.957356487 |
| 2 | 248 | `245.jpg` | 0.143349216 | 0.874623419 |
| 3 | 1361 | `1358.jpg` | 0.150925478 | 0.868865986 |
| 4 | 1201 | `1198.jpg` | 0.154929246 | 0.865853907 |
| 5 | 1203 | `1200.jpg` | 0.155717840 | 0.865263099 |

Hệ thống xếp theo `D_total` tăng dần, dùng ID để phân xử đồng điểm. Với hạng 1, hình học có khoảng cách cân thang nhỏ nhất và hình dạng lớn nhất. Điều này mô tả độ gần của bốn nhóm đặc trưng đối với truy vấn. [Top-10 dạng CSV](../outputs/queries/stage4_demo/09_ranking_top10.csv) · [Lưới Top-5](../outputs/queries/stage4_demo/10_top5.png) · [JSON truy vết để tính lại](../outputs/queries/stage4_demo/12_trace.json)
