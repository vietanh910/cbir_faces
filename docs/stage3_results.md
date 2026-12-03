# Kết quả Giai đoạn 3

## Bảy truy vấn trên chỉ mục MySQL

Dùng Min-Max fit trên 1.500 ảnh, cân thang `sqrt_dim` và trọng số Color/Texture/Shape/Geometry lần lượt là 0,20/0,25/0,35/0,20. Lấy 5 ảnh từ danh sách theo ID với `random.Random(42).sample`, loại chính ảnh truy vấn khỏi xếp hạng. Hai ảnh ngoài CSDL là [ảnh lật ngang từ 1310.jpg](../outputs/queries/stage3_examples/flip_1310.png) và [ảnh crop giữa còn 92% chiều rộng và chiều cao từ 229.jpg](../outputs/queries/stage3_examples/crop92_229.png). Ảnh crop 206 × 206 được pipeline resize về 224 × 224.

| Ảnh truy vấn | Loại chính nó | Hạng 1 | Hạng 2 | Hạng 3 | Hạng 4 | Hạng 5 |
| --- | --- | --- | --- | --- | --- | --- |
| 1310.jpg | Có | 245.jpg (0.140723) | 1459.jpg (0.151943) | 1198.jpg (0.152348) | 1200.jpg (0.154047) | 1358.jpg (0.155209) |
| 229.jpg | Có | 202.jpg (0.128480) | 14.jpg (0.138096) | 929.jpg (0.138533) | 201.jpg (0.139422) | 1405.jpg (0.139523) |
| 52.jpg | Có | 1392.jpg (0.141808) | 72.jpg (0.147039) | 40.jpg (0.150616) | 1224.jpg (0.153218) | 954.jpg (0.156030) |
| 564.jpg | Có | 422.jpg (0.141527) | 278.jpg (0.144679) | 670.jpg (0.144973) | 1228.jpg (0.145748) | 1315.jpg (0.146075) |
| 502.jpg | Có | 847.jpg (0.147149) | 507.jpg (0.152954) | 953.jpg (0.154304) | 1497.jpg (0.156857) | 963.jpg (0.157194) |
| flip_1310.png | Không | 1310.jpg (0.109761) | 1358.jpg (0.152273) | 245.jpg (0.152838) | 1122.jpg (0.154134) | 1459.jpg (0.154713) |
| crop92_229.png | Không | 229.jpg (0.063943) | 213.jpg (0.137110) | 202.jpg (0.137284) | 1271.jpg (0.137346) | 14.jpg (0.138097) |

Mỗi ô kết quả ghi tên ảnh và `D_total`. Cả 7 truy vấn có landmark hợp lệ. Mỗi ảnh biến đổi có một chiều Shape bị clip, còn 5 ảnh trong CSDL không có chiều bị clip. Ảnh nguồn đứng hạng 1 ở cả hai truy vấn biến đổi.

## Phân bố khoảng cách từng nhóm

Mỗi nhóm có 10.495 cặp so sánh từ bảy truy vấn. Bỏ năm cặp tự khớp của các truy vấn trong CSDL. Khoảng cách thô là Euclid của các vector sau Min-Max. Khoảng cách cân thang là giá trị thô chia cho √n của chính nhóm. P05 và P95 là phân vị 5% và 95%. Std là độ lệch chuẩn tổng thể.

| Nhóm | Thang đo | Mean | Std | P05 | Median | P95 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| color | Thô | 1.810184 | 0.377350 | 1.155894 | 1.832965 | 2.403072 |
| color | Chia √n | 0.184751 | 0.038513 | 0.117973 | 0.187076 | 0.245262 |
| texture | Thô | 2.886767 | 0.508317 | 2.141638 | 2.835495 | 3.796883 |
| texture | Chia √n | 0.179030 | 0.031524 | 0.132819 | 0.175850 | 0.235473 |
| shape | Thô | 9.391831 | 0.918341 | 7.952329 | 9.354730 | 10.942561 |
| shape | Chia √n | 0.248883 | 0.024336 | 0.210736 | 0.247900 | 0.289977 |
| geometry | Thô | 0.356307 | 0.148376 | 0.144613 | 0.337269 | 0.630062 |
| geometry | Chia √n | 0.159345 | 0.066356 | 0.064673 | 0.150831 | 0.281772 |

Tỷ lệ giữa trung vị lớn nhất và nhỏ nhất giảm từ **27,74×** xuống **1,64×**. Với cùng bộ trọng số, tỷ phần Shape trong tổng các đóng góp trung bình giảm từ **74,0%** nếu dùng khoảng cách thô xuống **43,4%** khi chia √n. Phép chia giảm chênh lệch thang đo giữa các nhóm trên mẫu này. Hai truy vấn biến đổi dùng để kiểm tra hoạt động của pipeline.
