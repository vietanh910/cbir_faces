# Đánh giá hệ thống tìm kiếm ảnh chân dung

## Phương pháp

Chỉ mục MySQL chứa 1.500 ảnh. Lấy ngẫu nhiên 200 ảnh nguồn khác nhau với seed 42. Mỗi ảnh sinh bảy truy vấn thuộc năm nhóm biến đổi. Ứng viên là toàn bộ chỉ mục, gồm cả ảnh nguồn. Một truy vấn tính là Top-1 hoặc Top-5 khi ảnh nguồn đứng đầu hoặc nằm trong năm kết quả đầu. MRR là trung bình của 1 chia cho hạng ảnh nguồn. Hạng dùng cùng quy tắc xử lý đồng điểm theo `image_id` như hệ thống. Số tổng gộp từng truy vấn, nên nhóm đổi sáng và xoay có 400 lượt mỗi nhóm do có hai điều kiện.

| Biến đổi | Thiết lập |
| --- | --- |
| Lật ngang | Phản chiếu theo chiều ngang |
| Đổi sáng | Nhân pixel với 1,30 hoặc 0,70, làm tròn và chặn trong [0,255] |
| Nhiễu Gauss | Trung bình 0, độ lệch chuẩn 12,75 trên thang 0–255, lấy mẫu riêng từng pixel và kênh |
| Crop / resize | Crop giữa, giữ ngẫu nhiên 90–95% chiều rộng và chiều cao, resize về kích thước ban đầu |
| Xoay | ±5° quanh tâm, dùng biên phản xạ |

Mọi cấu hình ablation dùng cùng 1.400 truy vấn và cùng Min-Max đã fit trên chỉ mục. Hai bộ trọng số chính là đề xuất (0,20 / 0,25 / 0,35 / 0,20) và đồng đều (0,25 mỗi nhóm). Các cấu hình chỉ dùng một nhóm hoặc bỏ một nhóm đều chia √n. Khi bỏ một nhóm, chuẩn hóa lại các trọng số đề xuất còn lại về tổng bằng 1.

Phép đo nhất quán nội tại dùng 200 ảnh nguồn chưa biến đổi. Với mỗi ảnh, loại chính ảnh đó, rồi đối chiếu năm kết quả đầu và năm ứng viên rút đều không hoàn lại. Độ sáng và độ tương phản lần lượt là trung bình và độ lệch chuẩn của ảnh xám BT.601, chia 255. Tông màu là vector RGB trung bình chia cho tổng ba kênh, so bằng khoảng cách Euclid. R1 lấy từ tỷ lệ hình học đo được. Độ sáng, độ tương phản và R1 so bằng chênh lệch tuyệt đối. Tính trung bình chênh lệch qua năm ảnh trước khi tổng hợp qua các truy vấn.

Các chỉ số đo khả năng tìm lại ảnh nguồn và mức gần nhau của các đặc trưng thị giác. Bộ ảnh không có nhãn thuộc tính hay danh tính để tính Precision theo thuộc tính hoặc đánh giá nhận dạng.

## Khả năng tìm lại ảnh nguồn

| Điều kiện | Lượt | Top-1 | Top-5 | MRR |
| --- | ---: | ---: | ---: | ---: |
| Lật ngang | 200 | 96,50% | 100,00% | 0,9792 |
| Tăng sáng 30% | 200 | 100,00% | 100,00% | 1,0000 |
| Giảm sáng 30% | 200 | 100,00% | 100,00% | 1,0000 |
| Nhiễu Gauss | 200 | 44,50% | 72,00% | 0,5698 |
| Crop / resize | 200 | 100,00% | 100,00% | 1,0000 |
| Xoay +5° | 200 | 100,00% | 100,00% | 1,0000 |
| Xoay −5° | 200 | 100,00% | 100,00% | 1,0000 |
| **Tổng** | **1.400** | **91,57%** | **96,00%** | **0,9356** |

Gộp hai mức đổi sáng cho 400/400 lượt Top-1, tương tự 400/400 lượt khi gộp hai góc xoay. Tất cả 56 lượt trượt Top-5 đều thuộc điều kiện nhiễu Gauss. Có 3/1.400 truy vấn thiếu landmark và được chấm với geometry trung bình của CSDL. [Bảng theo từng điều kiện](../outputs/eval/transform_metrics.csv) · [Bảng gộp năm nhóm](../outputs/eval/transform_family_metrics.csv) · [Biểu đồ biến đổi](../outputs/eval/transform_metrics.png) · [Kết quả từng truy vấn](../outputs/eval/transformed_queries.csv)

## Ablation

| Cấu hình | Top-1 | Top-5 | MRR |
| --- | ---: | ---: | ---: |
| Đề xuất · √n | 91,57% | 96,00% | 0,9356 |
| Đồng đều · √n | 92,93% | 96,71% | 0,9469 |
| Đề xuất · median | 96,29% | 98,79% | 0,9748 |
| Đề xuất · khoảng cách thô | 84,21% | 89,36% | 0,8652 |
| Chỉ màu sắc | 67,86% | 73,50% | 0,7076 |
| Chỉ kết cấu | 74,43% | 78,57% | 0,7622 |
| Chỉ hình dạng | 81,29% | 86,36% | 0,8371 |
| Chỉ hình học | 69,86% | 90,14% | 0,7878 |
| Bỏ màu sắc | 85,64% | 90,86% | 0,8815 |
| **Bỏ kết cấu** | **99,21%** | **100,00%** | **0,9958** |
| Bỏ hình dạng | 87,71% | 92,07% | 0,8975 |
| Bỏ hình học | 86,14% | 89,50% | 0,8776 |

Giữ nguyên trọng số đề xuất, chia √n nâng Top-1 từ 84,21% lên 91,57%. Cân thang median đạt Top-1 cao nhất trong bốn cấu hình chính. Trong phép bỏ từng nhóm, bỏ kết cấu cải thiện rõ ở nhiễu Gauss, từ 89/200 lên 190/200 lượt Top-1 và từ 144/200 lên 200/200 lượt Top-5. Kết quả phù hợp với việc LBP và Gabor phản ứng mạnh với nhiễu ở cấp pixel. Hình dạng đạt Top-1 cao nhất khi chỉ dùng một nhóm, còn hình học đạt Top-5 cao nhất trong bốn cấu hình đơn nhóm. Các lựa chọn trọng số vẫn cần được kiểm tra trên dữ liệu tách riêng trước khi đổi cấu hình vận hành. [Bảng trọng số và chỉ số](../outputs/eval/ablation.csv) · [Biểu đồ ablation](../outputs/eval/ablation.png)

## Nhất quán nội tại

Các giá trị là trung bình ± độ lệch chuẩn mẫu trên 200 truy vấn. Chênh lệch ghép cặp tính Top-5 trừ Ngẫu nhiên trên từng truy vấn. Gap nhỏ hơn biểu thị đặc trưng gần hơn.

| Chỉ số | Top-5 | 5 ảnh ngẫu nhiên | Chênh lệch ghép cặp |
| --- | ---: | ---: | ---: |
| Độ sáng | 0,0707 ± 0,0314 | 0,1552 ± 0,0628 | −0,0844 ± 0,0642 |
| Tông màu | 0,0441 ± 0,0270 | 0,0617 ± 0,0335 | −0,0176 ± 0,0247 |
| R1 | 0,0328 ± 0,0154 | 0,0502 ± 0,0254 | −0,0174 ± 0,0229 |
| Độ tương phản | 0,0412 ± 0,0166 | 0,0580 ± 0,0242 | −0,0168 ± 0,0247 |

Top-5 có chênh lệch trung bình thấp hơn ở cả bốn chỉ số. Mức giảm lớn nhất theo tỷ lệ là độ sáng, khoảng 54%. Các chỉ số này có liên hệ với những đặc trưng hệ thống đã dùng để xếp hạng, vì vậy kết quả đo mức nhất quán nội tại của bộ đặc trưng. [Bảng tổng hợp](../outputs/eval/consistency.csv) · [Kết quả ghép cặp từng truy vấn](../outputs/eval/consistency_per_query.csv)

## Hiệu năng

Đo tuần tự trên Windows 11, Intel Core i5-12500H, Python 3.14.7 và MySQL cục bộ. Mỗi hàng thời gian tổng hợp 1.400 lượt. Đầu vào phép đo là pixel đã đọc và biến đổi. Khởi tạo model, sinh biến đổi, tạo biểu đồ và ghi báo cáo nằm ngoài đồng hồ từng lượt.

| Công đoạn | Trung bình (ms) | P50 (ms) | P95 (ms) |
| --- | ---: | ---: | ---: |
| Tiền xử lý và landmark | 11,10 | 10,58 | 14,62 |
| Trích đặc trưng, gồm dữ liệu minh họa | 38,87 | 36,59 | 53,65 |
| Min-Max, Euclid và xếp hạng trên 1.500 ảnh trong RAM | 11,33 | 10,82 | 14,74 |
| Từ pixel tới kết quả | 61,29 | 58,19 | 81,04 |

Mất khoảng **249,28 ms** để kết nối và nạp chỉ mục một lần. MySQL ước tính dữ liệu cùng chỉ mục là **34,48 MiB**. Tổng dung lượng đĩa được cấp cho các tablespace riêng của `cbir_faces` là **57,08 MiB**. [Thời gian, môi trường và số byte gốc](../outputs/eval/performance.json)

## Đánh giá định tính

Đã xuất 10 lưới dùng ảnh trong CSDL với tùy chọn loại chính ảnh và 5 lưới dùng ảnh chân dung độc lập ngoài CSDL (`external_01.jpg`–`external_05.jpg`). Face Landmarker phát hiện điểm mốc trên cả năm ảnh ngoài. `D_total` hạng 1 của năm truy vấn nằm trong khoảng 0,1497–0,1920. Các ảnh ngoài có điều kiện nền, ánh sáng và kiểu tóc đa dạng, góp phần kiểm chứng độ tổng quát của đặc trưng màu, kết cấu, hình dạng và hình học trên toàn khung hình. [Danh sách ảnh ngoài](../data/eval_external/README.md) · [15 lưới Top-5](../outputs/eval/qualitative/) · [Bảng tên ảnh và kết quả](../outputs/eval/qualitative.csv)

Sáu ca dưới đây lấy riêng từ 1.400 lượt có ảnh nguồn xác định. Chọn ca tốt theo chênh lệch hạng nhất và hạng nhì, ca xấu theo hạng ảnh nguồn, ưu tiên đa dạng nhóm biến đổi. Các khoảng cách thành phần trong phần nhận xét đã chia √n.

### Ba ca tốt

- **Giảm sáng `724.jpg`.** Nguồn đứng đầu với `D_total=0,0318`, hạng nhì là 0,1855. Ánh sáng trên mặt tối đi, còn ranh giới tóc và bố cục vùng mặt vẫn gần ảnh nguồn. `D_shape=0,0120` và `D_geometry=0,0087` thấp hơn `D_color=0,0587` và `D_texture=0,0564`. [Lưới ca 1](../outputs/eval/cases/good_01.png)
- **Xoay +5° ảnh `250.jpg`.** Nguồn đứng đầu với `D_total=0,0623`, hạng nhì là 0,2158. Các đường tóc và miệng đổi hướng nhẹ, thể hiện ở `D_shape=0,1137`. Màu nền và vùng áo gần như giữ nguyên, phù hợp với `D_color=0,0031`. [Lưới ca 2](../outputs/eval/cases/good_02.png)
- **Crop / resize `825.jpg`.** Nguồn đứng đầu với `D_total=0,0475`, hạng nhì là 0,1872. Crop giữa giữ vùng mặt và phần lớn nền xanh. `D_color=0,0114` và `D_geometry=0,0100` thấp dù dịch chuyển bố cục làm `D_shape=0,0842`. [Lưới ca 3](../outputs/eval/cases/good_03.png)

### Ba ca xấu

- **Nhiễu Gauss trên `1287.jpg`.** Nguồn có kính râm và tụt xuống hạng 137, `D_total=0,1973`. Ảnh `1416.jpg` đứng đầu ở 0,1574. Nguồn gần hơn về màu và hình học, nhưng `D_texture` của nguồn là 0,4310 so với 0,2079 ở hạng 1. Ưu thế kết cấu của hạng 1 chiếm khoảng 0,0558 trong tổng có trọng số. Nhiễu nhìn thấy rõ trên nền và vùng mặt, phù hợp với kết quả ở nhóm kết cấu. [Lưới ca 1](../outputs/eval/cases/bad_01.png)
- **Lật ngang `1106.jpg`.** Nguồn vẫn trong Top-5, ở hạng 4 với `D_total=0,1514`. Ảnh `1273.jpg` đứng đầu ở 0,1391. Histogram toàn ảnh của nguồn giữ nguyên (`D_color=0`), trong khi tóc lệch và bàn tay đổi phía trên lưới ảnh. `D_shape` là 0,2819 ở nguồn so với 0,2325 ở hạng 1, và `D_texture` tương ứng là 0,1814 so với 0,1129. [Lưới ca 2](../outputs/eval/cases/bad_02.png)
- **Nhiễu Gauss trên `299.jpg`.** Nguồn ở hạng 79 với `D_total=0,1995`. Ảnh `1357.jpg` đứng đầu ở 0,1655. Nguồn có nền trơn và tóc thẳng, còn nhiễu tạo hạt rõ trên nền truy vấn. So với hạng 1, nguồn gần hơn về màu và hình học nhưng xa hơn về kết cấu (0,3597 so với 0,2105) và hình dạng (0,2143 so với 0,1631). [Lưới ca 3](../outputs/eval/cases/bad_03.png)

[Khoảng cách và đóng góp từng nhóm của sáu ca](../outputs/eval/cases.csv)

## Giới hạn và hướng cải tiến

- Các chỉ số Top-1, Top-5 và MRR đo khả năng tìm lại ảnh nguồn trong chỉ mục kín với bảy biến đổi cụ thể. Năm ảnh độc lập ngoài CSDL (`external_01.jpg`–`external_05.jpg`) được đánh giá định tính theo quan sát trực quan, chưa có nhãn danh tính để đo định lượng ngoài chỉ mục.
- Hệ thống dùng đặc trưng thị giác mức thấp Level 2–3. Các kết luận giới hạn ở tương đồng về màu, kết cấu, hình dạng và tỷ lệ hình học. Kiểu tóc, nền, góc chiếu sáng và kính có thể làm thay đổi khoảng cách. Danh tính và cảm xúc cần dữ liệu và giao thức đánh giá riêng.
- Ưu tiên thử lọc nhiễu nhẹ trước khi tính LBP/Gabor, rồi so sánh trên nhiều mức nhiễu. Thử căn chỉnh theo landmark và giới hạn một phần đặc trưng vào vùng mặt để giảm ảnh hưởng của tóc và nền.
- So sánh median với √n và các trọng số mới trên một tập kiểm thử độc lập, có ảnh chụp thực tế ngoài chỉ mục. Khảo sát thêm thay đổi tư thế và ánh sáng không đều trước khi chọn cấu hình mới.
