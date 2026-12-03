# Hướng dẫn đọc kết quả tìm kiếm trên Streamlit

Ứng dụng nhận một ảnh chân dung, so sánh với 1.500 ảnh trong chỉ mục và trả về năm ảnh có khoảng cách nhỏ nhất. Sau khi tải ảnh lên, bạn có thể xem ngay ảnh gốc và ảnh tiền xử lý. Bấm **Tìm kiếm** để xem Top-5 và mở các tab **B1–B5** để kiểm tra cách hệ thống tính điểm.

## 1. Phần Cài đặt tìm kiếm dùng để làm gì

| Ô cài đặt | Mặc định | Ảnh hưởng đến kết quả |
| --- | ---: | --- |
| **Màu sắc** | 0,20 | Tăng trọng số này để ưu tiên ảnh có phân bố màu RGB và HSV gần với ảnh truy vấn. Màu nền và trang phục cũng tham gia vào phép tính. |
| **Kết cấu** | 0,25 | Tăng trọng số này để ưu tiên ảnh có các mẫu biến thiên sáng tối cục bộ và đáp ứng bộ lọc Gabor gần nhau. Nhiễu và độ sắc nét có thể ảnh hưởng nhóm này. |
| **Hình dạng** | 0,35 | Tăng trọng số này để ưu tiên các ảnh có phân bố hướng cạnh gần nhau trên lưới ảnh. Các cạnh có thể đến từ đường nét mặt, tóc, trang phục hoặc nền. |
| **Hình học** | 0,20 | Tăng trọng số này để ưu tiên ảnh có tỷ lệ khuôn mặt gần nhau, chẳng hạn độ rộng mặt so với chiều cao hoặc khoảng cách hai mắt so với độ rộng mặt. |

**Tổng trọng số** phải bằng `1,000000` trong sai số kiểm tra của chương trình. Ví dụ, để ưu tiên màu hơn, có thể tăng màu từ `0,20` lên `0,30` và giảm hình dạng từ `0,35` xuống `0,25`, giữ hai ô còn lại. Nếu tổng sai, ứng dụng báo lỗi và vô hiệu hóa nút **Tìm kiếm**. Trọng số bằng 0 khiến nhóm đó đóng góp 0 vào điểm tổng. Khi đổi trọng số sau một lần tìm kiếm, ứng dụng dùng lại đặc trưng và khoảng cách đã lưu cho ảnh đó để xếp hạng lại.

**Cân thang đo** quyết định cách xử lý khoảng cách của từng nhóm trước khi nhân trọng số.

| Lựa chọn | Cách tính | Cách đọc kết quả |
| --- | --- | --- |
| `sqrt_dim` | Chia khoảng cách Euclid thô cho căn bậc hai số chiều của nhóm. Đây là mặc định. | Màu có 96 chiều, kết cấu 260, hình dạng 1.424 và hình học 5. Phép chia giúp giảm lợi thế về độ lớn khoảng cách chỉ do một nhóm có nhiều chiều hơn. |
| `median` | Chia khoảng cách Euclid thô cho trung vị khoảng cách của nhóm với chỉ mục ở truy vấn hiện tại. Nếu nhận diện được chính ảnh truy vấn trong chỉ mục, bỏ khoảng cách tự khớp khi tính trung vị. Nếu trung vị bằng 0, dùng `sqrt_dim` cho nhóm đó. | Mỗi nhóm được so với mức khoảng cách điển hình của chính truy vấn đó. Đổi chế độ có thể đổi điểm và thứ hạng dù giữ nguyên trọng số. |

**Loại chính ảnh truy vấn** hữu ích khi bạn tải lên một ảnh đã có trong chỉ mục và muốn xem các ảnh gần nó. Streamlit so mã SHA-256 của pixel sau giải mã ở kích thước gốc. Đổi tên, đổi metadata hoặc chuyển sang PNG mà vẫn giữ nguyên pixel thì ảnh vẫn khớp. Nếu ảnh đã crop, resize hoặc nén lại làm đổi pixel, ứng dụng báo chưa tìm thấy bản trùng và giữ danh sách ứng viên. Bật tùy chọn này sau khi tìm kiếm sẽ cập nhật thứ hạng ngay. Biểu đồ phân bố ở B4 vẫn thể hiện toàn bộ chỉ mục.

**Khôi phục mặc định** đưa bốn trọng số, cân thang đo và tùy chọn loại chính ảnh về giá trị trong `config.yaml`. Ứng dụng giữ ảnh tải lên. Nếu đã tìm kiếm, kết quả tự xếp lại theo cài đặt vừa khôi phục.

Dùng mặc định để tái hiện kết quả trong báo cáo. Nếu mục tiêu là tìm lại ảnh nguồn đã biến đổi, giữ nguyên bốn trọng số và thử `median`. Trên 1.400 truy vấn đánh giá, cấu hình này đạt Top-1 **96,29%** và Top-5 **98,79%**, so với **91,57%** và **96,00%** của `sqrt_dim` mặc định. Các tỷ lệ này đo hạng của ảnh nguồn trong bộ ảnh đã lập chỉ mục. [Báo cáo đánh giá](evaluation.md)

## 2. Ảnh tiền xử lý từ đâu mà có

**Ảnh tiền xử lý là bản RGB 224 × 224 tạo ngay từ ảnh bạn tải lên.** Dòng chữ này xuất hiện trước khi bấm **Tìm kiếm** vì giao diện đã giải mã và resize ảnh để cho xem trước.

1. Streamlit nhận byte của tệp JPEG, PNG, WebP hoặc BMP. OpenCV giải mã byte thành ảnh màu và áp hướng xoay EXIF nếu JPEG có thẻ hướng.
2. Chương trình đổi thứ tự kênh từ BGR sang RGB để hiển thị. **Ảnh gốc** trên màn hình là ảnh đã giải mã, ở kích thước gốc sau khi áp hướng. Khung hiển thị có thể thu ảnh lại cho vừa trang.
3. Nếu kích thước khác 224 × 224, chương trình resize toàn bộ khung ảnh về kích thước đó. Nếu ảnh đã đúng kích thước, chương trình dùng lại mảng RGB. Vì resize về hình vuông, ảnh chữ nhật có thể trông thay đổi tỷ lệ. Luồng tải ảnh thường giữ toàn khung, nên tóc, nền và trang phục vẫn xuất hiện trong bản tiền xử lý.
4. Từ bản RGB 224 × 224, chương trình đồng thời tạo ảnh HSV và ảnh xám để trích đặc trưng. Khi bạn bấm **Tìm kiếm**, MediaPipe Face Landmarker nhận bản RGB đã resize và trả tọa độ điểm mốc khuôn mặt.

Trong B1, **ảnh có vẽ điểm mốc** được tạo bằng cách vẽ lên bản RGB 224 × 224. Ảnh đó giúp kiểm tra vị trí đo. Các ảnh chân dung trong **Top-5** được đọc từ đường dẫn ảnh ứng viên đã lưu trong chỉ mục.

## 3. Cách đọc Top-5 ngay sau khi tìm kiếm

| Thông tin | Ý nghĩa |
| --- | --- |
| **Hạng và tên ảnh** | Hạng 1 có khoảng cách tổng nhỏ nhất trong danh sách ứng viên được giữ lại. Tên như `1310.jpg` là tên tệp trong bộ ảnh. |
| **D_total** | Tổng khoảng cách đã cân thang và nhân trọng số của bốn nhóm. Càng nhỏ thì ứng viên càng gần ảnh truy vấn theo cài đặt hiện tại. |
| **Tương đồng** | Điểm hiển thị tính theo `1 / (1 + D_total)`, nên càng cao thì ảnh đứng càng gần đầu bảng. Đây là điểm quy đổi từ khoảng cách đặc trưng. |
| **Nhận xét ngắn** | So bốn khoảng cách đã cân thang của chính ứng viên đó. Nhóm nhỏ nhất được mô tả là giống nhất, nhóm lớn nhất là khác nhất. Nhận xét dựa trên khoảng cách từng nhóm trước khi nhân trọng số, còn thứ hạng dựa trên tổng có trọng số. |

Nếu tải chính một ảnh trong bộ và để ô **Loại chính ảnh truy vấn** tắt, ảnh đó có thể lên hạng 1 với `D_total = 0` và `Tương đồng = 1`. Muốn xem các ảnh khác gần nó, bật ô này. Mức tương đồng thể hiện độ gần về đặc trưng thị giác. Việc nhận dạng danh tính cần dữ liệu và phép kiểm riêng.

## 4. Cách đọc các tab trong Quy trình truy vấn

### B1 · Tiền xử lý

B1 đặt cạnh nhau **ảnh gốc**, **ảnh 224 × 224** và **ảnh vẽ điểm mốc**. Bảng bên dưới ghi `landmark_ok` và các số đo trên ảnh 224 × 224:

| Ký hiệu | Số đo |
| --- | --- |
| `W_f`, `H_f` | Chiều rộng mặt theo chiều ngang và đoạn từ điểm mốc trên trán đến điểm mốc ở cằm, đơn vị pixel. |
| `D_eyes`, `W_m`, `H_n` | Khoảng cách giữa hai tâm mắt, độ rộng miệng và chiều cao vùng mũi, đơn vị pixel. |
| `A_eyes`, `A_f` | Tổng diện tích hai contour mắt và diện tích viền mặt, đơn vị pixel vuông. |

`landmark_ok = 1` nghĩa là có số đo hình học hợp lệ. Với `landmark_ok = 0`, ứng dụng cảnh báo, bảng để trống các số đo bị thiếu và vẫn tìm kiếm bằng vector hình học trung bình của CSDL. Vì vậy kết quả vẫn có điểm hình học, được tính từ giá trị thay thế đó.

### B2 · Trích đặc trưng

B2 có bốn tab con. Các biểu đồ và bảng cho thấy ảnh được chuyển thành những giá trị nào.

| Tab | Nội dung hiển thị |
| --- | --- |
| **Màu sắc** | Sáu histogram R, G, B, H, S, V. Mỗi kênh có 16 bin. Chiều cao cột biểu thị tỷ lệ pixel trong bin. Tổng các bin của một kênh xấp xỉ 1. Sáu kênh cho 96 giá trị. |
| **Kết cấu** | Bản đồ LBP, histogram LBP của bốn ô, tám ảnh đáp ứng Gabor và bảng mean, độ lệch chuẩn, năng lượng của từng bộ lọc. Tổng cộng 260 giá trị. |
| **Hình dạng** | Ảnh xám, độ lớn gradient Sobel, hình minh họa HOG và các bản đồ Edge Histogram. Bản đồ Edge Histogram thể hiện tỷ lệ biên độ theo hướng trong từng ô của lưới 4 × 4. Nhóm này có 1.424 giá trị. |
| **Hình học** | Bảng công thức cho `R1 = W_f/H_f`, `R2 = D_eyes/W_f`, `R3 = W_m/W_f`, `R4 = H_n/H_f` và `R5 = A_eyes/A_f`. Biểu đồ so năm tỷ lệ của truy vấn với Top-5 trước và sau Min-Max. |

### B3 · Chuẩn hóa

B3 cho biết số chiều, min, max, mean của vector truy vấn trước và sau Min-Max và số chiều bị clip của từng nhóm. Bảng chi tiết cho xem tối đa 10 chiều đầu mỗi nhóm. Các cột **Min** và **Max** tại đây là giới hạn của đúng chiều đặc trưng đó, đã tính từ bộ ảnh trong CSDL.

Với mỗi chiều, chương trình tính `(giá trị thô − Min) / (Max − Min)`. Giá trị nhỏ hơn 0 được đưa về 0, giá trị lớn hơn 1 được đưa về 1. **Số chiều bị clip** đếm các chiều cần điều chỉnh như vậy. Chiều có `Max = Min` nhận giá trị 0 theo quy tắc riêng. Khoảng cách ở B4 dùng các vector sau chuẩn hóa.

### B4 · Tính độ tương đồng

Dùng ô **Ảnh để xem bảng tính** để chọn một ứng viên trong Top-5. Mỗi nhóm trong bảng giải thích một phần của `D_total`.

| Cột | Đọc như thế nào |
| --- | --- |
| `Σ(Q−I)²` | Tổng bình phương sai khác trên mọi chiều đã chuẩn hóa của nhóm. `Q` là truy vấn và `I` là ứng viên đang chọn. |
| `D_g` | Căn bậc hai của tổng trên, tức khoảng cách Euclid thô của nhóm. |
| `n_g` và `D_g/√n_g` | Số chiều của nhóm và khoảng cách sau khi chia căn bậc hai số chiều. |
| `D dùng` | Khoảng cách thực sự dùng để tính điểm theo chế độ bạn chọn. Với `sqrt_dim`, cột này bằng `D_g/√n_g`. Với `median`, nó thể hiện kết quả cân thang theo trung vị hoặc phương án dự phòng. |
| **Trọng số** và **Đóng góp** | Lấy `D dùng × trọng số`. Đóng góp lớn hơn làm `D_total` tăng nhiều hơn. |
| `D_total` và `similarity` | Dòng tổng cộng bốn đóng góp rồi quy đổi sang `similarity = 1 / (1 + D_total)`. |

Ví dụ trong lượt demo crop từ `1310.jpg`, ứng viên `1310.jpg` có `D dùng` của màu khoảng `0,008547306`. Nhân trọng số `0,20` cho đóng góp màu `0,001709461`. Cộng cả bốn nhóm được `D_total ≈ 0,044542982`, tương ứng `similarity ≈ 0,957356487`. Biểu đồ dưới bảng cho thấy phân bố khoảng cách của toàn bộ chỉ mục và đánh dấu vị trí của năm ảnh đứng đầu. [Bảng tính demo](../outputs/queries/stage4_demo/07_distance_breakdown.csv)

### B5 · Xếp hạng

B5 có bảng **Top-10**, ảnh **Top-5** và biểu đồ cột chồng của bốn đóng góp có trọng số. Đọc tổng chiều cao mỗi cột như `D_total` của ứng viên. Mỗi đoạn màu cho biết một nhóm đóng góp bao nhiêu vào tổng. Khi hai ảnh có cùng `D_total`, chương trình ưu tiên ID nhỏ hơn để thứ tự ổn định.

## 5. Tải số liệu để đối chiếu

- **Tải CSV** lưu bảng ở bước hiện tại. Tại B4, nút CSV tải bảng của ứng viên đang chọn.
- **Tải PNG** lưu hình hoặc biểu đồ bạn đang xem.
- **Tải toàn bộ kết quả trung gian (.zip)** xuất 17 tệp thuộc 12 mục đánh số. Bảng `07_distance_breakdown.csv` trong ZIP chứa chi tiết của cả Top-5. `12_trace.json` lưu dữ liệu truy vấn, vector chuẩn hóa và điểm để đối chiếu thứ hạng.

[Mã giao diện](../app.py) · [Mã tiền xử lý](../src/preprocess.py) · [Mã tính khoảng cách](../src/similarity.py) · [Ví dụ truy vấn từ đầu đến cuối](pipeline.md)
