# CBIR ảnh chân dung phụ nữ

Hệ thống lập chỉ mục ảnh trong MySQL và tìm Top-5 theo màu sắc, kết cấu, hình dạng và tỷ lệ hình học. Streamlit hiển thị đầy đủ quy trình B1–B5 và cho tải kết quả.

## Thiết lập bằng một lệnh sau khi clone

Cài Python 3.12 x64 có Python Launcher, khởi động MySQL Server cục bộ và chuẩn bị đủ 1.500 ảnh `1.jpg` đến `1500.jpg` trong `data/images/`. Từ thư mục dự án, chạy:

```powershell
powershell -NoProfile -ExecutionPolicy RemoteSigned -File .\setup.ps1
```

Lần đầu, script tạo `.venv`, cài các gói ghim và hỏi tài khoản cùng mật khẩu MySQL nếu chưa có `.env`. Tài khoản cần quyền tạo `cbir_faces` nếu database chưa tồn tại và quyền tạo bảng, đọc, ghi dữ liệu trong đó. Script tạo database khi thiếu, tải model nếu chưa có, dựng và kiểm chứng chỉ mục, chuẩn hóa Min-Max rồi mở Streamlit tại `http://127.0.0.1:8501`.

Chạy lại cùng lệnh để dùng chỉ mục đã có. Thêm `-NoLaunch` ở cuối để chỉ chuẩn bị và kiểm tra. Các lỗi kết nối MySQL được in ra để bạn xử lý trước khi chạy lại. Nếu thay bộ ảnh hoặc cách trích đặc trưng, dùng quy trình dựng lại ở Mục 2.

## 1. Thiết lập trên Windows

Chạy các lệnh PowerShell từ thư mục gốc dự án. Dùng Python 3.12 x64 để tạo môi trường mới theo kế hoạch. Chuẩn bị database `cbir_faces` với charset `utf8mb4` trên MySQL đang chạy. Cú pháp upsert yêu cầu MySQL từ 8.0.19.

Bộ gói ghim đã được kiểm chứng trên Windows x64 với Python 3.12.10 và 3.14.7.

```powershell
if (-not (Test-Path -LiteralPath '.venv/Scripts/python.exe')) {
    py -3.12 -m venv .venv
}
$env:PYTHONUTF8 = '1'
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Chuẩn bị 1.500 ảnh `1.jpg` đến `1500.jpg`, kích thước 224 × 224, trong `data/images/`. Tải thủ công model và lưu thành `models/face_landmarker.task`. Bản MediaPipe được ghim là `0.10.32`, dùng `mp.tasks.vision.FaceLandmarker` ở chế độ `IMAGE` và phụ thuộc `opencv-contrib-python`. [Model Face Landmarker của Google (float16, phiên bản 1)](https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task)

Khi nâng cấp một `.venv` cũ đã dùng `opencv-python`, gỡ gói đó trước khi cài lại bộ ghim để môi trường chỉ có một gói cung cấp `cv2`.

```powershell
.\.venv\Scripts\python.exe -m pip uninstall -y opencv-python
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

Sao chép mẫu khi chưa có `.env`, rồi mở `.env` trong trình soạn thảo và điền mật khẩu vào `MYSQL_PASSWORD`.

```powershell
if (-not (Test-Path -LiteralPath .env)) {
    Copy-Item -LiteralPath .env.example -Destination .env
}
```

```powershell
.\.venv\Scripts\python.exe -m scripts.check_mysql
.\.venv\Scripts\python.exe -m scripts.check_dataset
.\.venv\Scripts\python.exe -m scripts.check_dataset --landmarks
```

Lệnh kiểm tra MySQL báo phiên bản server, charset và collation. Phép thử landmark lấy 20 ảnh theo seed và lưu tối đa 6 hình minh họa trong `outputs/diagrams/`. Nếu Windows báo `WinError 4551`, kiểm tra sự kiện Code Integrity cho DLL MediaPipe và áp dụng chính sách cho phép phù hợp trên máy. [Nhật ký sự cố và cách xác minh](docs/PROGRESS.md)

## 2. Dựng chỉ mục và fit Min-Max

```powershell
.\.venv\Scripts\python.exe -m scripts.build_index --rebuild
.\.venv\Scripts\python.exe -m scripts.verify_index
.\.venv\Scripts\python.exe -m src.normalizer
```

`build_index` tự áp dụng `db/schema.sql` vào database `cbir_faces` và cập nhật ảnh theo tên, giữ ID đã cấp. Lệnh ghi theo lô với kích thước trong `config.yaml`. Ảnh không đọc được được ghi log và bỏ qua. Ảnh đọc được nhưng thiếu landmark nhận vector hình học trung bình của các ảnh đo được trong bộ dữ liệu.

Chế độ `--rebuild` đồng bộ toàn bộ chỉ mục với các ảnh được trích thành công. Sau khi nạp các lô, lệnh xóa mục chỉ mục cũ không xuất hiện trong kết quả. Bỏ cờ này nếu cần giữ các mục cũ. `verify_index` chạy các truy vấn trong `db/verify_index.sql`, báo số chiều, NaN/Inf, dung lượng InnoDB và SHA-256 để đối chiếu giữa các lần chạy.

Min-Max fit trên dữ liệu thô đã lập chỉ mục và lưu vào `norm_stats` cùng `features_norm`. Mỗi lần `FeatureDB` cập nhật vector thô, hai bảng chuẩn hóa được làm mới khi truy vấn đầu tiên nạp chỉ mục, hoặc khi chạy `src.normalizer`.

## 3. Truy vấn qua CLI

```powershell
.\.venv\Scripts\python.exe -m scripts.query_cli --image data/images/229.jpg --exclude-self --explain
.\.venv\Scripts\python.exe -m scripts.demo_query
```

Tùy chọn `--exclude-self` so khớp theo đường dẫn ảnh được lập chỉ mục. CLI ghi Top-5 và `D_total` của toàn bộ ảnh, kèm ID tương ứng, vào `query_log`. CLI xuất 17 tệp thuộc 12 mục đánh số vào một thư mục truy vấn riêng. Demo crop một ảnh trong CSDL và ghi cùng bộ tệp tại `outputs/queries/stage4_demo/`.

`similarity.distance_scaling` mặc định là `sqrt_dim`. Chế độ `median` chia theo trung vị khoảng cách của từng nhóm trên các ứng viên, bỏ chính ảnh truy vấn nếu ảnh đó thuộc CSDL. Khi trung vị bằng 0, nhóm đó dùng √n. Bảng `--explain` luôn có cột `D_g/√n_g`, còn cột `D dùng` ghi giá trị thực tế dùng để xếp hạng.

## 4. Chạy Streamlit

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py --server.headless true
```

Mở địa chỉ Streamlit in trong console. Tải ảnh lên, xem ảnh gốc và ảnh tiền xử lý, rồi bấm **Tìm kiếm**. Bên dưới Top-5, mục **Quy trình truy vấn** có năm tab B1–B5. B4 cho chọn ảnh và tải CSV của bảng đang xem. Nút tải ZIP lưu bộ kết quả đầy đủ của thứ hạng đang hiển thị.

`12_trace.json` chứa cả vector chuẩn hóa của toàn bộ CSDL để tính lại thứ hạng. Nếu cập nhật chỉ mục khi Streamlit đang chạy, khởi động lại ứng dụng để nạp chỉ mục mới. Dùng Ctrl+C ở terminal để dừng ứng dụng.

## 5. Chạy kiểm thử

Chạy sau khi chuẩn bị bộ ảnh, model, `.env` và chỉ mục để kiểm thử được cả MySQL, MediaPipe và giao diện.

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

## 6. Chạy đánh giá

```powershell
.\.venv\Scripts\python.exe -m scripts.run_eval
```

Lệnh đánh giá dùng seed và các tham số trong `config.yaml`, rồi ghi bảng, biểu đồ và lưới Top-5 vào `outputs/eval/`. Phần định tính dùng 10 ảnh trong CSDL và 5 ảnh chân dung độc lập ngoài chỉ mục (`data/eval_external/external_01.jpg`–`external_05.jpg`). Có thể thay năm đường dẫn `evaluation.external_images` để thử ảnh độc lập khác. [Danh sách ảnh ngoài](data/eval_external/README.md) · [Báo cáo đánh giá](docs/evaluation.md)

## Tài liệu kỹ thuật

- [Sơ đồ offline/online, ERD và khác biệt so với báo cáo gốc](docs/architecture.md)
- [Hàm, tham số và ví dụ từng module](docs/modules.md)
- [Ví dụ số liệu từ ảnh đầu vào đến Top-5](docs/pipeline.md)
- [Nhật ký kiểm chứng từng giai đoạn](docs/PROGRESS.md)
