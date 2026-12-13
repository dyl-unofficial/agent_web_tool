# Pixel sang Code — Tinh chỉnh Qwen3-VL-4B để sinh mã web từ ảnh

Trên 26 mẫu đánh giá, số đầu ra đạt tiêu chí ba khối mã tăng từ **21 lên 26** sau tinh chỉnh. Số trang đạt kiểm tra hiển thị tăng từ 21 lên 22. Điểm tương tác JavaScript trên 10 bài giảm từ 60,00% xuống 53,33%. Kết quả cho thấy mức cải thiện về định dạng và độ giống ảnh chưa đi kèm với sự cải thiện về tương tác.

## 1. Phạm vi và nguồn dữ liệu

| Nguồn | Thông tin có thể xác nhận |
|---|---|
| Ảnh chụp bảng tổng kết và bảng kiểm thử JS do nhóm cung cấp | Chín chỉ số của hai phiên bản trên 26 mẫu và điểm từng bài trong 10 bài tương tác |
| [Notebook huấn luyện và đánh giá](notebook/ui_to_code_kaggle_finetune_eval.ipynb) | Thiết kế dữ liệu, siêu tham số mặc định và quy tắc tính điểm |
| `weght/adapter_config.json` và `weght/adapter_model.safetensors` tại máy dự án | Mô hình nền khai báo, cấu hình LoRA, kích thước và số lượng ma trận đã lưu |

Notebook hiện không lưu đầu ra thực thi. Không có nhật ký hoặc mã định danh phiên để liên kết bộ điều hợp cục bộ với bảng điểm. Vì vậy, báo cáo phân biệt **cấu hình dự kiến**, **thuộc tính tệp trọng số** và **kết quả trong bảng**. Chưa xác nhận được số mẫu sau lọc, số bước thực thi, thời gian huấn luyện, tốc độ suy luận, đỉnh VRAM hay diễn biến hàm mất mát của phiên đánh giá.

## 2. Dữ liệu và phương pháp

### 2.1. Thiết kế dữ liệu trong notebook

Mỗi mẫu ghép ảnh giao diện và chỉ dẫn với chuỗi mã đích có ba khối theo thứ tự HTML, CSS và JavaScript. [WebSight v0.1](https://huggingface.co/datasets/HuggingFaceM4/WebSight) cung cấp các cặp ảnh và mã HTML/CSS. Notebook ưu tiên v0.1, có phương án thử v0.2, lọc các mẫu phụ thuộc Tailwind CDN và yêu cầu ít nhất 120 ký tự CSS sau khi bỏ chú thích. Với mẫu có ít mã JS, quy trình bổ sung mã xử lý tương tác cơ bản.

| Nguồn | Huấn luyện dự kiến | Xác thực dự kiến | Vai trò |
|---|---:|---:|---|
| WebSight | 480 | 24 | Học ánh xạ từ ảnh sang bố cục và định dạng trang |
| Giao diện tương tác tổng hợp | 96 | 8 | Học xử lý sự kiện trên tám nhóm giao diện, chẳng hạn lọc đơn hàng và cập nhật giỏ hàng |

Notebook có thể nạp thêm mẫu tùy chỉnh. Gọi W là số mẫu WebSight sau lọc và I là số mẫu tương tác, kể cả mẫu bổ sung. Khi cả hai nhóm đều có dữ liệu, số lượt tương tác mỗi vòng là `max(I, round(W × 0,45 / 0,55))`. Lấy mẫu lặp làm tăng tần suất xuất hiện của nhóm tương tác, không tạo thêm giao diện độc lập.

Thiết kế kiểm thử dành riêng 16 ảnh Design2Code và 10 giao diện có kịch bản tương tác. Bảng tổng kết xác nhận tổng số 26 mẫu và bảng chi tiết có 10 bài JS. Cần danh sách mẫu của phiên chạy để đối chiếu nguồn từng ảnh.

### 2.2. Cấu hình tinh chỉnh và kiểm kê trọng số

[QLoRA](https://arxiv.org/abs/2305.14314) kết hợp lượng tử hóa mô hình nền với [LoRA](https://arxiv.org/abs/2106.09685). Notebook giữ cố định bộ mã hóa ảnh và các trọng số nền, sau đó tối ưu các ma trận hạng thấp trong nhánh ngôn ngữ theo phương pháp tinh chỉnh có giám sát. Sai số dự đoán token và độ chính xác của hành vi khi chạy mã là hai đại lượng cần đánh giá riêng.

| Thuộc tính | Giá trị | Căn cứ |
|---|---|---|
| Mô hình nền | `unsloth/Qwen3-VL-4B-Instruct-unsloth-bnb-4bit` | Cấu hình adapter |
| LoRA | Hạng 16, alpha 32, dropout 0,05, hệ số alpha/r bằng 2 | Cấu hình adapter |
| Ma trận đã lưu | 36 lớp × 7 phép chiếu × 2 ma trận = 504 tensor F32 | Phần đầu tệp safetensors |
| Số tham số LoRA | 33.030.144 phần tử, tổng tích các chiều của từng tensor | Tệp safetensors |
| Tối ưu hóa dự kiến | AdamW 8 bit, FP16, tốc độ học cơ sở 0,0001, lịch cosin, ngưỡng chuẩn gradient 0,3 | Notebook, bước 6 |
| Lịch huấn luyện dự kiến | 2 vòng, 1 mẫu mỗi GPU mỗi lượt, tích lũy gradient qua 8 lượt | Notebook, bước 2 và 6 |
| Giới hạn dự kiến | Cạnh ảnh tối đa 960 px, chuỗi huấn luyện tối đa 5.120 token, sinh tối đa 3.840 token mới | Notebook, bước 2 |

Mỗi lớp có bốn phép chiếu trong cơ chế tự chú ý và ba phép chiếu trong mạng truyền thẳng. Kiểu F32 mô tả cách lưu ma trận LoRA, còn 4 bit mô tả cách lượng tử hóa trọng số nền. Tệp adapter riêng lẻ không cung cấp tổng số tham số mô hình của phiên huấn luyện, nên chưa thể xác nhận tỷ lệ tham số được cập nhật.

SHA-256 của tệp adapter đã kiểm kê là `1daf516ee46654e052a7c8e33b5c621d39b754ac946a1c762a122e80b81e86e3`.

## 3. Kết quả đánh giá của nhóm

Các giá trị dưới đây lấy từ ảnh bảng kết quả. Cách diễn giải dựa trên mã chấm điểm trong notebook, bước 9. Điểm JS dùng 10 bài tương tác. Các chỉ số còn lại dùng 26 mẫu mỗi phiên bản.

| Chỉ số | Bản gốc | Sau tinh chỉnh | Ý nghĩa |
|---|---:|---:|---|
| 3-Block Complete | 80,77% | 100,00% | Đủ ba khối riêng, tối thiểu 50 ký tự HTML, 50 CSS và 30 JS sau khi bỏ chú thích |
| Render Pass | 80,77% | 84,62% | Trang tải được, không trống, không có lỗi trang hay lỗi console |
| JS Interaction Pass | 60,00% | 53,33% | Điểm trung bình của 10 bài theo quy tắc tại mục 4 |
| JS Errors Avg | 0,12 | 0,23 | Số lỗi trang và console trung bình mỗi mẫu |
| CLIP | 0,7163 | 0,7985 | Độ tương đồng cosin giữa hai vectơ đặc trưng ảnh |
| SSIM | 0,6903 | 0,7594 | Độ tương đồng cấu trúc cục bộ của hai ảnh |
| Overflow Desktop | 3,85% | 3,85% | Tỷ lệ trang tràn ngang hơn 1 px ở khung 1.280 × 800 px |
| Overflow Mobile | 26,92% | 19,23% | Tỷ lệ trang tràn ngang hơn 1 px ở khung 375 × 812 px |
| Overlap Desktop | 11,54% | 15,38% | Tỷ lệ trang có cặp phần tử độc lập chồng lấn trên 16 px² và trên 10% diện tích phần tử nhỏ hơn |

CLIP và SSIM là điểm không có đơn vị. Mức tăng tuyệt đối tương ứng là 0,0822 và 0,0691. Tỷ lệ đủ ba khối tăng 19,23 điểm phần trăm, trong khi tỷ lệ hiển thị đạt yêu cầu chỉ tăng 3,85 điểm phần trăm. Bốn trang sau tinh chỉnh có đủ mã theo tiêu chí độ dài nhưng vẫn không đạt kiểm tra hiển thị.

Số mẫu bị đánh dấu tràn ngang trên điện thoại giảm từ 7 xuống 5. Số mẫu bị đánh dấu chồng lấn trên máy tính tăng từ 3 lên 4. Khi không thể kiểm tra tràn ngang, notebook dùng giá trị mặc định 999 px. Do đó, chỉ số tràn có thể bao gồm cả trường hợp trang không tải hoặc trang trống.

## 4. Phân tích tương tác JavaScript

Trên mỗi bài, notebook lấy điểm cao hơn giữa tỷ lệ thao tác đạt theo kịch bản và điểm dò tự động. Phép dò cho 100% khi phát hiện ít nhất một thao tác làm thay đổi trạng thái DOM mà không ghi nhận lỗi trang. DOM là cấu trúc biểu diễn các phần tử của trang trong trình duyệt. Điểm tối đa theo quy tắc này chưa xác nhận toàn bộ yêu cầu chức năng.

| Mã bài | Bản gốc | Sau tinh chỉnh |
|---|---:|---:|
| `itest_01_clinic_booking` | 0% | 33,33% |
| `itest_02_inventory_filter` | 100% | 0% |
| `itest_03_course_portal` | 0% | 100% |
| `itest_04_helpdesk_modal` | 0% | 100% |
| `itest_05_policy_accordion` | 100% | 0% |
| `itest_06_cafe_checkout` | 100% | 100% |
| `itest_07_sprint_tracker` | 100% | 0% |
| `itest_08_loan_estimator` | 100% | 100% |
| `itest_09_nps_feedback` | 100% | 100% |
| `itest_10_smarthome_hub` | 0% | 0% |
| **Trung bình** | **60,00%** | **53,33%** |

Ba bài tăng điểm, ba bài giảm và bốn bài giữ nguyên. Mỗi bài giảm mất 100 điểm phần trăm, trong khi bài đặt lịch chỉ tăng 33,33 điểm phần trăm. Vì vậy, trung bình giảm 6,67 điểm phần trăm. Trong cả hai phiên bản, tất cả bài đạt 100% đều dựa vào phép dò tự động. Cần kiểm tra riêng từng hành vi theo kịch bản trước khi kết luận về tính đúng đắn của mã.

## 5. Giới hạn và khả năng tái lập

Với 26 ảnh, một mẫu tương ứng khoảng 3,85 điểm phần trăm. Kết quả mô tả tập đã kiểm thử và chưa xác lập ảnh hưởng riêng của lượng tử hóa, hạng LoRA hay tỷ lệ lấy mẫu lặp. Để tái lập phép so sánh, cần lưu cùng phiên bản notebook đã chạy, nhật ký huấn luyện, mã định danh bộ điều hợp, danh sách mẫu và hai bảng `evaluation_summary.csv`, `eval_js_interactions.csv`. Chỉ sau khi đối chiếu các tệp cùng phiên mới có thể gắn chi phí huấn luyện và kết quả đánh giá với một checkpoint cụ thể.
