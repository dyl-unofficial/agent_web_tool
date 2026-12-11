# Báo Cáo Chi Tiết Quá Trình Huấn Luyện & Kết Quả Thực Nghiệm Mô Hình `Qwen3-VL-4B` (UI → HTML/CSS/JS)

Báo cáo này tổng hợp chi tiết **cách thức huấn luyện**, **tham số thực thi**, **diễn biến tài nguyên/thời gian** và **kết quả thực nghiệm định lượng** được ghi nhận trực tiếp từ nhật ký phiên chạy Kaggle (`tải xuống.txt`, tổng thời gian **`19766.7s` ≈ 5 giờ 29 phút 27 giây**) trên notebook [ui_to_code_kaggle_finetune_eval.ipynb](file:///D:/actvn/SIC/agent_web_tool/notebook/ui_to_code_kaggle_finetune_eval.ipynb).

---

## 1. Môi trường thực thi & Cấu hình phần cứng

| Hạng mục | Thông số ghi nhận thực tế từ phiên chạy |
| --- | --- |
| **GPU & VRAM** | **1 × NVIDIA Tesla T4** — VRAM vật lý **`14.56 GB`** (`14.562 GB`), Compute Capability `7.5` (`CUDA Toolkit 13.0`), `Bfloat16 = FALSE` (chạy **`FP16`**) |
| **Framework & Thư viện** | `PyTorch 2.11.0+cu130`, `Transformers 5.18.0`, `Unsloth 2026.12.6` (*Fast Qwen3_Vl patching*), `Triton 3.6.0`, `Pillow 13.0.0` (`_imaging: 13.0.0`), Playwright Chromium `160.0.8195.19` (`chromium-1259`) |
| **Lưu trữ Kaggle** | `/kaggle/working` (`20 GB`), cache mô hình/dataset điều hướng sang `/kaggle/temp` |
| **Chế độ chạy** | **`FULL TRAIN (Huấn luyện chính thức)`** (`SMOKE_TEST = False`) |
| **Ngân sách ảnh & Token** | `MAX_IMAGE_SIDE = 960` px, `MAX_SEQ_LENGTH = 5120`, `MAX_NEW_TOKENS = 3840`, `MAX_TOTAL_CODE_CHARS = 14000` |

---

## 2. Dữ liệu & Phương pháp Huấn luyện (Fine-tuning)

### 2.1. Tập dữ liệu Hybrid 3 khối (`html` / `css` / `js`)
Thay vì học trên HTML tĩnh một tệp, mô hình được huấn luyện với cặp `(Ảnh thiết kế + Instruction) → 3 khối mã tách rời` (` ```html `, ` ```css `, ` ```js `), sử dụng thứ tự chat template đồng bộ `[image, text]`:

| Tập dữ liệu | Thành phần chi tiết | Số lượng thực tế | Ghi chú từ log |
| --- | --- | --- | --- |
| **Synthetic Interactive (Playwright)** | 8 họ giao diện tương tác (Form đăng nhập, Bảng lọc đơn hàng, Dashboard KPI/Tabs, Modal API key, Accordion FAQ, Giỏ hàng, Todo, Bộ tính giá Slider) chụp thật ở `1280×800` | **96** Train gốc / **8** Val | Chụp hoàn tất trong ~34s (`116.5s` → `150.7s`) |
| **WebSight v0.1 Pure-CSS** | Streaming từ `HuggingFaceM4/WebSight` (`v0.1`), lọc CSS thuần `>= 120` ký tự, loại bỏ mẫu phụ thuộc Tailwind CDN | **480** Train / **24** Val (`504/504`) | Trích tách hoàn tất trong ~30s (`150.7s` → `180.2s`) |
| **Custom Data (`CUSTOM_DATA_DIR`)** | `/kaggle/input/my-html-css-js-samples` | **0** | Không gắn dataset ngoài bổ sung trong phiên chạy này |
| **Tập Train sau Oversample & Shuffle** | Oversample nhóm Rich Interactive JS từ `96` → **`393` mẫu (`45.0%`)** + **`480` mẫu WebSight (`55.0%`)** | **873 mẫu Train** / **32 mẫu Val** | Cân bằng tỷ trọng dạy JS tương tác (~45%) |
| **Tập Test đóng băng (`eval_test_items`)** | **`16` mẫu `SALT-NLP/Design2Code-hf`** (`d2c_00`..`d2c_15`) + **`10` mẫu Hold-out Interactive** (`itest_01`..`itest_10`) | **26 mẫu Test** | 10/10 mẫu Hold-out kiểm chứng đạt **PASS 100% actions** trên ground-truth trước khi đánh giá |

### 2.2. Kiến trúc mô hình & Cấu hình QLoRA
- **Mô hình nền:** `unsloth/Qwen3-VL-4B-Instruct-unsloth-bnb-4bit` (`4,470,845,952` tổng tham số, nạp 4-bit).
- **Chiến lược LoRA:** Đóng băng nhánh thị giác (`finetune_vision_layers=False`), chỉ tinh chỉnh nhánh ngôn ngữ (`finetune_language_layers=True`, attention + MLP) với `r=16`, `lora_alpha=32`, `lora_dropout=0.05`:
  - **Số tham số huấn luyện:** **`33,030,144` / `4,470,845,952` (`0.7388%` ≈ `0.74%`)**.
- **Siêu tham số SFTTrainer:**
  - `Num examples = 873`, `Num Epochs = 2`, **`Total steps = 220`**.
  - `Batch size per device = 1`, `Gradient accumulation steps = 8` → **`Total batch size = 8`**.
  - `FP16 = True`, `BF16 = False`, `optim = "adamw_8bit"`, `learning_rate = 1e-4`, `lr_scheduler_type = "cosine"`, `max_grad_norm = 0.3`.
  - Unsloth tối ưu bộ nhớ: giữ activation cho `10 / 36` decoder layers (`4.80 GB / 5.02 GB` free VRAM budget) và bật *Double buffering (parallel H2D + compute)* cho backward pass.

---

## 3. Diễn biến Huấn luyện, Thời gian & Tài nguyên

### 3.1. Phân bổ thời gian toàn phiên Kaggle (`19766.7s` ≈ 5 giờ 29 phút)

| Giai đoạn | Mốc thời gian trong log | Thời lượng | Ghi chú vận hành |
| --- | --- | --- | --- |
| **Bước 1:** Cài đặt thư viện, Pillow & Playwright Chromium | `0.0s → 112.1s` | ~**1.9 phút** | `Pillow: 13.0.0 \| _imaging: 13.0.0 -> OK`, nhận GPU Tesla T4 |
| **Bước 2–3:** Sinh mẫu Playwright, stream WebSight & tải Design2Code-hf | `112.3s → 184.1s` | ~**1.2 phút** | `873` train, `32` val, `26` test |
| **Bước 4:** Nạp `Qwen3-VL-4B` 4-bit & sanity check 3 khối | `195.1s → 259.0s` | ~**1.1 phút** | XFormers fallback sang PyTorch attention ổn định |
| **Bước 5:** Suy luận Baseline (Model Gốc) trên `26` mẫu test | `259.3s → 5645.9s` | ~**89.8 phút** | Trung bình ~`207.2s`/mẫu (`max_new_tokens=3840`) |
| **Bước 6:** Fine-tune QLoRA (`220` steps / `2` epochs) | `5654.4s → 13035.2s` | **`122.97 phút`** | Lưu checkpoint tại step `100`, `200`, `220` |
| **Bước 7:** Lưu LoRA Adapter & Tokenizer | `13035.8s → 13037.2s` | ~**1.4 giây** | Xuất `137 MB` tại `/kaggle/working/qwen3vl4b_ui_3blocks_lora` |
| **Bước 8:** Suy luận Model Đã Fine-tune trên `26` mẫu test | `13038.8s → 19246.7s` | ~**103.5 phút** | Trung bình ~`238.8s`/mẫu (`max_new_tokens=3840`) |
| **Bước 9:** Chấm Playwright, CLIP, SSIM & `evaluate_js_interactions` | `19255.7s → 19453.2s` | ~**3.3 phút** | Xuất `evaluation_summary.csv` & `eval_js_interactions.csv` |
| **Bước 10A & 10B:** Vòng phản hồi 1 lượt + Gradio + NbConvert HTML | `19453.6s → 19766.7s` | ~**5.2 phút** | Xuất `.zip` 3 file và `__results__.html` (`1.05 MB`) |

### 3.2. Hiệu quả sử dụng VRAM & Sản phẩm lưu trữ
- **VRAM trước khi train:** `8.56 GB`.
- **Đỉnh VRAM khi train (Peak VRAM):** **`13.4 GB / 14.56 GB`** (~92% VRAM T4 — vận hành an toàn trọn vẹn `220` bước không xảy ra `OutOfMemoryError`).
- **Tiến độ checkpoint QLoRA:** Step `0 → 100` (~57.4 phút) → Step `100 → 200` (~54.8 phút) → Step `200 → 220` (~10.7 phút).
- **Trọng số Adapter LoRA đầu ra (`/kaggle/working/qwen3vl4b_ui_3blocks_lora`, tổng `137 MB`):**
  - `adapter_model.safetensors`: `127 MB` (đã đồng bộ về [weght/](file:///D:/actvn/SIC/agent_web_tool/weght) trong workspace)
  - `tokenizer.json`: `11 MB`
  - Kèm `adapter_config.json`, `chat_template.jinja`, `processor_config.json`, `tokenizer_config.json`, `README.md`.

---

## 4. Kết quả Đạt được: Đối chiếu Trước vs. Sau Fine-tune

### 4.1. Khả năng tuân thủ định dạng 3 khối (`HTML` / `CSS` / `JS`) trên 26 mẫu Test

Dữ liệu trích xuất trực tiếp từ toàn bộ 26 cặp log `[Base i/26]` và `[Fine-tuned i/26]`:

| Nhóm kiểm thử | Chỉ số | Model Gốc (Trước Fine-tune) | Model Đã Fine-tune (QLoRA) | Mức cải thiện |
| --- | --- | --- | --- | --- |
| **Toàn bộ tập Test (`26` mẫu)** | **Tỷ lệ `3-blocks=True`** | **`21 / 26` (`80.77%`)** | **`26 / 26` (`100.00%`)** | **+19.23 điểm % (0 lỗi định dạng)** |
| | Độ dài TB (`HTML / CSS / JS` ký tự) | `3086.0 / 3052.4 / 1779.2` | `2379.8 / 1631.1 / 1091.0` | Mã gọn, phân bố đồng đều hơn |
| **Design2Code (`16` mẫu: `d2c_00..15`)** | **Tỷ lệ `3-blocks=True`** | **`12 / 16` (`75.00%`)** | **`16 / 16` (`100.00%`)** | **+25.00 điểm %** |
| | Độ dài TB (`HTML / CSS / JS` ký tự) | `4082.7 / 3250.8 / 1914.6` | `3018.6 / 786.6 / 999.0` | Khắc phục hoàn toàn lỗi `JS=0` / thiếu khối |
| **Interactive Hold-out (`10` mẫu: `itest_01..10`)** | **Tỷ lệ `3-blocks=True`** | **`9 / 10` (`90.00%`)** | **`10 / 10` (`100.00%`)** | **+10.00 điểm %** |
| | Độ dài TB (`HTML / CSS / JS` ký tự) | `1491.3 / 2735.0 / 1562.4` | `1357.6 / 2982.4 / 1238.3` | Giàu CSS thuần & JS ổn định |

**Các mẫu mà Model Gốc bị thất bại (`3-blocks=False`) nhưng Model Đã Fine-tune đã sửa thành công 100%:**

| Mã mẫu | Kết quả Model Gốc (Baseline) | Kết quả Sau Fine-tune | Nhận xét |
| --- | --- | --- | --- |
| `d2c_03` | `3-blocks=False` (`HTML:3793, CSS:1825, JS:114`) | `3-blocks=True` (`HTML:3600, CSS:685, JS:999`) | Khắc phục lỗi JS ngắn/thiếu khối |
| `d2c_11` | `3-blocks=False` (`HTML:6533, CSS:7449, JS:0`) | `3-blocks=True` (`HTML:2461, CSS:982, JS:999`) | Model gốc bỏ quên hoàn toàn JS (`0` ký tự); bản FT sinh đủ 3 khối |
| `d2c_12` | `3-blocks=False` (`HTML:2275, CSS:3075, JS:114`) | `3-blocks=True` (`HTML:1465, CSS:457, JS:999`) | Chuẩn hóa cấu trúc 3 khối |
| `d2c_14` | `3-blocks=False` (`HTML:1623, CSS:1410, JS:112`) | `3-blocks=True` (`HTML:1444, CSS:218, JS:999`) | Chuẩn hóa cấu trúc 3 khối |
| `itest_04_helpdesk_modal` | `3-blocks=False` (`HTML:927, CSS:2840, JS:47`) | `3-blocks=True` (`HTML:1407, CSS:3219, JS:1338`) | Khắc phục lỗi mất logic JS trên bài toán Modal tương tác (`47` → `1338` ký tự) |

<details>
<summary>Bảng đối chiếu chi tiết từng mẫu trên toàn bộ 26 mẫu Test (Base vs. Fine-tuned)</summary>

| Mẫu Test | Base `3-blocks` | Base `(HTML / CSS / JS)` | Fine-tuned `3-blocks` | Fine-tuned `(HTML / CSS / JS)` |
| --- | --- | --- | --- | --- |
| `d2c_00` | `True` | `7619 / 5380 / 1960` | `True` | `5789 / 1386 / 999` |
| `d2c_01` | `True` | `2512 / 1705 / 1442` | `True` | `1672 / 496 / 999` |
| `d2c_02` | `True` | `5059 / 6269 / 1822` | `True` | `4470 / 1408 / 999` |
| `d2c_03` | **`False`** | `3793 / 1825 / 114` | `True` | `3600 / 685 / 999` |
| `d2c_04` | `True` | `6117 / 3791 / 2245` | `True` | `4007 / 867 / 999` |
| `d2c_05` | `True` | `5224 / 3002 / 9192` | `True` | `4835 / 517 / 999` |
| `d2c_06` | `True` | `2477 / 2520 / 1789` | `True` | `2237 / 714 / 999` |
| `d2c_07` | `True` | `4358 / 2721 / 870` | `True` | `3355 / 1162 / 999` |
| `d2c_08` | `True` | `3676 / 2647 / 2680` | `True` | `3287 / 950 / 999` |
| `d2c_09` | `True` | `2945 / 1774 / 204` | `True` | `2531 / 620 / 999` |
| `d2c_10` | `True` | `1024 / 1557 / 662` | `True` | `826 / 749 / 999` |
| `d2c_11` | **`False`** | `6533 / 7449 / 0` | `True` | `2461 / 982 / 999` |
| `d2c_12` | **`False`** | `2275 / 3075 / 114` | `True` | `1465 / 457 / 999` |
| `d2c_13` | `True` | `4431 / 4137 / 3665` | `True` | `3621 / 834 / 999` |
| `d2c_14` | **`False`** | `1623 / 1410 / 112` | `True` | `1444 / 218 / 999` |
| `d2c_15` | `True` | `5657 / 2751 / 3763` | `True` | `2698 / 540 / 999` |
| `itest_01_clinic_booking` | `True` | `1578 / 2871 / 2670` | `True` | `1387 / 2745 / 2032` |
| `itest_02_inventory_filter` | `True` | `2201 / 2551 / 1685` | `True` | `1997 / 3183 / 1411` |
| `itest_03_course_portal` | `True` | `1606 / 2513 / 1843` | `True` | `1199 / 3248 / 1115` |
| `itest_04_helpdesk_modal` | **`False`** | `927 / 2840 / 47` | `True` | `1407 / 3219 / 1338` |
| `itest_05_policy_accordion` | `True` | `1439 / 2212 / 1211` | `True` | `1068 / 2945 / 930` |
| `itest_06_cafe_checkout` | `True` | `1579 / 2938 / 1971` | `True` | `1476 / 3045 / 983` |
| `itest_07_sprint_tracker` | `True` | `1726 / 3279 / 3162` | `True` | `1240 / 3029 / 1741` |
| `itest_08_loan_estimator` | `True` | `1013 / 2538 / 662` | `True` | `1516 / 2792 / 1310` |
| `itest_09_nps_feedback` | `True` | `1202 / 2594 / 1386` | `True` | `1052 / 2870 / 981` |
| `itest_10_smarthome_hub` | `True` | `1642 / 3014 / 987` | `True` | `1234 / 2748 / 542` |

</details>

### 4.2. Kết quả kiểm chứng chuyên sâu bằng Playwright trên mẫu `itest_01_clinic_booking` (Bước 10A)
Tại dòng log `553`, vòng kiểm tra tự động trên trình duyệt Chromium đối với bản sinh **ngay lượt đầu (`v0`)** của model đã fine-tune cho kết quả đạt chuẩn tuyệt đối ở tất cả các tiêu chí:

| Chỉ số đánh giá (`itest_01_clinic_booking`) | Giá trị đo được | Đánh giá |
| --- | --- | --- |
| `strict_3blocks` / `three_block_complete` | **`1` / `1`** | Xuất đủ 3 khối chuẩn |
| `render_pass` / `js_errors` | **`1` / `0`** | Render sạch, 0 lỗi JS console/pageerror |
| **`js_pass_v0` (JS Interaction Pass)** | **`100.0%`** | Toàn bộ tương tác JS hoạt động đúng khi click/nhập |
| **`clip_score` (CLIP ViT-B/32)** | **`0.8505`** | Độ tương đồng ngữ nghĩa thị giác cao |
| **`ssim_score` (SSIM)** | **`0.9279`** | Độ khớp cấu trúc pixel rất cao (`> 0.92`) |
| `overflow_desktop` / `overflow_mobile` / `overlap_desktop` | **`0` / `0` / `0`** | Không tràn khung (1280px & 375px), không đè phần tử |
| `refined` / `accepted` | `False` / `True` | Đạt chuẩn ngay lượt sinh đầu tiên, không cần tự sửa |

---

## 5. Phân tích kỹ thuật, Giới hạn dữ liệu log & Hướng cải thiện

### 5.1. Điểm mạnh đã chứng minh
1. **Ổn định 100% cấu trúc 3 tệp (`HTML` / `CSS` / `JS`):** Sau fine-tune, tỷ lệ `3-blocks=True` tăng từ `80.77%` lên **`100%` (`26/26`)**; đặc biệt loại bỏ hoàn toàn tình trạng bỏ quên JS (`JS:0`) hoặc sinh JS cụt (`JS:47`).
2. **Chất lượng giao diện tương tác thực tế cao:** Trên `itest_01_clinic_booking`, model đạt `CLIP = 0.8505`, `SSIM = 0.9279`, `JS Interaction Pass = 100.0%`, `0` lỗi overflow/overlap và `0` lỗi JS.
3. **Chạy trọn vẹn trên 1 GPU T4 miễn phí của Kaggle:** Đỉnh VRAM `13.4 GB / 14.56 GB`, hoàn thành `220` bước trong `122.97 phút` và đóng gói adapter chỉ `137 MB` (`adapter_model.safetensors` `127 MB`).

### 5.2. Lưu ý minh bạch về số liệu & Phát hiện từ log
1. **Số liệu bảng tổng hợp 26 mẫu (`summary_df` & `js_compare_df`):** Trong tệp text log `tải xuống.txt` (dòng `544–547`), các bảng `display(summary_df)` và `display(js_compare_df)` được Jupyter kết xuất dưới dạng HTML nên không hiện văn bản các ô điểm trung bình `CLIP`/`SSIM`/`Render Pass`/`JS Interaction Pass` của cả 26 mẫu. Để trích xuất đầy đủ bảng so sánh trung bình của toàn bộ 26 mẫu, cần đọc 2 tệp đầu ra của Kaggle là `/kaggle/working/evaluation_summary.csv` và `/kaggle/working/eval_js_interactions.csv` (hoặc mở `__results__.html`).
2. **Hiện tượng lặp mẫu JS `999` ký tự trên nhóm `d2c_00..d2c_15`:** Tất cả `16/16` mẫu `Design2Code` sau fine-tune đều sinh khối `JS` có đúng `999` ký tự — đây là dấu hiệu mô hình đã học thuộc khuôn mẫu JS mặc định từ hàm `build_progressive_websight_js` khi gặp các trang bố cục dạng `WebSight`/`Design2Code`. Trong khi đó, trên 10 mẫu tương tác `itest_01..10`, độ dài JS biến thiên thực chất theo từng bài toán (`542–2032` ký tự).

### 5.3. Đề xuất cải tiến cho vòng huấn luyện tiếp theo
- **Đa dạng hóa phần JS của `WebSight`:** Thay vì một mẫu `build_progressive_websight_js` cố định (~999 ký tự), nên tạo nhiều biến thể script theo từng ngữ cảnh hoặc bổ sung mẫu thực tế từ `CUSTOM_DATA_DIR` để giảm hiện tượng thuộc mẫu ở tập tĩnh.
- **Thu thập & lưu bảng điểm CSV về repo:** Tải về `evaluation_summary.csv`, `eval_detail_base.csv`, `eval_detail_ft.csv`, và `eval_js_interactions.csv` từ output Kaggle (cùng phiên tạo ra `weght/`) để hoàn thiện bảng đối chiếu trung bình toàn tập 26 mẫu.
- **Tối ưu cấu hình `image_processor`:** Truyền `size={"longest_edge": ..., "shortest_edge": ...}` thay vì `min_pixels`/`max_pixels` ở các cell gọi processor để triệt tiêu cảnh báo `FutureWarning` của `transformers` v5.23+.
