# Báo Cáo Tiến Độ: Hệ Thống AI Sinh Giao Diện Web (`HTML` / `CSS` / `JS`) Từ Ảnh Thiết Kế

Tài liệu này tổng hợp **tiến độ thực hiện**, **kiến trúc kỹ thuật end-to-end**, **các vấn đề đã khắc phục** và **kế hoạch bước tiếp theo** của dự án **Pixel sang Code** (`1 Ảnh thiết kế đầu vào → 3 khối mã tách rời HTML / CSS / JS + Xem trước & Tải ZIP`).

---

## 1. Tóm tắt tiến độ & Trạng thái các phân hệ

| Phân hệ | Thành phần / Đường dẫn | Trạng thái | Kết quả & Bằng chứng thực tế |
| --- | --- | --- | --- |
| **1. Notebook Huấn luyện & Đánh giá** | [ui_to_code_kaggle_finetune_eval.ipynb](file:///D:/actvn/SIC/agent_web_tool/notebook/ui_to_code_kaggle_finetune_eval.ipynb) | **Hoàn thành & đã kiểm chứng** | Hoàn thiện quy trình 10 bước (22 cells), chuyển từ sinh 1 file tĩnh sang chuẩn **3 khối tách rời (`html`, `css`, `js`)**; pass kiểm tra JSON `nbformat=4`, AST 11/11 code cells, `node --check` 114 kịch bản JS và kiểm thử Playwright trên 10/10 mẫu Hold-out. |
| **2. Trọng số mô hình (LoRA Adapter)** | [weght/](file:///D:/actvn/SIC/agent_web_tool/weght) | **Đã có artifact trên đĩa** | Có sẵn trọng số adapter của `unsloth/Qwen3-VL-4B-Instruct-unsloth-bnb-4bit` (`r=16`, `lora_alpha=32`, `lora_dropout=0.05`), gồm `adapter_model.safetensors` (~132,2 MB), `tokenizer.json` (~12,2 MB), `adapter_config.json`, `processor_config.json`, `chat_template.jinja`. |
| **3. Dịch vụ Backend API (`uv` + FastAPI)** | [backend/](file:///D:/actvn/SIC/agent_web_tool/backend) | **Hoàn thành & pass test** | Xây dựng API `POST /api/generate` và `GET /api/health` quản lý bằng `uv` (`Python 3.12.16`, 39 gói), hỗ trợ 4 chế độ (`local`, `gradio`, `openai`, `demo`), tái sử dụng đúng logic bóc tách 3 khối & `bundle_to_single_html`. Chạy `pytest` pass **9/9 test (`7.74s`)**. |
| **4. Giao diện Web (Rust / Yew WASM)** | [frontend/](file:///D:/actvn/SIC/agent_web_tool/frontend) | **Hoàn thành & đã build** | Giao diện CSR WebAssembly (Yew `0.22`) hỗ trợ tải/kéo-thả ảnh (PNG/JPEG/WebP <= 10 MiB), xem trước `<iframe>` sandbox (Desktop/Mobile), xem tab mã nguồn rời và xuất gói `.zip` 3 tệp (`index.html`, `style.css`, `script.js`); đã có bản build trong `frontend/dist/`. |
| **5. Tổng hợp số liệu Benchmark Kaggle** | Bước 9 (`evaluation_summary.csv`) | **Đang triển khai / Chờ chạy Full Eval** | Khung chấm điểm tự động Base vs. Fine-tuned (`3-Block Complete`, `Render Pass`, `JS Interaction Pass`, `CLIP`, `SSIM`, `Overflow`, `Overlap`) đã cài đặt đầy đủ trong notebook; cần tổng hợp bảng CSV kết quả chính thức sau phiên chạy Full Eval trên Kaggle. |

---

## 2. Kiến trúc tổng thể hệ thống

Hệ thống gồm hai luồng chính: **Luồng Huấn luyện & Đánh giá trên Kaggle T4** để tạo LoRA Adapter, và **Luồng Phục vụ Ứng dụng (Frontend ↔ Backend)** để người dùng tải ảnh và nhận mã nguồn chạy thật.

```mermaid
flowchart LR
    subgraph Train["1. Huấn luyện & Đánh giá (Kaggle GPU T4)"]
        D1["3A: Playwright 8 họ UI + 10 Hold-out"] --> MIX["Tập Hybrid (~45% Rich JS)"]
        D2["3B: WebSight v0.1 Pure-CSS"] --> MIX
        D3["3C: CUSTOM_DATA_DIR"] --> MIX
        MIX --> FT["QLoRA SFT: Qwen3-VL-4B-Instruct (FP16)"]
        FT --> W["Adapter LoRA (weght/)"]
        FT --> EV["Bước 9: Eval Base vs FT (Playwright + CLIP + SSIM)"]
    end

    subgraph Serve["2. Ứng dụng Web End-to-End"]
        UI["Frontend Rust/Yew (trunk serve)"] -- "POST /api/generate (multipart image)" --> API["Backend FastAPI + uv (127.0.0.1:8000)"]
        W -. "mode=local" .-> API
        EV -. "mode=gradio (Bước 10B)" .-> API
        API -- "JSON: html, css, js, bundle_html" --> UI
    end
```

---

## 3. Các vấn đề kỹ thuật đã phát hiện và khắc phục trong kỳ báo cáo

Trong quá trình kiểm định kỹ thuật đối với notebook huấn luyện ban đầu, nhóm đã phát hiện và giải quyết triệt để **6 điểm nghẽn cốt lõi**:

1. **Lệch pha Dữ liệu & Prompt (*Prompt–Label Mismatch*):**
   - *Vấn đề cũ:* `HuggingFaceM4/WebSight` (`v0.2`) chủ yếu chứa HTML + Tailwind CDN tĩnh, không có `<script>` tương tác; trong khi prompt lại yêu cầu viết JS, khiến mô hình sau SFT học thói quen phớt lờ JavaScript.
   - *Giải pháp:* Xây dựng bộ sinh dữ liệu tương tác thật bằng Playwright (Bước 3A), ưu tiên lọc `WebSight v0.1` Pure-CSS (Bước 3B), phân tách rõ `INSTRUCTION_INTERACTIVE_3BLOCKS` với `INSTRUCTION_LAYOUT_3BLOCKS`, và oversample nhóm Rich Interactive JS đạt **~45%** tập train.
2. **Thắt cổ chai Token gây cắt cụt khối JS:**
   - *Vấn đề cũ:* `max_new_tokens = 2048` quá nhỏ cho 1 tệp gộp HTML+CSS+JS, dẫn tới cắt đứt thẻ `<script>` ở cuối tệp và vòng tự sửa lỗi cũ cắt `[:5000]`.
   - *Giải pháp:* Chuẩn hóa đầu ra thành **3 khối tách rời** (` ```html `, ` ```css `, ` ```js `), nâng `MAX_SEQ_LENGTH = 5120`, `MAX_NEW_TOKENS = 3840`, `MAX_TOTAL_CODE_CHARS = 14000`, và nâng hạn mức giữ ngữ cảnh của vòng tự sửa lỗi lên tối đa `12.000` ký tự (`4400` + `4400` + `3000`).
3. **Ngược thứ tự Chat Template giữa Train và Inference:**
   - *Vấn đề cũ:* Lúc train xếp `[text, image]` nhưng lúc suy luận lại xếp `[image, text]`.
   - *Giải pháp:* Đồng bộ tuyệt đối thứ tự `[{"type": "image", ...}, {"type": "text", ...}]` ở cả `make_conversation`, `generate_ui_code` và trong `backend/app/backends.py`.
4. **Hệ thống chấm điểm cũ không đo được khả năng JS:**
   - *Vấn đề cũ:* Trang tĩnh 0 dòng JS vẫn đạt `Render Pass = 100%`, còn hàm `test_js_interactions` bị bỏ không (*dead code*), đồng thời gọi sai kho `SALT-NLP/Design2Code`.
   - *Giải pháp:* Chuyển tập benchmark thị giác sang `SALT-NLP/Design2Code-hf`, ghép thêm 10 mẫu Hold-out tương tác độc lập (`itest_01`..`itest_10`), và kích hoạt thật `evaluate_js_interactions` kết hợp **Auto-DOM Interactive Probe** để đo `JS Interaction Pass (%)`.
5. **Lỗi tương thích môi trường Kaggle Python 3.13 (`Pillow` / `LazyModule` / `TRL`):**
   - *Vấn đề cũ:* Cài `gradio` làm lệch phiên bản `PIL.Image` vs `PIL._imaging`, và quét `sys.modules` bằng `getattr` kích hoạt `torch.onnx._internal._lazy_import` gây lỗi `onnx_ir`.
   - *Giải pháp:* Ràng buộc `Pillow` theo `_imaging` trước khi `pip install`, chỉ kiểm tra 3 module `PIL` trực tiếp bằng `sys.modules.get(...)` không chạm `LazyModule`, và bổ sung `build_compatible_sft_kwargs` tự khớp tham số theo phiên bản `trl`/`transformers`.
6. **Chưa có Backend phục vụ API cho Frontend:**
   - *Vấn đề cũ:* Frontend Rust/Yew gọi `/api/generate` qua Trunk proxy tới `127.0.0.1:8000` bị từ chối kết nối (`os error 10061`).
   - *Giải pháp:* Xây dựng hoàn chỉnh phân hệ `backend/` dùng `uv` + FastAPI, đồng bộ schema JSON 4 trường (`html`, `css`, `js`, `bundle_html`) và hỗ trợ chạy linh hoạt cả máy cục bộ lẫn chuyển tiếp sang Kaggle Gradio.

---

## 4. Chi tiết Pipeline Dữ liệu & Quy trình Huấn luyện (Bước 1–8)

### 4.1. Cấu hình siêu tham số chuẩn hóa cho Kaggle GPU T4 (14.56 GiB VRAM)

| Tham số | Giá trị chính thức (`SMOKE_TEST=False`) | Chế độ test nhanh (`SMOKE_TEST=True`) | Mục đích |
| --- | --- | --- | --- |
| `MODEL_ID` | `unsloth/Qwen3-VL-4B-Instruct-unsloth-bnb-4bit` | Như trên | Mô hình nền VLM 4-bit |
| `NUM_SYNTH_INTERACTIVE_TRAIN` / `VAL` | `96` / `8` | `18` / `4` | Mẫu tương tác JS tự sinh & chụp bằng Playwright |
| `NUM_TRAIN_WEBSIGHT` / `VAL` | `480` / `24` | `24` / `6` | Mẫu Pure-CSS trích từ `WebSight` |
| `INTERACTIVE_TARGET_RATIO` | `0.45` | `0.45` | Tỷ trọng nhóm Interactive JS sau oversample |
| `MAX_IMAGE_SIDE` | `960` px | `960` px | Giới hạn kích thước ảnh tối ưu vision tokens |
| `MAX_SEQ_LENGTH` / `MAX_NEW_TOKENS` | `5120` / `3840` | `5120` / `3840` | Đủ chỗ cho ảnh + prompt + 3 khối mã đầy đủ |
| `LORA_R` / `LORA_ALPHA` | `16` / `32` | `16` / `32` | Đóng băng vision, fine-tune nhánh language (attention + MLP) |
| `NUM_EPOCHS` / `LEARNING_RATE` | `2` / `1e-4` | `max_steps=20` / `1e-4` | Batch hiệu dụng `1 × 8 = 8`, `fp16=True`, `max_grad_norm=0.3` |

### 4.2. Nguồn dữ liệu Hybrid 3 khối
- **Nhóm 1 — Bộ mẫu Interactive tự sinh bằng Playwright (Bước 3A):** Gồm 8 họ giao diện thực tế (Form đăng nhập/đăng ký, Bảng lọc đơn hàng, Dashboard KPI & Tabs, Modal quản lý khóa API, Accordion FAQ, Giỏ hàng + mã giảm giá `SAVE10`, Todo Checklist, Bộ tính giá Slider SaaS) kết hợp 8 bảng màu `PALETTES` và song ngữ Việt/Anh. Toàn bộ được render qua Chromium `1280×800` để lấy ảnh thực tế làm đầu vào; riêng 10 mẫu Hold-out (`itest_01`..`itest_10`) phải pass `assert gt_rate == 100.0` trước khi đưa vào tập test.
- **Nhóm 2 — `HuggingFaceM4/WebSight` lọc Pure-CSS (Bước 3B):** Ưu tiên `v0.1` (dự phòng `v0.2`), loại bỏ mọi mẫu dùng `tailwindcss` CDN hoặc CSS ngắn `< 120` ký tự; bổ sung JS tương tác tối thiểu với trang có `<form>`/`<button>`/`<input>` hoặc dùng `INSTRUCTION_LAYOUT_3BLOCKS` cho trang tĩnh.
- **Nhóm 3 — Dữ liệu tùy chỉnh `CUSTOM_DATA_DIR` (Bước 3C):** Hỗ trợ nạp cả thư mục 3 tệp rời (`index.html`, `style.css`, `script.js`) lẫn tệp `.html` gộp tới trần `14.000` ký tự, sau đó trộn oversample (~45% Rich Interactive JS) và shuffle với `SEED = 3407`.

### 4.3. Quy trình thực thi huấn luyện & đối chiếu VRAM tối ưu
1. **Chạy Baseline trước khi gắn LoRA (Bước 5):** Sinh dự đoán trên tập test (`NUM_DESIGN2CODE_TEST + NUM_INTERACTIVE_TEST` = `26` mẫu khi `SMOKE_TEST=False`) khi chỉ nạp 1 instance model gốc trong VRAM, lưu vào `/kaggle/working/eval_base`.
2. **Gắn LoRA & SFTTrainer (Bước 6):** Nạp `val_data` làm `eval_dataset` (`eval_steps=50`, `eval_accumulation_steps=1`, `fp16_full_eval=True`, `prediction_loss_only=True`) để theo dõi validation loss không OOM.
3. **Lưu Adapter & Suy luận sau Fine-tune (Bước 7–8):** Lưu trọng số LoRA về `SAVE_ADAPTER_DIR` (tùy chọn `PUSH_TO_HUB`), suy luận lại tập test với `max_new_tokens=3840` và lưu ra `/kaggle/working/eval_ft`.

---

## 5. Khung Đánh giá Định lượng & Demo (Bước 9–10)

Notebook đánh giá song song **Model Gốc** vs. **Model Đã Fine-tune** bằng `CLIP ViT-B/32` (trên CPU) và Playwright Chromium (`1280×800` Desktop, `375×812` Mobile), xuất 4 tệp CSV (`evaluation_summary.csv`, `eval_detail_base.csv`, `eval_detail_ft.csv`, `eval_js_interactions.csv`) với 11 chỉ số:

- **Độ tuân thủ cấu trúc & Thực thi:** `3-Block Complete (%) ↑` (đủ 3 khối và kích thước thực chất HTML `>=50`, CSS `>=50`, JS `>=30` ký tự sau lọc comment), `Render Pass (%) ↑` (tải sạch, không trang trắng, `0` lỗi JS), `JS Errors Avg ↓`.
- **Tương tác JavaScript thực tế:** `JS Interaction Pass (%) ↑` (lấy `max(scripted_pass_%, auto_probe_pass_%)` trên 10 mẫu Hold-out, kiểm tra thay đổi DOM và không bị reload trang).
- **Chất lượng thị giác & Bố cục:** `CLIP Score ↑`, `SSIM ↑`, `Overflow Desktop (%) ↓`, `Overflow Mobile (%) ↓`, `Overlap Desktop (%) ↓`.
- **Bước 10 (Ứng dụng & Cải thiện lặp):** Cell 10A (`generate_with_1_feedback_round`) tự sửa lỗi 1 lượt kèm rollback an toàn dựa trên `_composite_quality_score`; Cell 10B mở giao diện **Gradio** 3 tab mã + `<iframe>` preview + xuất file `.zip`.

---

## 6. Tích hợp Ứng dụng End-to-End (`Backend uv` + `Frontend Rust/Yew`)

Phân hệ phục vụ người dùng cuối đã được dựng hoàn chỉnh và xác minh giao thức:
- **Backend ([backend/](file:///D:/actvn/SIC/agent_web_tool/backend)):**
  - Giao thức: `POST /api/generate` nhận `multipart/form-data` (trường `image`), kiểm tra PNG/JPEG/WebP tối đa `10 MiB`, trả về JSON 4 trường `{ "html", "css", "js", "bundle_html" }` khớp `GeneratedProject` của frontend.
  - Quản lý môi trường bằng `uv` (`backend/pyproject.toml`, `backend/uv.lock`, `backend/.venv`), hỗ trợ 4 chế độ chạy qua `UI_BACKEND_MODE`:
    - `local` (mặc định): Nạp adapter từ `weght/` (tự động dùng `Qwen/Qwen3-VL-4B-Instruct` nếu máy Windows không có `bitsandbytes`/CUDA 4-bit).
    - `gradio`: Chuyển tiếp suy luận sang Kaggle Gradio (`UI_GRADIO_URL`).
    - `openai`: Gọi API OpenAI-compatible Vision (`UI_OPENAI_BASE_URL`, `UI_OPENAI_MODEL`).
    - `demo`: Trả về dự án mẫu từ `frontend/demo/` để kiểm thử luồng không cần GPU.
  - **Kết quả kiểm thử đã chạy:** `uv run --no-sync --project d:\actvn\SIC\agent_web_tool\backend pytest d:\actvn\SIC\agent_web_tool\backend\tests -v` đạt **9/9 test pass trong 7.74s**.
- **Frontend ([frontend/](file:///D:/actvn/SIC/agent_web_tool/frontend)):** Chạy qua `trunk serve --proxy-backend=http://127.0.0.1:8000/api/`, hiển thị bản xem trước trong `<iframe>` CSP sandbox (chuyển đổi Desktop/Mobile), 3 tab mã nguồn và tải về `pixel-sang-code.zip`.

### Lệnh chạy thực tế trên máy Windows
```powershell
# Terminal 1: Chạy Backend tại cổng 8000 (chọn demo / gradio / local)
cd D:\actvn\SIC\agent_web_tool\backend
$env:UI_BACKEND_MODE = "demo"   # hoặc "gradio" kèm $env:UI_GRADIO_URL, hoặc bỏ để chạy "local"
uv run uvicorn app.main:app --host 127.0.0.1 --port 8000

# Terminal 2: Chạy Frontend WASM kết nối Proxy tới Backend
cd D:\actvn\SIC\agent_web_tool\frontend
trunk serve --proxy-backend=http://127.0.0.1:8000/api/
```

---

## 7. Kế hoạch công việc tiếp theo (Next Steps)

1. **Chốt bảng số liệu đánh giá Kaggle:** Chạy hoàn tất notebook ở chế độ `SMOKE_TEST = False`, thu thập và đính kèm bảng số liệu thực tế từ `evaluation_summary.csv` và `eval_js_interactions.csv` (so sánh Base vs. Fine-tuned) vào báo cáo cuối kỳ.
2. **Đóng gói môi trường suy luận thực tế:** Cài thêm nhóm phụ thuộc `--extra local` (`uv sync --extra local`) trên máy có GPU để phục vụ suy luận trực tiếp từ [weght/](file:///D:/actvn/SIC/agent_web_tool/weght), hoặc kết nối `UI_BACKEND_MODE=gradio` tới phiên Kaggle khi demo trực tiếp.
3. **Bổ sung tập mẫu thực tế (tùy chọn):** Đưa thêm các cặp ảnh/giao diện đặc thù của dự án vào `CUSTOM_DATA_DIR` nếu cần mở rộng thêm loại thành phần UI.
