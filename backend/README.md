# Backend API — Pixel sang Code

[Ứng dụng desktop Python](../frontend/README.md) gửi ảnh tới API FastAPI qua `POST /api/generate`. Máy chủ xử lý suy luận và trả mã nguồn để ứng dụng xem trước và xuất ZIP.

## Chạy API HTTP riêng

Mở terminal tại thư mục `backend/`:

### 1. Cài môi trường cơ bản (chạy `gradio`, `openai`, `demo` & test HTTP)
```powershell
uv sync
```

Nếu bạn muốn chạy mô hình cục bộ trực tiếp bằng trọng số LoRA trong [weght/](../weght) (`local` mode):
```powershell
uv sync --extra local
```

### 2. Khởi động server tại cổng `8000`

- **Chạy với adapter LoRA cục bộ trong `weght/` (`local` — mặc định):**
  ```powershell
  uv run uvicorn app.main:app --host 127.0.0.1 --port 8000
  ```
  - Tự đọc `../weght` (`UI_ADAPTER_DIR`).
  - Nếu máy có GPU NVIDIA + `bitsandbytes`, nạp 4-bit theo `unsloth/Qwen3-VL-4B-Instruct-unsloth-bnb-4bit`.
  - Nếu máy Windows không có `bitsandbytes` hoặc chạy CPU, tự động chuyển mô hình nền sang `Qwen/Qwen3-VL-4B-Instruct` (hoặc đặt thủ công qua `UI_BASE_MODEL`) để nạp cùng adapter LoRA.

- **Kết nối tới Kaggle Gradio đang bật (`gradio` — [ui_to_code_kaggle_inference_api.ipynb](../notebook/ui_to_code_kaggle_inference_api.ipynb)):**
  1. Tạo tệp `backend/.env` từ `backend/.env.example` và điền link Gradio của bạn:
     ```env
     UI_BACKEND_MODE=gradio
     UI_GRADIO_URL=https://xxxx.gradio.live
     ```
  2. Chạy server (tự động đọc `backend/.env`):
     ```powershell
     uv run --no-sync uvicorn app.main:app --host 127.0.0.1 --port 8000
     ```

- **Kết nối tới vLLM / Ollama / LM Studio / OpenRouter (`openai`):**
  ```powershell
  $env:UI_BACKEND_MODE = "openai"
  $env:UI_OPENAI_BASE_URL = "http://127.0.0.1:11434/v1"
  $env:UI_OPENAI_MODEL = "qwen3-vl:4b"
  uv run uvicorn app.main:app --host 127.0.0.1 --port 8000
  ```

- **Chế độ test nhanh không cần GPU (`demo`):**
  ```powershell
  $env:UI_BACKEND_MODE = "demo"
  uv run uvicorn app.main:app --host 127.0.0.1 --port 8000
  ```

## Kiểm tra nhanh
- Health check: `GET http://127.0.0.1:8000/api/health`
- Chạy kiểm thử:
  ```powershell
  uv run pytest -v
  ```
  *(hoặc `uv run python -m unittest discover -s tests -v`)*
