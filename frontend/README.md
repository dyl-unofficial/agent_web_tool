# Pixel sang Code

Ứng dụng desktop gửi ảnh trực tiếp tới URL trong biến `UI_GRADIO_URL` của `backend/.env` bằng Gradio Client. Từ thư mục gốc, chạy:

```powershell
uv run --directory backend --locked --extra desktop python -m app.desktop
```

Chọn ảnh rồi nhấn **Sinh mã nguồn**. App gọi hàm Gradio `/demo_image_to_3files_web`, hiển thị kết quả và cho phép tải ZIP. Khi notebook cấp URL chia sẻ mới, cập nhật `UI_GRADIO_URL` trong `backend/.env` rồi mở lại app.

Để dùng [backend FastAPI](../backend/README.md), truyền URL đầy đủ qua `--endpoint`, ví dụ `--endpoint http://127.0.0.1:8000/api/generate`.
