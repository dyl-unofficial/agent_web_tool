# Pixel sang Code

Ứng dụng desktop gửi ảnh trực tiếp tới https://55384bbcf4122034b5.gradio.live bằng Gradio Client. Từ thư mục gốc, chạy:

```powershell
uv run --directory backend --locked --extra desktop python -m app.desktop
```

Chọn ảnh rồi nhấn **Sinh mã nguồn**. App gọi hàm Gradio `/demo_image_to_3files_web`, hiển thị kết quả và cho phép tải ZIP. Khi notebook cấp URL chia sẻ mới, truyền URL đó qua `--gradio-url`.

Để dùng [backend FastAPI](../backend/README.md), truyền URL đầy đủ qua `--endpoint`, ví dụ `--endpoint http://127.0.0.1:8000/api/generate`.
