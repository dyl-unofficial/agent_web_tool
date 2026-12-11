# Pixel sang Code

Giao diện Yew chạy trên WebAssembly, dùng CSS thuần. Mở trang để thử bản xem trước tương tác, các tab mã và tải ZIP từ dự án mẫu. Nút **Sinh mã nguồn** dùng API suy luận.

## Chạy trên máy

Cài Rust qua rustup, sau đó chạy từ thư mục `frontend`.

```sh
rustup target add wasm32-unknown-unknown
cargo install --locked trunk
trunk serve
```

Mở địa chỉ mà Trunk in ra. Dùng `trunk build --release` để tạo bản triển khai trong `dist/`.

Trên Windows, nếu CMD báo `'trunk' is not recognized`, chạy `cargo --version` để kiểm tra Rust đã sẵn sàng. Nếu CMD cũng báo thiếu Cargo, hãy cài Rust từ [rustup.rs](https://rustup.rs/) rồi mở cửa sổ CMD mới. Nếu Cargo chạy được, cài Trunk bằng lệnh phía trên. Với vị trí cài mặc định, có thể gọi trực tiếp bằng `"%USERPROFILE%\.cargo\bin\trunk.exe" serve` từ thư mục `frontend`.

Để xem riêng dự án mẫu trước khi cài Rust, có thể mở `demo/index.html` trực tiếp trong trình duyệt.

## Kết nối API suy luận

Giao diện gửi `POST /api/generate` với `multipart/form-data`. Trường `image` chứa một ảnh PNG, JPEG hoặc WebP, tối đa 10 MiB. Nếu backend chạy trong một tiến trình riêng trên máy, dùng proxy của Trunk, ví dụ `trunk serve --proxy-backend=http://127.0.0.1:8000/api/`. Khi triển khai, phục vụ bản build và định tuyến `/api/generate` qua cùng origin, hoặc đặt biến môi trường `UI_GENERATE_ENDPOINT` trước khi build để sử dụng URL riêng có cấu hình CORS.

API trả về JSON có bốn chuỗi:

| Trường | Nội dung |
| --- | --- |
| `html` | Nội dung của `index.html` |
| `css` | Nội dung của `style.css` |
| `js` | Nội dung của `script.js` |
| `bundle_html` | HTML gộp CSS và JavaScript bằng `bundle_to_single_html` trong notebook |

Bản xem trước chạy JavaScript trong iframe sandbox. Ảnh và font nhúng bằng data URL có thể hiển thị trong iframe. ZIP gồm ba tệp nguồn rời và có thể mở sau khi giải nén.
