"""Cấu hình trung tâm cho dịch vụ backend FastAPI."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover
    load_dotenv = None

BACKEND_ROOT = Path(__file__).resolve().parent.parent
PROJECT_ROOT = BACKEND_ROOT.parent
DEFAULT_ENV_FILE = BACKEND_ROOT / ".env"
DEFAULT_ADAPTER_DIR = PROJECT_ROOT / "weght"
DEFAULT_DEMO_DIR = PROJECT_ROOT / "frontend" / "demo"
DEFAULT_FRONTEND_DIST_DIR = PROJECT_ROOT / "frontend" / "dist"

MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MiB khớp với frontend/src/main.rs
ALLOWED_IMAGE_MIMES = frozenset({"image/png", "image/jpeg", "image/webp"})
ALLOWED_IMAGE_FORMATS = frozenset({"PNG", "JPEG", "WEBP"})

INSTRUCTION_INTERACTIVE_3BLOCKS = (
    "Hãy phân tích ảnh thiết kế giao diện web này và viết mã nguồn hoàn chỉnh tách thành ĐÚNG 3 khối mã riêng biệt theo thứ tự:\n"
    "1. Khối ```html cho tệp index.html (cấu trúc HTML5 ngữ nghĩa, có thẻ <link rel=\"stylesheet\" href=\"style.css\"> và <script src=\"script.js\"></script>).\n"
    "2. Khối ```css cho tệp style.css (100% Pure CSS tự chứa, bố cục chuẩn responsive, không phụ thuộc CDN ngoài).\n"
    "3. Khối ```js cho tệp script.js (Vanilla JavaScript gắn sự kiện DOM xử lý thực tế các tương tác như biểu mẫu, tìm kiếm/lọc, chuyển tab, modal, accordion, giỏ hàng hoặc tính toán).\n"
    "Chỉ trả về đúng 3 khối ```html, ```css và ```js hoàn chỉnh, không giải thích dài dòng."
)


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    """Thông số chạy backend đọc từ biến môi trường."""

    mode: str
    adapter_dir: Path
    base_model: str | None
    demo_dir: Path
    max_image_side: int
    max_new_tokens: int
    temperature: float
    min_p: float
    instruction: str
    gradio_url: str | None
    openai_base_url: str | None
    openai_model: str
    openai_api_key: str
    cors_origins: tuple[str, ...]
    lazy_load: bool

    @classmethod
    def from_env(cls, env_file: Path | None = None) -> "Settings":
        if load_dotenv is not None:
            target_env = env_file or DEFAULT_ENV_FILE
            if target_env.exists():
                load_dotenv(target_env, override=False)

        cors_raw = os.getenv("UI_CORS_ORIGINS", "*").strip()
        cors_origins = tuple(item.strip() for item in cors_raw.split(",") if item.strip()) or ("*",)
        adapter_raw = os.getenv("UI_ADAPTER_DIR", "").strip()
        demo_raw = os.getenv("UI_DEMO_DIR", "").strip()
        base_raw = os.getenv("UI_BASE_MODEL", "").strip() or None
        gradio_raw = os.getenv("UI_GRADIO_URL", "").strip() or None
        openai_raw = os.getenv("UI_OPENAI_BASE_URL", "").strip() or None

        return cls(
            mode=os.getenv("UI_BACKEND_MODE", "auto").strip().lower(),
            adapter_dir=Path(adapter_raw) if adapter_raw else DEFAULT_ADAPTER_DIR,
            base_model=base_raw,
            demo_dir=Path(demo_raw) if demo_raw else DEFAULT_DEMO_DIR,
            max_image_side=int(os.getenv("UI_MAX_IMAGE_SIDE", "960")),
            max_new_tokens=int(os.getenv("UI_MAX_NEW_TOKENS", "3840")),
            temperature=float(os.getenv("UI_TEMPERATURE", "0.2")),
            min_p=float(os.getenv("UI_MIN_P", "0.1")),
            instruction=os.getenv("UI_INSTRUCTION", INSTRUCTION_INTERACTIVE_3BLOCKS),
            gradio_url=gradio_raw,
            openai_base_url=openai_raw,
            openai_model=os.getenv("UI_OPENAI_MODEL", "qwen3-vl-4b-instruct").strip(),
            openai_api_key=os.getenv("UI_OPENAI_API_KEY", "").strip(),
            cors_origins=cors_origins,
            lazy_load=_env_bool("UI_LAZY_LOAD", True),
        )
