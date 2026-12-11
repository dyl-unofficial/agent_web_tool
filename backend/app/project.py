"""Ảnh đầu vào và tệp dự án dùng chung cho desktop và API."""

from __future__ import annotations

import io
from collections.abc import Mapping
from zipfile import ZIP_DEFLATED, ZipFile

from PIL import Image, UnidentifiedImageError

from .config import ALLOWED_IMAGE_FORMATS, MAX_UPLOAD_BYTES

PROJECT_FILES = {"html": "index.html", "css": "style.css", "js": "script.js"}


class ImageTooLarge(ValueError):
    pass


def load_image(raw: bytes) -> Image.Image:
    if not raw:
        raise ValueError("Tệp ảnh tải lên bị rỗng.")
    if len(raw) > MAX_UPLOAD_BYTES:
        raise ImageTooLarge("Ảnh vượt quá giới hạn tối đa 10 MiB.")
    try:
        with Image.open(io.BytesIO(raw)) as image:
            if image.format not in ALLOWED_IMAGE_FORMATS:
                raise ValueError("Chỉ hỗ trợ ảnh PNG, JPEG hoặc WebP.")
            return image.convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError("Không thể đọc tệp ảnh hợp lệ.") from exc


def project_zip(project: Mapping[str, str]) -> bytes:
    output = io.BytesIO()
    with ZipFile(output, "w", compression=ZIP_DEFLATED) as archive:
        for key, name in PROJECT_FILES.items():
            archive.writestr(name, project[key])
    return output.getvalue()
