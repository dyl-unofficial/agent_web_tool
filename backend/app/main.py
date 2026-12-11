"""API FastAPI cho các ứng dụng cần gọi suy luận qua HTTP."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from PIL import Image
from pydantic import BaseModel

from .backends import DemoBackend, GenerationBackend, create_backend
from .config import (
    ALLOWED_IMAGE_MIMES,
    MAX_UPLOAD_BYTES,
    Settings,
)
from .html_bundle import build_generated_project
from .project import ImageTooLarge, load_image, project_zip

logger = logging.getLogger("ui_to_code_backend")


class ProjectFiles(BaseModel):
    html: str
    css: str
    js: str


class GeneratedProjectResponse(ProjectFiles):
    bundle_html: str


def _load_and_validate_image(raw_bytes: bytes, content_type: str | None) -> Image.Image:
    if content_type and content_type.lower() not in ALLOWED_IMAGE_MIMES and content_type.lower() != "application/octet-stream":
        raise HTTPException(status_code=400, detail="Chỉ hỗ trợ ảnh PNG, JPEG hoặc WebP.")

    try:
        return load_image(raw_bytes)
    except ImageTooLarge as exc:
        raise HTTPException(status_code=413, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def create_app(
    settings: Settings | None = None,
    backend: GenerationBackend | None = None,
) -> FastAPI:
    cfg = settings or Settings.from_env()
    active_backend = backend or create_backend(cfg)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        if not cfg.lazy_load:
            logger.info("Đang khởi tạo backend '%s'...", active_backend.name)
            await run_in_threadpool(active_backend.warmup)
            logger.info("Backend '%s' đã sẵn sàng.", active_backend.name)
        yield

    app = FastAPI(
        title="Pixel sang Code Backend API",
        version="1.0.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(cfg.cors_origins),
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    async def _health() -> dict[str, Any]:
        return {"status": "ok", **active_backend.health_info()}

    @app.get("/api/health")
    async def api_health() -> dict[str, Any]:
        return await _health()

    @app.get("/health")
    async def root_health() -> dict[str, Any]:
        return await _health()

    async def _handle_generate(image: UploadFile = File(...)) -> GeneratedProjectResponse:
        raw_bytes = await image.read(MAX_UPLOAD_BYTES + 1)
        pil_image = _load_and_validate_image(raw_bytes, image.content_type)
        try:
            raw_output = await run_in_threadpool(active_backend.generate, pil_image)
        except Exception as exc:
            logger.exception("Lỗi khi suy luận từ ảnh")
            raise HTTPException(status_code=500, detail=f"Lỗi suy luận mô hình: {exc}") from exc

        project = build_generated_project(raw_output)
        if not project["html"].strip() or not project["bundle_html"].strip():
            raise HTTPException(status_code=502, detail="Mô hình không trả về mã HTML hợp lệ.")
        return GeneratedProjectResponse(**project)

    @app.post("/api/generate", response_model=GeneratedProjectResponse)
    async def api_generate(image: UploadFile = File(...)) -> GeneratedProjectResponse:
        return await _handle_generate(image)

    @app.post("/generate", response_model=GeneratedProjectResponse)
    async def generate_alias(image: UploadFile = File(...)) -> GeneratedProjectResponse:
        return await _handle_generate(image)

    @app.get("/api/demo", response_model=GeneratedProjectResponse)
    def demo_project() -> GeneratedProjectResponse:
        return GeneratedProjectResponse(**build_generated_project(DemoBackend(cfg).sample_source()))

    @app.post("/api/download")
    def download_project(project: ProjectFiles) -> Response:
        return Response(
            project_zip(project.model_dump()),
            media_type="application/zip",
            headers={"Content-Disposition": 'attachment; filename="pixel-sang-code.zip"'},
        )

    return app


app = create_app()
