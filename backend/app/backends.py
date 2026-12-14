"""Các backend suy luận cho Pixel sang Code (Local LoRA, Gradio Kaggle, OpenAI-compatible, Demo)."""

from __future__ import annotations

import base64
import importlib.util
import io
import json
import logging
import tempfile
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

from PIL import Image

from .config import Settings
from .html_bundle import split_monolithic_html_to_parts

logger = logging.getLogger("ui_to_code_backend")


class GenerationBackend(Protocol):
    """Giao diện chung cho mọi backend sinh mã giao diện từ ảnh."""

    name: str

    @property
    def is_ready(self) -> bool: ...

    def warmup(self) -> None: ...

    def generate(self, image: Image.Image) -> str: ...

    def health_info(self) -> dict[str, Any]: ...


def resize_image_for_vlm(image: Image.Image, max_side: int) -> Image.Image:
    """Chuẩn hóa ảnh RGB và thu gọn cạnh lớn nhất về max_side để khớp lúc huấn luyện."""
    rgb = image.convert("RGB")
    if max_side > 0 and max(rgb.size) > max_side:
        resized = rgb.copy()
        resized.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        return resized
    return rgb


def format_three_blocks(html_str: str, css_str: str, js_str: str) -> str:
    return (
        f"```html\n{(html_str or '').strip()}\n```\n\n"
        f"```css\n{(css_str or '').strip()}\n```\n\n"
        f"```js\n{(js_str or '').strip()}\n```"
    )


def _has_module(module_name: str) -> bool:
    return importlib.util.find_spec(module_name) is not None


class DemoBackend:
    """Backend mẫu trả về dự án demo để kiểm thử kết nối frontend-backend không cần GPU."""

    name = "demo"

    def __init__(self, settings: Settings) -> None:
        self._demo_dir = settings.demo_dir

    @property
    def is_ready(self) -> bool:
        return True

    def warmup(self) -> None:
        return None

    def generate(self, image: Image.Image) -> str:
        return self.sample_source()

    def sample_source(self) -> str:
        html_file = self._demo_dir / "index.html"
        css_file = self._demo_dir / "style.css"
        js_file = self._demo_dir / "script.js"

        if html_file.exists():
            html_str = html_file.read_text(encoding="utf-8")
            css_str = css_file.read_text(encoding="utf-8") if css_file.exists() else ""
            js_str = js_file.read_text(encoding="utf-8") if js_file.exists() else ""
            return format_three_blocks(html_str, css_str, js_str)

        return format_three_blocks(
            "<!DOCTYPE html>\n<html lang=\"vi\">\n<head>\n  <meta charset=\"UTF-8\" />\n"
            "  <meta name=\"viewport\" content=\"width=device-width, initial-scale=1.0\" />\n"
            "  <title>Demo UI</title>\n  <link rel=\"stylesheet\" href=\"style.css\" />\n"
            "</head>\n<body>\n  <main class=\"card\">\n    <h1>Giao diện Demo</h1>\n"
            "    <button id=\"demoBtn\" type=\"button\">Nhấn thử</button>\n"
            "    <p id=\"demoOut\">Sẵn sàng</p>\n  </main>\n  <script defer src=\"script.js\"></script>\n</body>\n</html>",
            "body { font-family: system-ui, sans-serif; display: grid; place-items: center; min-height: 100vh; margin: 0; background: #f8fafc; }\n"
            ".card { background: #fff; padding: 24px 32px; border-radius: 12px; box-shadow: 0 8px 24px rgba(15,23,42,.08); text-align: center; }\n"
            "button { background: #2563eb; color: #fff; border: 0; border-radius: 8px; padding: 10px 16px; cursor: pointer; }",
            "document.getElementById('demoBtn')?.addEventListener('click', () => {\n"
            "  const out = document.getElementById('demoOut');\n"
            "  if (out) out.textContent = 'Backend đã phản hồi thành công!';\n"
            "});",
        )

    def health_info(self) -> dict[str, Any]:
        return {"backend": self.name, "ready": True, "demo_dir": str(self._demo_dir)}


class LocalQwenVLBackend:
    """Backend chạy mô hình Qwen3-VL-4B-Instruct + LoRA adapter cục bộ từ thư mục weght/."""

    name = "local"

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._lock = threading.Lock()
        self._model: Any = None
        self._processor: Any = None
        self._resolved_base_model: str | None = None
        self._device_info: str = "uninitialized"

    @property
    def is_ready(self) -> bool:
        return self._model is not None and self._processor is not None

    def _read_adapter_base_model(self) -> str:
        cfg_path = self._settings.adapter_dir / "adapter_config.json"
        if cfg_path.exists():
            data = json.loads(cfg_path.read_text(encoding="utf-8"))
            base = str(data.get("base_model_name_or_path") or "").strip()
            if base:
                return base
        return "unsloth/Qwen3-VL-4B-Instruct-unsloth-bnb-4bit"

    def _resolve_base_model_id(self, torch_mod: Any) -> tuple[str, bool]:
        if self._settings.base_model:
            use_4bit = "bnb-4bit" in self._settings.base_model.lower() and torch_mod.cuda.is_available() and _has_module("bitsandbytes")
            return self._settings.base_model, use_4bit

        raw_base = self._read_adapter_base_model()
        has_cuda = bool(torch_mod.cuda.is_available())
        has_bnb = _has_module("bitsandbytes")
        if "bnb-4bit" in raw_base.lower() and (not has_cuda or not has_bnb):
            # Trên Windows không có bitsandbytes hoặc không có CUDA, tự động ánh xạ sang bản chuẩn
            # Qwen/Qwen3-VL-4B-Instruct để nạp được cùng adapter LoRA từ weght/.
            if "qwen3-vl-4b-instruct" in raw_base.lower():
                return "Qwen/Qwen3-VL-4B-Instruct", False
        return raw_base, ("bnb-4bit" in raw_base.lower() and has_cuda and has_bnb)

    def warmup(self) -> None:
        if self.is_ready:
            return
        with self._lock:
            if self.is_ready:
                return
            adapter_dir = self._settings.adapter_dir
            if not (adapter_dir / "adapter_model.safetensors").exists():
                raise RuntimeError(f"Không tìm thấy adapter_model.safetensors tại {adapter_dir}")

            try:
                import torch
                import torchvision  # noqa: F401
                from peft import PeftModel
                from transformers import AutoModelForImageTextToText, AutoProcessor
            except ImportError as exc:
                raise RuntimeError(
                    "Thiếu thư viện chạy mô hình cục bộ (torch, torchvision, transformers, peft). "
                    "Hãy chạy `uv sync --extra local` trong thư mục backend/ hoặc dùng UI_BACKEND_MODE=gradio / openai / demo."
                ) from exc

            base_model_id, use_4bit = self._resolve_base_model_id(torch)
            self._resolved_base_model = base_model_id

            proc_source = str(adapter_dir) if (adapter_dir / "preprocessor_config.json").exists() or (adapter_dir / "processor_config.json").exists() else base_model_id
            processor = AutoProcessor.from_pretrained(proc_source)
            img_proc = getattr(processor, "image_processor", None)
            if img_proc is not None and hasattr(img_proc, "size") and isinstance(img_proc.size, dict):
                if "min_pixels" in img_proc.size or "max_pixels" in img_proc.size:
                    img_proc.size["min_pixels"] = 256 * 28 * 28
                    img_proc.size["max_pixels"] = min(1024 * 28 * 28, self._settings.max_image_side * self._settings.max_image_side)
                else:
                    img_proc.size["shortest_edge"] = max(65536, 256 * 28 * 28)
                    img_proc.size["longest_edge"] = max(65536, self._settings.max_image_side * self._settings.max_image_side)

            load_kwargs: dict[str, Any] = {"low_cpu_mem_usage": True}
            if use_4bit:
                from transformers import BitsAndBytesConfig

                load_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.float16,
                    bnb_4bit_use_double_quant=True,
                )
                load_kwargs["device_map"] = "auto"
                self._device_info = "cuda-4bit"
            elif torch.cuda.is_available():
                load_kwargs["torch_dtype"] = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
                load_kwargs["device_map"] = "auto"
                self._device_info = "cuda-fp16"
            else:
                load_kwargs["torch_dtype"] = torch.float32
                self._device_info = "cpu-fp32"
                logger.warning(
                    "Không phát hiện CUDA GPU — đang nạp %s trên CPU (FP32). "
                    "Suy luận CPU rất chậm; nếu cần phản hồi nhanh hãy dùng UI_BACKEND_MODE=gradio (Kaggle) hoặc demo.",
                    base_model_id,
                )

            base_model = AutoModelForImageTextToText.from_pretrained(base_model_id, **load_kwargs)
            peft_model = PeftModel.from_pretrained(base_model, str(adapter_dir))
            peft_model.eval()

            self._processor = processor
            self._model = peft_model

    def generate(self, image: Image.Image) -> str:
        if not self.is_ready:
            self.warmup()

        import torch

        clean_img = resize_image_for_vlm(image, self._settings.max_image_side)
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": clean_img},
                    {"type": "text", "text": self._settings.instruction},
                ],
            }
        ]

        with self._lock:
            try:
                input_text = self._processor.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            except TypeError:
                input_text = self._processor.apply_chat_template(messages, add_generation_prompt=True)

            if not isinstance(input_text, str):
                input_text = self._processor.decode(input_text, skip_special_tokens=False)

            inputs = self._processor(
                images=[clean_img],
                text=[input_text],
                padding=True,
                return_tensors="pt",
            )
            target_device = next(self._model.parameters()).device
            inputs = inputs.to(target_device)

            gen_kwargs: dict[str, Any] = {
                "max_new_tokens": self._settings.max_new_tokens,
                "use_cache": True,
            }
            if self._settings.temperature > 0:
                gen_kwargs["do_sample"] = True
                gen_kwargs["temperature"] = self._settings.temperature
                gen_kwargs["min_p"] = self._settings.min_p

            with torch.no_grad():
                output_ids = self._model.generate(**inputs, **gen_kwargs)

            prompt_len = inputs["input_ids"].shape[1]
            gen_ids = output_ids[0][prompt_len:]
            return self._processor.decode(gen_ids, skip_special_tokens=True).strip()

    def health_info(self) -> dict[str, Any]:
        return {
            "backend": self.name,
            "ready": self.is_ready,
            "adapter_dir": str(self._settings.adapter_dir),
            "base_model": self._resolved_base_model or self._read_adapter_base_model(),
            "device": self._device_info,
        }


class GradioProxyBackend:
    """Chuyển tiếp suy luận ảnh tới phiên Gradio đang chạy trên Kaggle (Bước 10B của notebook)."""

    name = "gradio"

    def __init__(self, settings: Settings) -> None:
        if not settings.gradio_url or "xxxxxxxxxxxx.gradio.live" in settings.gradio_url:
            raise ValueError(
                "Chưa cấu hình UI_GRADIO_URL thật trong backend/.env "
                "(vẫn đang là link mẫu https://xxxxxxxxxxxx.gradio.live)."
            )
        self._url = settings.gradio_url
        self._client: Any = None
        self._lock = threading.Lock()

    @property
    def is_ready(self) -> bool:
        return self._client is not None

    def warmup(self) -> None:
        if self.is_ready:
            return
        with self._lock:
            if self.is_ready:
                return
            try:
                from gradio_client import Client
            except ImportError as exc:
                raise RuntimeError("Thiếu `gradio_client`. Hãy cài bằng `pip install gradio_client`.") from exc
            self._client = Client(self._url)

    def _resolve_api_name(self) -> str | None:
        try:
            api_info = self._client.view_api(return_format="dict", print_info=False)
            named = list((api_info or {}).get("named_endpoints") or {})
            for preferred in ("/demo_image_to_3files_web", "/predict"):
                if preferred in named:
                    return preferred
            if named:
                return named[0]
        except Exception:
            pass
        return None

    def generate(
        self, image: Image.Image, on_progress: Callable[[str, str, str], None] | None = None
    ) -> str:
        if not self.is_ready:
            self.warmup()
        from gradio_client import handle_file

        rgb = image.convert("RGB")
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
            tmp_path = Path(tmp.name)
        try:
            rgb.save(tmp_path, format="PNG", compress_level=3)
            api_name = self._resolve_api_name()
            upload = handle_file(str(tmp_path))
            kwargs = {"api_name": api_name} if api_name else {}
            if on_progress is None:
                result = self._client.predict(upload, **kwargs)
            else:
                job = self._client.submit(upload, **kwargs)
                seen = 0
                while not job.done():
                    outputs = job.outputs()
                    count = len(outputs)
                    if count > seen:
                        seen = count
                        latest = outputs[count - 1]
                        if isinstance(latest, (tuple, list)) and len(latest) >= 3:
                            on_progress(*(str(part or "") for part in latest[:3]))
                    time.sleep(0.05)
                result = job.result()
        finally:
            tmp_path.unlink(missing_ok=True)

        if isinstance(result, (list, tuple)) and len(result) >= 3:
            html_code, css_code, js_code = str(result[0] or ""), str(result[1] or ""), str(result[2] or "")
            if css_code.strip() or js_code.strip():
                return format_three_blocks(html_code, css_code, js_code)
            parts = split_monolithic_html_to_parts(html_code)
            return format_three_blocks(parts["html"], parts["css"], parts["js"])
        return str(result or "")

    def health_info(self) -> dict[str, Any]:
        return {"backend": self.name, "ready": self.is_ready, "gradio_url": self._url}


class OpenAICompatibleBackend:
    """Gọi API tương thích OpenAI Vision (vLLM, Ollama, LM Studio, OpenRouter...) để sinh 3 khối mã."""

    name = "openai"

    def __init__(self, settings: Settings) -> None:
        if not settings.openai_base_url:
            raise ValueError("Thiếu biến môi trường UI_OPENAI_BASE_URL khi dùng mode=openai.")
        self._settings = settings
        self._base_url = settings.openai_base_url.rstrip("/")

    @property
    def is_ready(self) -> bool:
        return True

    def warmup(self) -> None:
        return None

    def generate(self, image: Image.Image) -> str:
        import httpx

        clean_img = resize_image_for_vlm(image, self._settings.max_image_side)
        buf = io.BytesIO()
        clean_img.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")

        headers = {"Content-Type": "application/json"}
        if self._settings.openai_api_key:
            headers["Authorization"] = f"Bearer {self._settings.openai_api_key}"

        payload = {
            "model": self._settings.openai_model,
            "max_tokens": self._settings.max_new_tokens,
            "temperature": self._settings.temperature,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                        {"type": "text", "text": self._settings.instruction},
                    ],
                }
            ],
        }

        with httpx.Client(timeout=180.0) as client:
            resp = client.post(f"{self._base_url}/chat/completions", headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()

        choices = data.get("choices") or []
        if not choices:
            raise RuntimeError("API OpenAI-compatible không trả về lựa chọn nào.")
        content = choices[0].get("message", {}).get("content", "")
        if isinstance(content, list):
            return "\n".join(str(part.get("text", "")) for part in content if isinstance(part, dict)).strip()
        return str(content).strip()

    def health_info(self) -> dict[str, Any]:
        return {
            "backend": self.name,
            "ready": True,
            "base_url": self._base_url,
            "model": self._settings.openai_model,
        }


def create_backend(settings: Settings) -> GenerationBackend:
    """Khởi tạo backend phù hợp theo UI_BACKEND_MODE."""
    mode = settings.mode
    if mode == "auto":
        if settings.gradio_url:
            mode = "gradio"
        elif settings.openai_base_url:
            mode = "openai"
        else:
            mode = "local"

    if mode == "demo":
        return DemoBackend(settings)
    if mode == "gradio":
        return GradioProxyBackend(settings)
    if mode == "openai":
        return OpenAICompatibleBackend(settings)
    if mode == "local":
        return LocalQwenVLBackend(settings)
    raise ValueError(f"UI_BACKEND_MODE không hợp lệ: {settings.mode!r}. Chọn: auto, local, gradio, openai, demo.")
