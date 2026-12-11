"""Kiểm thử đơn vị và tích hợp cho backend Pixel sang Code."""

from __future__ import annotations

import importlib.util
import io
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import DEFAULT_ADAPTER_DIR, Settings  # noqa: E402
from app.html_bundle import (  # noqa: E402
    build_generated_project,
    bundle_to_single_html,
    ensure_external_asset_links,
    parse_three_blocks,
)

HAS_FASTAPI = importlib.util.find_spec("fastapi") is not None
HAS_PIL = importlib.util.find_spec("PIL") is not None
HAS_HTTPX = importlib.util.find_spec("httpx") is not None


class TestHtmlBundle(unittest.TestCase):
    def test_parse_three_blocks_standard(self) -> None:
        raw = (
            "```html\n"
            "<!DOCTYPE html><html><head><link rel=\"stylesheet\" href=\"style.css\"></head>"
            "<body><main><h1>Xin chao the gioi UI</h1><button id=\"b\">Bam</button></main>"
            "<script src=\"script.js\"></script></body></html>\n"
            "```\n\n"
            "```css\n"
            "body { margin: 0; font-family: sans-serif; background: #f8fafc; }\n"
            "button { padding: 10px 16px; border-radius: 8px; }\n"
            "```\n\n"
            "```javascript\n"
            "document.getElementById('b').addEventListener('click', () => { console.log('ok'); });\n"
            "```"
        )
        parsed = parse_three_blocks(raw)
        self.assertTrue(parsed["strict_3blocks"])
        self.assertTrue(parsed["three_block_complete"])
        self.assertFalse(parsed["used_fallback"])
        self.assertIn("<h1>Xin chao", parsed["html"])
        self.assertIn("background: #f8fafc", parsed["css"])
        self.assertIn("addEventListener", parsed["js"])

    def test_parse_unclosed_last_fence_and_fallback_single_html(self) -> None:
        raw_unclosed = (
            "```html\n<main><p>Noi dung thu nghiem dai hon 50 ky tu de pass kiem tra</p></main>\n```\n"
            "```css\nmain { padding: 24px; margin: auto; max-width: 960px; }\n```\n"
            "```js\nconst btn = document.querySelector('main'); btn.dataset.ok = '1';"
        )
        parsed_unclosed = parse_three_blocks(raw_unclosed)
        self.assertTrue(parsed_unclosed["strict_3blocks"])
        self.assertIn("btn.dataset.ok", parsed_unclosed["js"])

        raw_single = (
            "<!DOCTYPE html><html><head><style>body{color:#111;}</style></head>"
            "<body><div>Hello</div><script>window.x=1;</script></body></html>"
        )
        parsed_single = parse_three_blocks(raw_single)
        self.assertFalse(parsed_single["strict_3blocks"])
        self.assertTrue(parsed_single["used_fallback"])
        self.assertEqual(parsed_single["css"], "body{color:#111;}")
        self.assertEqual(parsed_single["js"], "window.x=1;")

    def test_bundle_strips_local_assets_and_preserves_backslashes(self) -> None:
        parts = {
            "html": (
                "<!DOCTYPE html><html><head>"
                "<link rel=\"stylesheet\" href=\"style.css\">"
                "<link rel=\"stylesheet\" href=\"https://example.com/font.css\">"
                "</head><body><h1>Test</h1>"
                "<script defer src=\"script.js\"></script>"
                "</body></html>"
            ),
            "css": ".icon::before { content: '\\2713'; }",
            "js": "const re = /\\d+/g; console.log(re);",
        }
        bundled = bundle_to_single_html(parts)
        self.assertNotIn('href="style.css"', bundled)
        self.assertNotIn('src="script.js"', bundled)
        self.assertIn('href="https://example.com/font.css"', bundled)
        self.assertIn("\\2713", bundled)
        self.assertIn("/\\d+/g", bundled)

    def test_build_generated_project_ensures_zip_links_and_bundle(self) -> None:
        project = build_generated_project("```html\n<section><h1>Hi</h1></section>\n```\n```css\nh1{color:red;}\n```\n```js\nconsole.log(1);\n```")
        self.assertEqual(set(project.keys()), {"html", "css", "js", "bundle_html"})
        self.assertIn('href="style.css"', project["html"])
        self.assertIn('src="script.js"', project["html"])
        self.assertNotIn('href="style.css"', project["bundle_html"])
        self.assertIn("<style>\nh1{color:red;}\n</style>", project["bundle_html"])
        self.assertIn("<script>\nconsole.log(1);\n</script>", project["bundle_html"])

    def test_ensure_external_asset_links_empty_fallback(self) -> None:
        out = ensure_external_asset_links("")
        self.assertIn('href="style.css"', out)
        self.assertIn('src="script.js"', out)


class TestConfigAndBackendSelection(unittest.TestCase):
    def test_default_adapter_path_points_to_weght(self) -> None:
        self.assertTrue((DEFAULT_ADAPTER_DIR / "adapter_config.json").exists())

    def test_settings_env_overrides(self) -> None:
        with patch.dict(os.environ, {"UI_BACKEND_MODE": "demo", "UI_MAX_NEW_TOKENS": "2048"}):
            cfg = Settings.from_env()
            self.assertEqual(cfg.mode, "demo")
            self.assertEqual(cfg.max_new_tokens, 2048)

    def test_settings_loads_dotenv_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            env_path = Path(tmp_dir) / ".env"
            env_path.write_text(
                "UI_BACKEND_MODE=gradio\nUI_GRADIO_URL=https://sample.gradio.live\n",
                encoding="utf-8",
            )
            with patch.dict(os.environ, {}, clear=True):
                cfg = Settings.from_env(env_file=env_path)
                self.assertEqual(cfg.mode, "gradio")
                self.assertEqual(cfg.gradio_url, "https://sample.gradio.live")

    @unittest.skipUnless(HAS_PIL, "Cần Pillow để import app.backends")
    def test_create_backend_modes_and_adapter_config(self) -> None:
        from app.backends import (
            DemoBackend,
            GradioProxyBackend,
            LocalQwenVLBackend,
            OpenAICompatibleBackend,
            create_backend,
        )

        no_env = Path("nonexistent.env")
        with patch.dict(os.environ, {"UI_BACKEND_MODE": "demo"}, clear=True):
            self.assertIsInstance(create_backend(Settings.from_env(env_file=no_env)), DemoBackend)

        with patch.dict(os.environ, {"UI_BACKEND_MODE": "auto", "UI_GRADIO_URL": "https://demo.gradio.live"}, clear=True):
            self.assertIsInstance(create_backend(Settings.from_env(env_file=no_env)), GradioProxyBackend)

        with patch.dict(os.environ, {"UI_BACKEND_MODE": "auto", "UI_OPENAI_BASE_URL": "http://127.0.0.1:11434/v1"}, clear=True):
            self.assertIsInstance(create_backend(Settings.from_env(env_file=no_env)), OpenAICompatibleBackend)

        with patch.dict(os.environ, {"UI_BACKEND_MODE": "local"}, clear=True):
            backend = create_backend(Settings.from_env(env_file=no_env))
            self.assertIsInstance(backend, LocalQwenVLBackend)
            self.assertEqual(
                backend._read_adapter_base_model(),
                "unsloth/Qwen3-VL-4B-Instruct-unsloth-bnb-4bit",
            )


@unittest.skipUnless(HAS_FASTAPI and HAS_PIL and HAS_HTTPX, "Cần fastapi, pillow, httpx để test HTTP endpoints")
class TestFastAPIEndpoints(unittest.TestCase):
    def _make_png_bytes(self) -> bytes:
        from PIL import Image

        buf = io.BytesIO()
        Image.new("RGB", (64, 64), color=(37, 99, 235)).save(buf, format="PNG")
        return buf.getvalue()

    def test_health_and_generate_demo_mode(self) -> None:
        from zipfile import ZipFile

        from fastapi.testclient import TestClient
        from app.backends import DemoBackend
        from app.main import create_app

        with patch.dict(os.environ, {"UI_BACKEND_MODE": "demo"}, clear=True):
            cfg = Settings.from_env(env_file=Path("nonexistent.env"))
        app = create_app(settings=cfg, backend=DemoBackend(cfg))
        with TestClient(app) as client:
            demo = client.get("/api/demo")
            self.assertEqual(demo.status_code, 200)
            self.assertIn("Tổng quan bán hàng", demo.json()["bundle_html"])

            h = client.get("/api/health")
            self.assertEqual(h.status_code, 200)
            self.assertEqual(h.json()["backend"], "demo")

            png_bytes = self._make_png_bytes()
            for endpoint in ("/api/generate", "/generate"):
                resp = client.post(endpoint, files={"image": ("ui.png", png_bytes, "image/png")})
                self.assertEqual(resp.status_code, 200)
                body = resp.json()
                self.assertEqual(set(body.keys()), {"html", "css", "js", "bundle_html"})
                self.assertTrue(body["html"].strip())
                self.assertTrue(body["bundle_html"].strip())

            download = client.post("/api/download", json=body)
            self.assertEqual(download.status_code, 200)
            self.assertEqual(download.headers["content-type"], "application/zip")
            with ZipFile(io.BytesIO(download.content)) as archive:
                self.assertEqual(archive.namelist(), ["index.html", "style.css", "script.js"])
                for name, key in (("index.html", "html"), ("style.css", "css"), ("script.js", "js")):
                    self.assertEqual(archive.read(name).decode("utf-8"), body[key])

            empty_resp = client.post("/api/generate", files={"image": ("empty.png", b"", "image/png")})
            self.assertEqual(empty_resp.status_code, 400)

            bad_resp = client.post("/api/generate", files={"image": ("bad.png", b"not-an-image", "image/png")})
            self.assertEqual(bad_resp.status_code, 400)

    def test_generate_with_gradio_proxy_backend_mock(self) -> None:
        from fastapi.testclient import TestClient
        from app.backends import GradioProxyBackend
        from app.main import create_app

        with patch.dict(
            os.environ,
            {"UI_BACKEND_MODE": "gradio", "UI_GRADIO_URL": "https://fake.gradio.live"},
            clear=True,
        ):
            cfg = Settings.from_env(env_file=Path("nonexistent.env"))
            backend = GradioProxyBackend(cfg)
            fake_client = MagicMock()
            fake_client.view_api.return_value = {"named_endpoints": {"/demo_image_to_3files_web": {}}}
            fake_client.predict.return_value = (
                "<!DOCTYPE html><html><head><title>G</title></head><body><h1>Gradio</h1></body></html>",
                "h1 { color: #2563eb; }",
                "console.log('gradio');",
                "<iframe></iframe>",
            )
            backend._client = fake_client

            app = create_app(settings=cfg, backend=backend)
            with TestClient(app) as client:
                resp = client.post(
                    "/api/generate",
                    files={"image": ("ui.png", self._make_png_bytes(), "image/png")},
                )
                self.assertEqual(resp.status_code, 200)
                data = resp.json()
                self.assertIn('href="style.css"', data["html"])
                self.assertIn("color: #2563eb", data["css"])
                self.assertIn("gradio", data["js"])
                self.assertIn("<style>\nh1 { color: #2563eb; }\n</style>", data["bundle_html"])
                fake_client.predict.assert_called_once()
                self.assertEqual(
                    fake_client.predict.call_args.kwargs.get("api_name"),
                    "/demo_image_to_3files_web",
                )


if __name__ == "__main__":
    unittest.main()
