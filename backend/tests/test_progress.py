import importlib.util
import io
import os
import unittest
from unittest.mock import MagicMock, patch

from PIL import Image

from app.backends import GradioProxyBackend
from app.config import Settings


class TestProgress(unittest.TestCase):
    def setUp(self):
        with patch.dict(os.environ, UI_GRADIO_URL="https://fake.gradio.live"):
            self.backend = GradioProxyBackend(Settings.from_env())
        self.backend._client = MagicMock()
        self.job = self.backend._client.submit.return_value
        self.job.done.side_effect = [False, False, False, True]
        self.job.outputs.side_effect = [
            [("", "", "", "waiting")],
            [("", "", "", "waiting"), ("<main>", "", "", "")],
            [("", "", "", ""), ("<main>", "", "", ""), ("<main>OK</main>", "main {}", "", "")],
        ]
        self.job.result.return_value = ("<main>OK</main>", "main {}", "init()", "preview")

    def test_snapshots_and_final_result(self):
        progress = MagicMock()
        output = self.backend.generate(Image.new("RGB", (20, 20)), progress)
        self.assertEqual(progress.call_count, 3)
        progress.assert_any_call("<main>", "", "")
        progress.assert_called_with("<main>OK</main>", "main {}", "")
        self.assertIn("init()", output)

    def test_error_after_partial_output(self):
        self.job.result.side_effect = RuntimeError("GPU error")
        with self.assertRaisesRegex(RuntimeError, "GPU error"):
            self.backend.generate(Image.new("RGB", (20, 20)), MagicMock())

    @unittest.skipUnless(importlib.util.find_spec("PySide6"), "Requires desktop extra")
    def test_desktop_progress(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from app import desktop
        from PySide6.QtCore import QEventLoop, QTimer
        from PySide6.QtWidgets import QApplication, QWidget

        app = QApplication.instance() or QApplication([])
        with patch.object(desktop, "QWebEngineView", QWidget), \
             patch.object(desktop, "QWebEngineProfile"), patch.object(desktop, "OfflinePreview"), \
             patch.object(desktop, "QWebEnginePage"), patch.object(QWidget, "setPage", create=True), \
             patch.object(QWidget, "setHtml", create=True):
            window = desktop.DesktopWindow("test", self.backend)
            buf = io.BytesIO()
            Image.new("RGB", (20, 20)).save(buf, "PNG")
            window.image = buf.getvalue()
            changes = []
            window.tabs.currentChanged.connect(changes.append)
            loop = QEventLoop()
            window.start_generation()
            self.assertFalse(window.save.isEnabled())
            window.job.finished.connect(loop.quit)
            QTimer.singleShot(5000, loop.quit)
            loop.exec()
            app.processEvents()
            self.assertEqual(changes, [1, 2, 0])
            self.assertTrue(window.save.isEnabled())
            self.assertIn("init()", window.editors["js"].toPlainText())
            self.assertFalse(window.timer.isActive())
            window.close()
