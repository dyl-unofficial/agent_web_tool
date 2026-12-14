"""Ứng dụng desktop Pixel sang Code."""

from __future__ import annotations

import argparse
import html
import io
from dataclasses import replace

from dotenv import dotenv_values
import httpx
from pathlib import Path

from PySide6.QtCore import QElapsedTimer, Qt, QThread, QTimer, Signal, Slot
from PySide6.QtGui import QPixmap, QTextCursor
from PySide6.QtWebEngineCore import (
    QWebEnginePage,
    QWebEngineProfile,
    QWebEngineSettings,
    QWebEngineUrlRequestInterceptor,
)
from PySide6.QtWebEngineWidgets import QWebEngineView
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from .backends import GradioProxyBackend
from .config import DEFAULT_ENV_FILE, MAX_UPLOAD_BYTES, Settings
from .html_bundle import build_generated_project
from .project import PROJECT_FILES, load_image, project_zip

PREVIEW_POLICY = (
    "default-src 'none'; img-src data: blob:; font-src data:; "
    "style-src 'unsafe-inline'; script-src 'unsafe-inline'; base-uri 'none'; form-action 'none'"
)

STYLE = """
QMainWindow, QWidget#workspace { background: #f7f7f2; color: #202823; }
QLabel#title { color: #244633; font: 30pt Georgia; }
QLabel#caption, QLabel#status { color: #536358; }
QLabel#heading { font-size: 17px; font-weight: bold; }
QFrame#panel { background: white; border: 1px solid #dce1d9; border-radius: 12px; }
QLabel#image { background: #edf2e9; border: 1px dashed #a5b4a5; border-radius: 8px; color: #244633; }
QPushButton { color: #244633; background: white; border: 1px solid #cbd5ca;
    border-radius: 6px; padding: 8px 12px; }
QPushButton:hover { background: #edf2e9; }
QPushButton#primary { background: #244633; color: white; }
QPushButton:disabled, QPushButton#primary:disabled { color: #6a786c; background: #e6ebe5; }
QTabWidget::pane { border: 1px solid #dce1d9; background: #f2f4ef; }
QTabBar::tab { background: #edf2e9; padding: 8px 15px; }
QTabBar::tab:selected { background: white; color: #244633; font-weight: bold; }
QPlainTextEdit { font: 11pt Consolas; background: #242f29; color: #e7efe4; border: 0; }
"""


class OfflinePreview(QWebEngineUrlRequestInterceptor):
    def interceptRequest(self, info) -> None:
        if info.requestUrl().scheme() not in {"about", "data", "blob"}:
            info.block(True)


class ImagePanel(QFrame):
    dropped = Signal(str)

    def dragEnterEvent(self, event) -> None:
        urls = event.mimeData().urls()
        if len(urls) == 1 and urls[0].isLocalFile():
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:
        urls = event.mimeData().urls()
        if len(urls) == 1 and urls[0].isLocalFile():
            self.dropped.emit(urls[0].toLocalFile())
            event.acceptProposedAction()


class GenerationJob(QThread):
    progress = Signal(str, str, str)
    completed = Signal(dict)
    failed = Signal(str)

    def __init__(self, endpoint: str, image: bytes, parent: QWidget, gradio: GradioProxyBackend | None = None) -> None:
        super().__init__(parent)
        self.endpoint = endpoint
        self.image = image
        self.gradio = gradio

    def run(self) -> None:
        try:
            if self.gradio is not None:
                raw = self.gradio.generate(load_image(self.image), on_progress=self.progress.emit)
                project = build_generated_project(raw)
            else:
                response = httpx.post(
                    self.endpoint,
                    files={"image": ("upload", self.image, "application/octet-stream")},
                    timeout=httpx.Timeout(300, connect=10),
                )
                response.raise_for_status()
                project = response.json()
            if not isinstance(project, dict) or not all(
                isinstance(project.get(key), str) for key in (*PROJECT_FILES, "bundle_html")
            ):
                raise ValueError("API trả về dự án sai định dạng.")
            if not project["html"].strip() or not project["bundle_html"].strip():
                raise ValueError("Mô hình không trả về mã HTML hợp lệ.")
            self.completed.emit(project)
        except Exception as exc:
            self.failed.emit(str(exc))


class DesktopWindow(QMainWindow):
    def __init__(self, endpoint: str, gradio: GradioProxyBackend | None = None) -> None:
        super().__init__()
        self.setWindowTitle("Pixel sang Code")
        self.resize(1100, 720)
        self.setMinimumSize(740, 540)
        self.setStyleSheet(STYLE)
        self.endpoint = endpoint
        self.gradio = gradio
        self.image = None
        self.project = None
        self.job = None

        workspace = QWidget(objectName="workspace")
        self.setCentralWidget(workspace)
        layout = QVBoxLayout(workspace)
        layout.setContentsMargins(26, 22, 26, 20)
        layout.addWidget(QLabel("Từ ảnh thiết kế đến mã nguồn", objectName="title"))
        layout.addWidget(QLabel(f"Pixel sang Code  /  API {self.endpoint}", objectName="caption"))
        layout.addSpacing(8)
        content = QHBoxLayout()
        content.setSpacing(16)
        layout.addLayout(content, 1)

        self.input_panel = ImagePanel(objectName="panel")
        self.input_panel.setFixedWidth(280)
        self.input_panel.setAcceptDrops(True)
        self.input_panel.dropped.connect(self.select_image)
        input_layout = QVBoxLayout(self.input_panel)
        input_layout.setContentsMargins(16, 16, 16, 16)
        input_layout.addWidget(QLabel("Ảnh đầu vào", objectName="heading"))
        self.thumbnail = QLabel("Kéo thả ảnh vào đây", objectName="image")
        self.thumbnail.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.thumbnail.setMinimumHeight(210)
        input_layout.addWidget(self.thumbnail)
        self.file_label = QLabel("PNG, JPG, WebP · tối đa 10 MiB", objectName="caption")
        self.file_label.setWordWrap(True)
        input_layout.addWidget(self.file_label)
        self.choose = QPushButton("Chọn ảnh…")
        self.choose.clicked.connect(self.choose_image)
        input_layout.addWidget(self.choose)
        self.generate = QPushButton("Sinh mã nguồn", objectName="primary")
        self.generate.clicked.connect(self.start_generation)
        input_layout.addWidget(self.generate)
        self.busy = QProgressBar()
        self.busy.setRange(0, 0)
        self.busy.setFixedHeight(6)
        self.busy.hide()
        input_layout.addWidget(self.busy)
        self.elapsed = QElapsedTimer()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.refresh_status)
        input_layout.addStretch(1)
        content.addWidget(self.input_panel)

        result = QFrame(objectName="panel")
        result_layout = QVBoxLayout(result)
        result_layout.setContentsMargins(16, 16, 16, 12)
        actions = QHBoxLayout()
        self.heading = QLabel("Kết quả", objectName="heading")
        actions.addWidget(self.heading, 1)
        self.copy = QPushButton("Sao chép mã")
        self.copy.clicked.connect(self.copy_code)
        actions.addWidget(self.copy)
        self.save = QPushButton("Lưu ZIP…")
        self.save.clicked.connect(self.save_zip)
        actions.addWidget(self.save)
        result_layout.addLayout(actions)

        self.tabs = QTabWidget()
        result_layout.addWidget(self.tabs, 1)
        preview_tab = QWidget()
        preview_layout = QVBoxLayout(preview_tab)
        devices = QHBoxLayout()
        devices.addStretch(1)
        self.mobile = QPushButton("Điện thoại", checkable=True)
        self.mobile.toggled.connect(self.set_mobile)
        devices.addWidget(self.mobile)
        preview_layout.addLayout(devices)
        self.empty_preview = QLabel("Chọn ảnh rồi nhấn Sinh mã nguồn.", objectName="caption")
        self.empty_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        preview_layout.addWidget(self.empty_preview, 1)
        self.preview = QWebEngineView(preview_tab)
        self.preview.hide()
        self.preview.setContextMenuPolicy(Qt.ContextMenuPolicy.NoContextMenu)
        self.preview_profile = QWebEngineProfile(self)
        self.interceptor = OfflinePreview(self.preview_profile)
        self.preview_profile.setUrlRequestInterceptor(self.interceptor)
        page = QWebEnginePage(self.preview_profile, self.preview)
        settings = page.settings()
        settings.setAttribute(QWebEngineSettings.WebAttribute.JavascriptCanOpenWindows, False)
        settings.setAttribute(QWebEngineSettings.WebAttribute.LocalContentCanAccessFileUrls, False)
        self.preview.setPage(page)
        preview_layout.addWidget(self.preview, 1)
        self.tabs.addTab(preview_tab, "Xem trước")
        self.editors = {}
        for key, name in PROJECT_FILES.items():
            editor = QPlainTextEdit(readOnly=True)
            editor.setUndoRedoEnabled(False)
            editor.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
            self.editors[key] = editor
            self.tabs.addTab(editor, name)
        self.tabs.currentChanged.connect(self.update_controls)
        self.status = QLabel(objectName="status")
        self.status.setWordWrap(True)
        result_layout.addWidget(self.status)
        content.addWidget(result, 1)
        self.update_controls()

    def choose_image(self) -> None:
        name, _ = QFileDialog.getOpenFileName(self, "Chọn ảnh giao diện", "", "Ảnh (*.png *.jpg *.jpeg *.webp)")
        if name:
            self.select_image(name)

    @Slot(str)
    def select_image(self, name: str) -> None:
        if self.job is not None:
            return
        try:
            with Path(name).open("rb") as image_file:
                raw = image_file.read(MAX_UPLOAD_BYTES + 1)
            image = load_image(raw)
        except (OSError, ValueError) as exc:
            self.status.setText(f"Không mở được ảnh. {exc}")
            return
        self.image = raw
        thumb = image.copy()
        thumb.thumbnail((236, 200))
        png = io.BytesIO()
        thumb.save(png, "PNG")
        pixmap = QPixmap()
        pixmap.loadFromData(png.getvalue(), "PNG")
        self.thumbnail.setPixmap(pixmap)
        self.file_label.setText(Path(name).name)
        self.status.clear()
        self.update_controls()

    def start_generation(self) -> None:
        if self.job is not None or self.image is None:
            return
        self.job = GenerationJob(self.endpoint, self.image, self, self.gradio)
        self.job.progress.connect(self.receive_code)
        self.job.completed.connect(self.generation_completed)
        self.job.failed.connect(self.generation_failed)
        self.job.finished.connect(self.generation_finished)
        self.job.finished.connect(self.job.deleteLater)
        self.project = None
        self.preview.hide()
        self.empty_preview.setText("Bản xem trước sẽ hiện khi sinh mã xong.")
        self.empty_preview.show()
        for editor in self.editors.values():
            editor.clear()
        self.tabs.setCurrentIndex(1)
        self.heading.setText("Đang sinh mã")
        self.stage = "Đang gửi ảnh và chờ phản hồi"
        self.active_file = None
        self.partial_code = dict.fromkeys(PROJECT_FILES, "")
        self.elapsed.start()
        self.busy.show()
        self.timer.start(1000)
        self.refresh_status()
        self.update_controls()
        self.job.start()

    def refresh_status(self) -> None:
        self.status.setText(f"{self.stage} · {self.elapsed.elapsed() // 1000} giây")

    @Slot(str, str, str)
    def receive_code(self, html_code: str, css: str, js: str) -> None:
        parts = (html_code, css, js)
        if not any(parts):
            self.stage = "Đã nhận ảnh, đang chờ mã đầu tiên"
        for key, code in zip(PROJECT_FILES, parts):
            editor = self.editors[key]
            previous = self.partial_code[key]
            if code == previous:
                continue
            self.partial_code[key] = code
            if code.startswith(previous):
                editor.moveCursor(QTextCursor.MoveOperation.End)
                editor.insertPlainText(code[len(previous):])
            else:
                editor.setPlainText(code)
            editor.moveCursor(QTextCursor.MoveOperation.End)
            if code and self.active_file != key:
                self.active_file = key
                self.tabs.setCurrentWidget(editor)
        if self.active_file:
            self.stage = f"Đang sinh {PROJECT_FILES[self.active_file]} · {sum(map(len, parts))} ký tự"
        self.refresh_status()

    @Slot(dict)
    def generation_completed(self, project: dict[str, str]) -> None:
        self.timer.stop()
        self.show_project(project)
        count = sum(len(project[key]) for key in PROJECT_FILES)
        self.status.setText(f"Hoàn tất · {count} ký tự · {self.elapsed.elapsed() / 1000:.1f} giây")

    @Slot(str)
    def generation_failed(self, message: str) -> None:
        self.timer.stop()
        self.heading.setText("Sinh mã thất bại")
        self.empty_preview.setText("Chưa có bản xem trước. Hãy thử lại.")
        self.status.setText(f"Không thể sinh mã. {message}")

    @Slot()
    def generation_finished(self) -> None:
        self.busy.hide()
        self.job = None
        self.update_controls()

    def update_controls(self) -> None:
        available = self.job is None
        self.choose.setEnabled(available)
        self.input_panel.setAcceptDrops(available)
        self.generate.setEnabled(available and self.image is not None)
        self.save.setEnabled(self.project is not None)
        self.mobile.setEnabled(self.project is not None)
        self.copy.setEnabled(self.tabs.currentWidget() in self.editors.values() and self.project is not None)

    def show_project(self, project: dict[str, str]) -> None:
        self.project = project
        self.heading.setText("Kết quả")
        for key, editor in self.editors.items():
            editor.setPlainText(project[key])
        source = html.escape(
            f'<!doctype html><meta charset="utf-8"><meta http-equiv="Content-Security-Policy" content="{PREVIEW_POLICY}">'
            + project["bundle_html"],
            quote=True,
        )
        width = "min(100%, 390px)" if self.mobile.isChecked() else "100%"
        self.preview.setHtml(
            '<!doctype html><style>body{margin:0;background:#edf2e9;display:flex;justify-content:center}'
            'iframe{border:0;height:100vh;background:white}</style>'
            f'<iframe title="Xem trước giao diện" sandbox="allow-scripts" style="width:{width}" srcdoc="{source}"></iframe>'
        )
        self.empty_preview.hide()
        self.preview.show()
        self.tabs.setCurrentIndex(0)
        self.update_controls()

    @Slot(bool)
    def set_mobile(self, enabled: bool) -> None:
        width = "min(100%, 390px)" if enabled else "100%"
        self.preview.page().runJavaScript(
            f'document.querySelector("iframe")?.style.setProperty("width", "{width}");'
        )

    def copy_code(self) -> None:
        editor = self.tabs.currentWidget()
        if isinstance(editor, QPlainTextEdit):
            QApplication.clipboard().setText(editor.toPlainText())
            self.status.setText("Đã sao chép mã.")

    def save_zip(self) -> None:
        if self.project is None:
            return
        name, _ = QFileDialog.getSaveFileName(self, "Lưu tệp dự án", "pixel-sang-code.zip", "ZIP (*.zip)")
        if not name:
            return
        path = Path(name)
        if path.suffix.lower() != ".zip":
            path = path.with_name(path.name + ".zip")
        try:
            path.write_bytes(project_zip(self.project))
        except OSError as exc:
            self.status.setText(f"Không lưu được ZIP. {exc}")
        else:
            self.status.setText(f"Đã lưu {path.name}.")

    def closeEvent(self, event) -> None:
        if self.job is not None:
            self.status.setText("Đợi lượt sinh mã hoàn thành rồi đóng ứng dụng.")
            event.ignore()
        else:
            super().closeEvent(event)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    api = parser.add_mutually_exclusive_group()
    api.add_argument("--gradio-url", help="URL của ứng dụng Gradio")
    api.add_argument("--endpoint", help="URL POST của API FastAPI")
    args = parser.parse_args()
    config = dotenv_values(DEFAULT_ENV_FILE)
    endpoint = args.endpoint or config.get("UI_GENERATE_ENDPOINT")
    gradio = None
    if args.gradio_url or not endpoint:
        endpoint = (args.gradio_url or config.get("UI_GRADIO_URL") or "").strip()
        if not endpoint:
            parser.error(f"Thiếu UI_GRADIO_URL trong {DEFAULT_ENV_FILE}")
        gradio = GradioProxyBackend(replace(Settings.from_env(), gradio_url=endpoint))
    app = QApplication([])
    window = DesktopWindow(endpoint, gradio)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
