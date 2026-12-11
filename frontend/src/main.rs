use std::io::{Cursor, Write};
use std::rc::Rc;

use gloo_net::http::Request;
use js_sys::{Array, Uint8Array};
use serde::Deserialize;
use wasm_bindgen::{closure::Closure, JsCast};
use wasm_bindgen_futures::{spawn_local, JsFuture};
use web_sys::{Blob, DragEvent, File, FormData, HtmlAnchorElement, HtmlInputElement, Url};
use yew::prelude::*;
use zip::{write::SimpleFileOptions, ZipWriter};

const MAX_IMAGE_BYTES: f64 = 10.0 * 1024.0 * 1024.0;
const ACCEPTED_IMAGES: &str = "image/png,image/jpeg,image/webp";
const GENERATE_ENDPOINT: &str = match option_env!("UI_GENERATE_ENDPOINT") {
    Some(endpoint) => endpoint,
    None => "/api/generate",
};

#[derive(Clone, Copy, PartialEq)]
enum View {
    Preview,
    Html,
    Css,
    Js,
}

impl View {
    fn label(self) -> &'static str {
        match self {
            Self::Preview => "Xem trước",
            Self::Html => "HTML",
            Self::Css => "CSS",
            Self::Js => "JavaScript",
        }
    }
}

#[derive(Deserialize)]
struct GeneratedProject {
    html: String,
    css: String,
    js: String,
    bundle_html: String,
}

#[derive(Deserialize)]
struct ApiError {
    detail: Option<String>,
}

impl GeneratedProject {
    fn demo() -> Self {
        let html = include_str!("../demo/index.html");
        let css = include_str!("../demo/style.css");
        let js = include_str!("../demo/script.js");
        let bundle_html = html
            .replace(
                "<link rel=\"stylesheet\" href=\"style.css\">",
                &format!("<style>{css}</style>"),
            )
            .replace(
                "<script defer src=\"script.js\"></script>",
                &format!("<script defer>{js}</script>"),
            );
        Self {
            html: html.into(),
            css: css.into(),
            js: js.into(),
            bundle_html,
        }
    }

    fn code(&self, view: View) -> Option<(&'static str, &str)> {
        match view {
            View::Preview => None,
            View::Html => Some(("index.html", &self.html)),
            View::Css => Some(("style.css", &self.css)),
            View::Js => Some(("script.js", &self.js)),
        }
    }

    fn preview(&self) -> String {
        // Allow inline preview scripts and restrict subresources to embedded assets.
        let policy = "default-src 'none'; img-src data: blob:; font-src data:; \
                      style-src 'unsafe-inline'; script-src 'unsafe-inline'; \
                      base-uri 'none'; form-action 'none'";
        format!(
            "<!doctype html><meta http-equiv=\"Content-Security-Policy\" content=\"{policy}\">{}",
            self.bundle_html.trim_start()
        )
    }

    fn zip(&self) -> zip::result::ZipResult<Vec<u8>> {
        let mut writer = ZipWriter::new(Cursor::new(Vec::new()));
        for (name, body) in [
            ("index.html", &self.html),
            ("style.css", &self.css),
            ("script.js", &self.js),
        ] {
            writer.start_file(name, SimpleFileOptions::default())?;
            writer.write_all(body.as_bytes())?;
        }
        Ok(writer.finish()?.into_inner())
    }
}

struct SelectedImage {
    file: File,
    url: String,
}

impl SelectedImage {
    fn new(file: File) -> Result<Self, &'static str> {
        let mime = file.type_();
        if !ACCEPTED_IMAGES.split(',').any(|accepted| accepted == mime) {
            return Err("Hãy chọn ảnh PNG, JPG hoặc WebP.");
        }
        if file.size() == 0.0 || file.size() > MAX_IMAGE_BYTES {
            return Err("Ảnh cần có dung lượng từ 1 byte đến 10 MB.");
        }
        let url = Url::create_object_url_with_blob(&file)
            .map_err(|_| "Trình duyệt không thể mở ảnh này.")?;
        Ok(Self { file, url })
    }
}

impl Drop for SelectedImage {
    fn drop(&mut self) {
        let _ = Url::revoke_object_url(&self.url);
    }
}

async fn generate(file: &File) -> Result<GeneratedProject, String> {
    let upload_error = "Không thể chuẩn bị ảnh để gửi đi.";
    let data = FormData::new().map_err(|_| upload_error)?;
    data.append_with_blob_and_filename("image", file, &file.name())
        .map_err(|_| upload_error)?;
    let response = Request::post(GENERATE_ENDPOINT)
        .body(data)
        .map_err(|_| upload_error)?
        .send()
        .await
        .map_err(|_| "Không kết nối được với API sinh mã.")?;
    if matches!(response.status(), 404 | 405 | 502 | 503) {
        return Err("API sinh mã chưa sẵn sàng. Bạn có thể mở kết quả mẫu.".into());
    }
    if !response.ok() {
        let status = response.status();
        let detail = response
            .json::<ApiError>()
            .await
            .ok()
            .and_then(|err| err.detail)
            .filter(|msg| !msg.trim().is_empty());
        return Err(match detail {
            Some(msg) => format!("API xử lý ảnh thất bại (HTTP {status}): {msg}"),
            None => format!("API xử lý ảnh thất bại (HTTP {status})."),
        });
    }
    let project: GeneratedProject = response
        .json()
        .await
        .map_err(|_| "API chưa trả về đủ HTML, CSS, JavaScript và bản xem trước.")?;
    if project.html.trim().is_empty() || project.bundle_html.trim().is_empty() {
        return Err("API trả về HTML hoặc bản xem trước trống.".into());
    }
    Ok(project)
}

fn download(project: &GeneratedProject) -> Result<(), &'static str> {
    let bytes = project.zip().map_err(|_| "Không thể tạo tệp ZIP.")?;
    let parts = Array::of1(&Uint8Array::from(bytes.as_slice()));
    let blob = Blob::new_with_u8_array_sequence(&parts).map_err(|_| "Không thể tạo tệp tải về.")?;
    let document = web_sys::window()
        .and_then(|window| window.document())
        .ok_or("Không thể mở hộp thoại tải xuống.")?;
    let anchor = document
        .create_element("a")
        .map_err(|_| "Không thể tạo liên kết tải xuống.")?;
    let anchor: HtmlAnchorElement = anchor.unchecked_into();
    let url = Url::create_object_url_with_blob(&blob).map_err(|_| "Không thể mở tệp ZIP.")?;
    anchor.set_href(&url);
    anchor.set_download("pixel-sang-code.zip");
    anchor.click();
    if let Some(window) = web_sys::window() {
        let cleanup = Closure::once_into_js(move || {
            let _ = Url::revoke_object_url(&url);
        });
        let _ = window.set_timeout_with_callback_and_timeout_and_arguments_0(
            cleanup.unchecked_ref(),
            1_000,
        );
    }
    Ok(())
}

#[function_component(App)]
fn app() -> Html {
    let image = use_state(|| None::<Rc<SelectedImage>>);
    let project = use_state(GeneratedProject::demo);
    let is_demo = use_state(|| true);
    let view = use_state(|| View::Preview);
    let mobile = use_state(|| false);
    let dragging = use_state(|| false);
    let loading = use_state(|| false);
    let elapsed_secs = use_state(|| 0_u32);
    let error = use_state(|| None::<String>);
    let status = use_state(String::new);

    {
        let elapsed_secs = elapsed_secs.clone();
        use_effect_with(*loading, move |is_loading| {
            let mut interval_id: Option<i32> = None;
            let mut _tick_closure: Option<Closure<dyn FnMut()>> = None;
            if *is_loading {
                elapsed_secs.set(0);
                if let Some(window) = web_sys::window() {
                    let elapsed = elapsed_secs.clone();
                    let secs = std::rc::Rc::new(std::cell::Cell::new(0_u32));
                    let cb = Closure::<dyn FnMut()>::new(move || {
                        let next = secs.get().saturating_add(1);
                        secs.set(next);
                        elapsed.set(next);
                    });
                    if let Ok(id) = window.set_interval_with_callback_and_timeout_and_arguments_0(
                        cb.as_ref().unchecked_ref(),
                        1_000,
                    ) {
                        interval_id = Some(id);
                        _tick_closure = Some(cb);
                    }
                }
            }
            move || {
                if let (Some(window), Some(id)) = (web_sys::window(), interval_id) {
                    window.clear_interval_with_handle(id);
                }
                drop(_tick_closure);
            }
        });
    }

    let select_file = {
        let image = image.clone();
        let error = error.clone();
        let status = status.clone();
        Callback::from(move |file: File| {
            status.set(String::new());
            match SelectedImage::new(file) {
                Ok(selected) => {
                    image.set(Some(Rc::new(selected)));
                    error.set(None);
                }
                Err(message) => error.set(Some(message.into())),
            }
        })
    };
    let on_file_change = {
        let select_file = select_file.clone();
        Callback::from(move |event: Event| {
            let input: HtmlInputElement = event.target_unchecked_into();
            if let Some(file) = input.files().and_then(|files| files.get(0)) {
                select_file.emit(file);
            }
            input.set_value("");
        })
    };
    let on_drop = {
        let loading = loading.clone();
        let dragging = dragging.clone();
        Callback::from(move |event: DragEvent| {
            event.prevent_default();
            dragging.set(false);
            if !*loading {
                if let Some(file) = event.data_transfer().and_then(|data| data.files()).and_then(|files| files.get(0)) {
                    select_file.emit(file);
                }
            }
        })
    };
    let on_drag_over = {
        let loading = loading.clone();
        let dragging = dragging.clone();
        Callback::from(move |event: DragEvent| {
            event.prevent_default();
            dragging.set(!*loading);
        })
    };
    let on_drag_leave = {
        let dragging = dragging.clone();
        Callback::from(move |_: DragEvent| dragging.set(false))
    };
    let remove_image = {
        let image = image.clone();
        let error = error.clone();
        Callback::from(move |_| {
            image.set(None);
            error.set(None);
        })
    };
    let open_demo = {
        let project = project.clone();
        let is_demo = is_demo.clone();
        let view = view.clone();
        let error = error.clone();
        let status = status.clone();
        Callback::from(move |_| {
            project.set(GeneratedProject::demo());
            is_demo.set(true);
            view.set(View::Preview);
            error.set(None);
            status.set(String::new());
        })
    };
    let submit = {
        let image = image.clone();
        let project = project.clone();
        let is_demo = is_demo.clone();
        let view = view.clone();
        let loading = loading.clone();
        let error = error.clone();
        let status = status.clone();
        Callback::from(move |event: SubmitEvent| {
            event.prevent_default();
            let Some(selected) = (*image).clone().filter(|_| !*loading) else {
                return;
            };
            loading.set(true);
            error.set(None);
            status.set(String::new());
            let (project, is_demo, view, loading, error, status) = (
                project.clone(), is_demo.clone(), view.clone(), loading.clone(), error.clone(), status.clone(),
            );
            spawn_local(async move {
                match generate(&selected.file).await {
                    Ok(generated) => {
                        project.set(generated);
                        is_demo.set(false);
                        view.set(View::Preview);
                        status.set("Đã sinh mã từ ảnh.".into());
                    }
                    Err(message) => error.set(Some(message)),
                }
                loading.set(false);
            });
        })
    };
    let download_zip = {
        let project = project.clone();
        let status = status.clone();
        Callback::from(move |_| {
            status.set(match download(&project) {
                Ok(()) => "Đã tạo tệp ZIP.".into(),
                Err(error) => error.into(),
            });
        })
    };
    let copy_code = {
        let project = project.clone();
        let status = status.clone();
        let view = *view;
        Callback::from(move |_| {
            if let Some((_, code)) = project.code(view) {
                let code = code.to_owned();
                let status = status.clone();
                spawn_local(async move {
                    let copied = if let Some(window) = web_sys::window().filter(|window| window.is_secure_context()) {
                        JsFuture::from(window.navigator().clipboard().write_text(&code))
                            .await
                            .is_ok()
                    } else {
                        false
                    };
                    status.set(if copied {
                        "Đã sao chép mã.".into()
                    } else {
                        "Không thể sao chép. Bạn có thể chọn mã để sao chép thủ công.".into()
                    });
                });
            }
        })
    };
    let desktop_preview = {
        let mobile = mobile.clone();
        Callback::from(move |_| mobile.set(false))
    };
    let mobile_preview = {
        let mobile = mobile.clone();
        Callback::from(move |_| mobile.set(true))
    };

    html! {
        <>
            <header class="topbar">
                <div class="site-shell topbar-inner">
                    <a class="brand" href="./" aria-label="Pixel sang Code, trang chủ">
                        <span class="brand-mark" aria-hidden="true">{"‹/›"}</span>
                        {"Pixel sang Code"}
                    </a>
                    <button class="text-button" type="button" onclick={open_demo} disabled={*loading}>
                        {"Mở kết quả mẫu"} <span aria-hidden="true">{"↗"}</span>
                    </button>
                </div>
            </header>
            <main class="site-shell">
                <div class="intro">
                    <h1>{"Từ ảnh thiết kế"}<br /><em>{"đến mã nguồn."}</em></h1>
                    <p>{"Tải ảnh giao diện lên để tạo HTML, CSS và JavaScript."}</p>
                </div>
                <div class="workspace">
                    <form class="panel input-panel" onsubmit={submit}>
                        <div class="panel-title">
                            <h2>{"Ảnh đầu vào"}</h2>
                            <p>{"Chọn ảnh chụp giao diện bạn muốn chuyển thành mã."}</p>
                        </div>
                        <label class={classes!("drop-zone", (*dragging).then_some("dragging"))}
                            ondrop={on_drop} ondragover={on_drag_over} ondragleave={on_drag_leave}>
                            <input type="file" accept={ACCEPTED_IMAGES} onchange={on_file_change} disabled={*loading}
                                aria-label="Chọn ảnh giao diện" />
                            if let Some(selected) = &*image {
                                <img class="upload-preview" src={selected.url.clone()} alt="Ảnh giao diện đã chọn" />
                                <strong class="file-name">{selected.file.name()}</strong>
                                <span>{"Nhấn để đổi ảnh"}</span>
                            } else {
                                <span class="upload-icon" aria-hidden="true">{"↑"}</span>
                                <strong>{"Chọn ảnh hoặc kéo thả"}</strong>
                                <span>{"PNG, JPG, WebP · tối đa 10 MB"}</span>
                            }
                        </label>
                        if image.is_some() {
                            <button class="text-button remove-button" type="button" onclick={remove_image} disabled={*loading}>
                                {"Bỏ ảnh đã chọn"}
                            </button>
                        }
                        <button class="primary" type="submit" disabled={image.is_none() || *loading}>
                            if *loading {
                                <span class="btn-loading">
                                    <span class="spinner" aria-hidden="true"></span>
                                    {format!("Đang sinh mã… ({}s)", *elapsed_secs)}
                                </span>
                            } else {
                                {"Sinh mã nguồn"}
                            }
                            <span aria-hidden="true">{"→"}</span>
                        </button>
                        if *loading {
                            <p class="loading-hint" role="status">
                                {"Đang gửi ảnh tới mô hình và tạo 3 khối HTML / CSS / JS (thường mất 10–30 giây trên GPU)."}
                            </p>
                        }
                        if let Some(message) = &*error {
                            <p class="error" role="alert">{message.clone()}</p>
                        }
                    </form>

                    <section class="panel output-panel" aria-labelledby="result-heading" aria-busy={(*loading).to_string()}>
                        <div class="output-header">
                            <div class="panel-title">
                                <div class="title-row">
                                    <h2 id="result-heading">{"Kết quả"}</h2>
                                    if *loading {
                                        <span class="sample-label loading-badge">{"Đang xử lý"}</span>
                                    } else if *is_demo {
                                        <span class="sample-label">{"Mẫu"}</span>
                                    }
                                </div>
                                <p>{"Xem giao diện và mã nguồn của dự án."}</p>
                            </div>
                            <button class="secondary" type="button" onclick={download_zip} disabled={*loading}>
                                <span aria-hidden="true">{"↓"}</span>{"Tải ZIP"}
                            </button>
                        </div>
                        <nav class="views" aria-label="Nội dung kết quả">
                            {for [View::Preview, View::Html, View::Css, View::Js].into_iter().map(|tab| {
                                let active = *view == tab;
                                let view = view.clone();
                                let status = status.clone();
                                let onclick = Callback::from(move |_| {
                                    view.set(tab);
                                    status.set(String::new());
                                });
                                html! {
                                    <button type="button" {onclick} aria-pressed={active.to_string()} disabled={*loading}>
                                        {tab.label()}
                                    </button>
                                }
                            })}
                        </nav>
                        if *loading {
                            <div class="viewer generating-state" role="status" aria-live="polite">
                                <div class="spinner-lg" aria-hidden="true"></div>
                                <h3>{"Đang sinh giao diện từ ảnh thiết kế…"}</h3>
                                <p class="generating-stage">
                                    {if *elapsed_secs < 2 {
                                        "Bước 1/3: Đang gửi ảnh tới API suy luận"
                                    } else if *elapsed_secs < 8 {
                                        "Bước 2/3: Mô hình đang phân tích bố cục và màu sắc"
                                    } else {
                                        "Bước 3/3: Đang viết mã HTML, CSS và JavaScript"
                                    }}
                                </p>
                                <span class="elapsed-pill">{format!("Thời gian chờ: {} giây", *elapsed_secs)}</span>
                            </div>
                        } else if let Some((name, body)) = project.code(*view) {
                            <div class="viewer code-viewer">
                                <div class="viewer-toolbar">
                                    <span class="file-label">{name}</span>
                                    <button class="text-button" type="button" onclick={copy_code}>{"Sao chép"}</button>
                                </div>
                                <pre tabindex="0"><code>{body.to_owned()}</code></pre>
                            </div>
                        } else {
                            <div class="viewer">
                                <div class="viewer-toolbar">
                                    <span class="browser-dots" aria-hidden="true"><i></i><i></i><i></i></span>
                                    <div class="device-control" role="group" aria-label="Kích thước xem trước">
                                        <button type="button" aria-pressed={(!*mobile).to_string()}
                                            onclick={desktop_preview}>{"Máy tính"}</button>
                                        <button type="button" aria-pressed={(*mobile).to_string()}
                                            onclick={mobile_preview}>{"Điện thoại"}</button>
                                    </div>
                                </div>
                                <div class={classes!("preview-stage", (*mobile).then_some("mobile"))}>
                                    <iframe title="Xem trước giao diện" sandbox="allow-scripts" srcdoc={project.preview()}></iframe>
                                </div>
                            </div>
                        }
                        <p class="status" role="status">{(*status).clone()}</p>
                    </section>
                </div>
            </main>
        </>
    }
}

fn main() {
    yew::Renderer::<App>::new().render();
}
