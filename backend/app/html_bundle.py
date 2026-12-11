"""Tách 3 khối HTML / CSS / JS từ phản hồi mô hình và ghép bản xem trước độc lập."""

from __future__ import annotations

import re

_KNOWN_FENCE_LANGS = frozenset({"html", "htm", "css", "js", "javascript"})


def split_monolithic_html_to_parts(raw_html: str) -> dict[str, str]:
    """Tách các thẻ <style> và <script> nội tuyến khỏi 1 tệp HTML đơn."""
    text = (raw_html or "").strip()
    styles = [m.strip() for m in re.findall(r"<style\b[^>]*>([\s\S]*?)</style\s*>", text, re.IGNORECASE) if m.strip()]
    scripts = [
        m.strip()
        for m in re.findall(r"<script\b(?![^>]*\bsrc\s*=)[^>]*>([\s\S]*?)</script\s*>", text, re.IGNORECASE)
        if m.strip()
    ]
    cleaned = re.sub(r"<style\b[^>]*>[\s\S]*?</style\s*>", "", text, flags=re.IGNORECASE)
    cleaned = re.sub(r"<script\b(?![^>]*\bsrc\s*=)[^>]*>[\s\S]*?</script\s*>", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    return {
        "html": cleaned,
        "css": "\n\n".join(styles).strip(),
        "js": "\n\n".join(scripts).strip(),
    }


def ensure_external_asset_links(html_str: str) -> str:
    """Đảm bảo index.html có liên kết tới style.css và script.js khi xuất gói ZIP 3 tệp."""
    h = (html_str or "").strip()
    if not h:
        return (
            "<!DOCTYPE html>\n"
            "<html lang=\"vi\">\n"
            "<head>\n"
            "  <meta charset=\"UTF-8\" />\n"
            "  <meta name=\"viewport\" content=\"width=device-width, initial-scale=1.0\" />\n"
            "  <link rel=\"stylesheet\" href=\"style.css\" />\n"
            "</head>\n"
            "<body>\n"
            "  <script defer src=\"script.js\"></script>\n"
            "</body>\n"
            "</html>"
        )

    if not re.search(r"<html\b", h, re.IGNORECASE):
        h = (
            "<!DOCTYPE html>\n<html lang=\"vi\">\n<head>\n"
            "  <meta charset=\"UTF-8\" />\n"
            "  <meta name=\"viewport\" content=\"width=device-width, initial-scale=1.0\" />\n"
            "</head>\n<body>\n" + h + "\n</body>\n</html>"
        )

    if not re.search(r"<link\b[^>]*href\s*=\s*['\"][^'\"]*style\.css['\"]", h, re.IGNORECASE):
        link_tag = "  <link rel=\"stylesheet\" href=\"style.css\" />\n"
        m_head_end = re.search(r"</head\s*>", h, re.IGNORECASE)
        if m_head_end:
            h = h[: m_head_end.start()] + link_tag + h[m_head_end.start() :]
        else:
            m_html_open = re.search(r"<html\b[^>]*>", h, re.IGNORECASE)
            if m_html_open:
                h = h[: m_html_open.end()] + f"\n<head>\n{link_tag}</head>" + h[m_html_open.end() :]

    if not re.search(r"<script\b[^>]*src\s*=\s*['\"][^'\"]*script\.js['\"]", h, re.IGNORECASE):
        script_tag = "  <script defer src=\"script.js\"></script>\n"
        m_body_end = re.search(r"</body\s*>", h, re.IGNORECASE)
        if m_body_end:
            h = h[: m_body_end.start()] + script_tag + h[m_body_end.start() :]
        else:
            m_html_end = re.search(r"</html\s*>", h, re.IGNORECASE)
            if m_html_end:
                h = h[: m_html_end.start()] + script_tag + h[m_html_end.start() :]
            else:
                h = h + "\n" + script_tag.strip()

    return h.strip()


def _strip_code_comments(code: str, lang: str) -> str:
    s = (code or "").strip()
    if lang == "html":
        s = re.sub(r"<!--[\s\S]*?-->", "", s)
    elif lang == "css":
        s = re.sub(r"/\*[\s\S]*?\*/", "", s)
    elif lang == "js":
        s = re.sub(r"/\*[\s\S]*?\*/", "", s)
        s = re.sub(r"^\s*//.*$", "", s, flags=re.MULTILINE)
    return s.strip()


def parse_three_blocks(raw_text: str) -> dict[str, object]:
    """Bóc tách bền vững 3 khối ```html, ```css, ```js (hỗ trợ cả fallback 1-block)."""
    text = (raw_text or "").strip()
    fenced_blocks: list[tuple[str, str]] = []
    in_fence = False
    cur_lang = ""
    buf: list[str] = []

    for line in text.splitlines():
        m = re.match(r"^\s*`{3,}\s*([a-zA-Z0-9_+-]*)(?:\s+.*)?$", line)
        if m:
            tag = (m.group(1) or "").strip().lower()
            if not in_fence:
                in_fence = True
                cur_lang = tag
                buf = []
                continue
            if tag == "":
                fenced_blocks.append((cur_lang, "\n".join(buf).strip()))
                in_fence = False
                cur_lang = ""
                buf = []
                continue
            if tag in _KNOWN_FENCE_LANGS:
                fenced_blocks.append((cur_lang, "\n".join(buf).strip()))
                cur_lang = tag
                buf = []
                continue
        if in_fence:
            buf.append(line)

    if in_fence and buf:
        fenced_blocks.append((cur_lang, "\n".join(buf).strip()))

    html_fenced, css_fenced, js_fenced, unlabeled_fenced = [], [], [], []
    for lang, body in fenced_blocks:
        if not body:
            continue
        if lang in {"html", "htm"}:
            html_fenced.append(body)
        elif lang == "css":
            css_fenced.append(body)
        elif lang in {"js", "javascript"}:
            js_fenced.append(body)
        elif lang == "":
            unlabeled_fenced.append(body)

    strict_3blocks = bool(html_fenced and css_fenced and js_fenced)
    raw_html_join = "\n\n".join(html_fenced).strip()
    raw_css_join = "\n\n".join(css_fenced).strip()
    raw_js_join = "\n\n".join(js_fenced).strip()

    three_block_complete = bool(
        strict_3blocks
        and len(_strip_code_comments(raw_html_join, "html")) >= 50
        and len(_strip_code_comments(raw_css_join, "css")) >= 50
        and len(_strip_code_comments(raw_js_join, "js")) >= 30
    )

    used_fallback = False
    if strict_3blocks:
        inline_parts = split_monolithic_html_to_parts(raw_html_join)
        final_html = inline_parts["html"]
        final_css = raw_css_join or inline_parts["css"]
        final_js = raw_js_join or inline_parts["js"]
    else:
        used_fallback = True
        candidate_html = raw_html_join or (unlabeled_fenced[0] if unlabeled_fenced else "")
        if not candidate_html:
            m_doc = re.search(r"(<!DOCTYPE html[\s\S]*?</html>|<html[\s\S]*?</html>)", text, re.IGNORECASE)
            if m_doc:
                candidate_html = m_doc.group(1).strip()
            else:
                m_open = re.search(r"(<!DOCTYPE html[\s\S]*|<html[\s\S]*)", text, re.IGNORECASE)
                candidate_html = m_open.group(1).strip() if m_open else text

        inline_parts = split_monolithic_html_to_parts(candidate_html)
        final_html = inline_parts["html"]
        final_css = raw_css_join or inline_parts["css"]
        final_js = raw_js_join or inline_parts["js"]

    return {
        "html": final_html.strip(),
        "css": final_css.strip(),
        "js": final_js.strip(),
        "strict_3blocks": strict_3blocks,
        "three_block_complete": three_block_complete,
        "used_fallback": used_fallback,
    }


def _is_local_asset_url(url: str, ext: str) -> bool:
    u = (url or "").strip().lower().split("?")[0].split("#")[0]
    if not u or u.startswith(("http://", "https://", "//", "data:", "blob:")):
        return False
    return u.endswith(ext)


def bundle_to_single_html(parts: dict[str, object]) -> str:
    """Ghép html + <style>css</style> + <script>js</script>, gỡ link style.css/script.js cục bộ."""
    h = str(parts.get("html") or "").strip()
    c = str(parts.get("css") or "").strip()
    j = str(parts.get("js") or "").strip()

    def _strip_local_css_link(match: re.Match[str]) -> str:
        tag = match.group(0)
        m_href = re.search(r"href\s*=\s*['\"]([^'\"]+)['\"]", tag, re.IGNORECASE)
        if m_href and _is_local_asset_url(m_href.group(1), ".css"):
            return ""
        return tag

    def _strip_local_js_script(match: re.Match[str]) -> str:
        tag = match.group(0)
        m_src = re.search(r"src\s*=\s*['\"]([^'\"]+)['\"]", tag, re.IGNORECASE)
        if m_src and _is_local_asset_url(m_src.group(1), ".js"):
            return ""
        return tag

    h = re.sub(r"<link\b[^>]*>", _strip_local_css_link, h, flags=re.IGNORECASE)
    h = re.sub(
        r"<script\b[^>]*\bsrc\s*=\s*['\"][^'\"]+['\"][^>]*>\s*</script\s*>",
        _strip_local_js_script,
        h,
        flags=re.IGNORECASE,
    )
    h = re.sub(
        r"<script\b[^>]*\bsrc\s*=\s*['\"][^'\"]+['\"][^>]*/\s*>",
        _strip_local_js_script,
        h,
        flags=re.IGNORECASE,
    )

    if not re.search(r"<html\b", h, re.IGNORECASE):
        h = (
            "<!DOCTYPE html>\n<html lang=\"vi\">\n<head>\n"
            "  <meta charset=\"UTF-8\" />\n"
            "  <meta name=\"viewport\" content=\"width=device-width, initial-scale=1.0\" />\n"
            "</head>\n<body>\n" + h + "\n</body>\n</html>"
        )

    if c:
        style_block = f"\n<style>\n{c}\n</style>\n"
        m_head_end = re.search(r"</head\s*>", h, re.IGNORECASE)
        if m_head_end:
            h = h[: m_head_end.start()] + style_block + h[m_head_end.start() :]
        else:
            m_html_open = re.search(r"<html\b[^>]*>", h, re.IGNORECASE)
            if m_html_open:
                h = h[: m_html_open.end()] + f"\n<head>{style_block}</head>" + h[m_html_open.end() :]
            else:
                h = style_block + h

    if j:
        script_block = f"\n<script>\n{j}\n</script>\n"
        m_body_end = re.search(r"</body\s*>", h, re.IGNORECASE)
        if m_body_end:
            h = h[: m_body_end.start()] + script_block + h[m_body_end.start() :]
        else:
            m_html_end = re.search(r"</html\s*>", h, re.IGNORECASE)
            if m_html_end:
                h = h[: m_html_end.start()] + script_block + h[m_html_end.start() :]
            else:
                h = h + script_block

    return h.strip()


def build_generated_project(raw_text: str) -> dict[str, str]:
    """Chuyển chuỗi đầu ra của mô hình thành JSON 4 trường chuẩn cho frontend."""
    parsed = parse_three_blocks(raw_text)
    index_html = ensure_external_asset_links(str(parsed.get("html") or ""))
    css_code = str(parsed.get("css") or "").strip()
    js_code = str(parsed.get("js") or "").strip()
    bundle_html = bundle_to_single_html({"html": index_html, "css": css_code, "js": js_code})
    return {
        "html": index_html,
        "css": css_code,
        "js": js_code,
        "bundle_html": bundle_html,
    }
