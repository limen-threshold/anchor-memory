"""anchor_readlink.py — let the AI open a link and read it, page by page (v1.35).

The newspaper (v1.30) brings home a title, a short excerpt and a link. Until now the AI could not
open that link, so "I want to read this paper" ended at the abstract. ``read_link`` fetches a web
page or a PDF and returns its text in pages:

- PDF: detected by content type or the ``%PDF-`` magic; text extracted with ``pdftotext``
  (poppler) when installed, else ``pypdf`` when importable, else a plain message saying which
  of the two to install. Nothing is guessed from binary bytes.
- HTML: scripts and styles dropped, tags stripped, entities decoded.
- Paging: ``offset`` (characters). Every page ends with how much is left and the offset to pass
  next; the last page says so. arXiv abstract pages also point at the full PDF.
- Safety: http(s) only; hosts that resolve to private, loopback, link-local or reserved
  addresses are refused (every redirect hop is checked too) unless ANCHOR_READLINK_ALLOW_PRIVATE=1.
  Downloads are capped (ANCHOR_READLINK_MAX_MB, default 20).

Zero model, standard library only (plus the optional PDF extractor). Reading a link never stores
a memory; what the AI keeps is up to it.
"""
from __future__ import annotations

import html
import ipaddress
import os
import re
import shutil
import socket
import subprocess
import tempfile
import urllib.parse
import urllib.request

PAGE_HTML = 4000
PAGE_PDF = 8000
_CACHE: dict = {}          # url -> extracted text (pages of one document are not re-downloaded)
_CACHE_MAX = 8
UA = {"User-Agent": "Mozilla/5.0 (Anchor read_link)"}

TOOL_DEF = {
    "name": "read_link",
    "description": ("Open a web page or a PDF (for example an arXiv paper from the newspaper) and read its text. "
                    "Long documents come in pages: the end of each page says how much is left and which offset "
                    "to pass to keep reading."),
    "inputSchema": {"type": "object", "properties": {
        "url": {"type": "string", "description": "http(s) address"},
        "offset": {"type": "integer", "description": "character offset to continue from (given at the end of the previous page); omit for the start"},
    }, "required": ["url"]},
}
TOOL_NAMES = {TOOL_DEF["name"]}


class Refused(ValueError):
    pass


def _check_host(url: str) -> None:
    p = urllib.parse.urlparse(url)
    if p.scheme not in ("http", "https") or not p.hostname:
        raise Refused("only http(s) links can be opened")
    if os.getenv("ANCHOR_READLINK_ALLOW_PRIVATE", "").strip() in ("1", "true", "yes"):
        return
    try:
        infos = socket.getaddrinfo(p.hostname, p.port or (443 if p.scheme == "https" else 80))
    except socket.gaierror as e:
        raise Refused(f"cannot resolve {p.hostname}: {e}")
    for info in infos:
        ip = ipaddress.ip_address(info[4][0].split("%")[0])
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast or ip.is_unspecified:
            raise Refused(f"{p.hostname} points at a private or local address; set ANCHOR_READLINK_ALLOW_PRIVATE=1 to allow")


class _Redirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        _check_host(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _fetch(url: str, timeout: int = 30) -> tuple:
    _check_host(url)
    cap = int(float(os.getenv("ANCHOR_READLINK_MAX_MB", "20")) * 1024 * 1024)
    opener = urllib.request.build_opener(_Redirects())
    with opener.open(urllib.request.Request(url, headers=UA), timeout=timeout) as r:
        ctype = (r.headers.get("Content-Type") or "").lower()
        data = r.read(cap + 1)
        charset = r.headers.get_content_charset() or "utf-8"
    if len(data) > cap:
        raise Refused(f"larger than {cap // 1024 // 1024} MB")
    return ctype, data, charset


def pdf_to_text(data: bytes) -> str:
    """Extract text from PDF bytes. Raises RuntimeError with an install hint when no extractor exists."""
    exe = shutil.which("pdftotext")
    if exe:
        with tempfile.NamedTemporaryFile(suffix=".pdf") as f:
            f.write(data)
            f.flush()
            out = subprocess.run([exe, "-enc", "UTF-8", f.name, "-"], capture_output=True, timeout=120)
        text = out.stdout.decode("utf-8", "replace")
    else:
        try:
            import io
            from pypdf import PdfReader
        except ImportError:
            raise RuntimeError("this is a PDF and no PDF reader is installed here — install poppler "
                               "(pdftotext) or `pip install pypdf`")
        text = "\n\n".join((p.extract_text() or "") for p in PdfReader(io.BytesIO(data)).pages)
    text = re.sub(r"[ \t\f\r]+", " ", text)
    return re.sub(r"\n\s*\n+", "\n\n", text).strip()


def html_to_text(raw: str) -> str:
    raw = re.sub(r"(?is)<(script|style|noscript)[^>]*>.*?</\1>", " ", raw)
    raw = re.sub(r"(?i)<br\s*/?>|</p>|</div>|</h[1-6]>|</li>", "\n", raw)
    raw = re.sub(r"<[^>]+>", " ", raw)
    raw = html.unescape(raw)
    raw = re.sub(r"[ \t\f\r]+", " ", raw)
    return re.sub(r"\n\s*\n+", "\n\n", raw).strip()


def page(text: str, offset: int, size: int) -> str:
    total = len(text)
    offset = max(0, min(int(offset or 0), total))
    end = min(total, offset + size)
    body = text[offset:end]
    if offset == 0 and end >= total:
        return body
    head = f"[characters {offset}–{end} of {total}]\n" if offset else ""
    tail = (f"\n…({total - end} characters left; to continue: same url, offset={end})"
            if end < total else "\n(end of document)")
    return head + body + tail


def read(url: str, offset: int = 0) -> dict:
    url = (url or "").strip()
    if url in _CACHE:
        kind, text = _CACHE[url]
        return {"url": url, "kind": kind, "text": page(text, offset, PAGE_PDF if kind == "pdf" else PAGE_HTML)}
    try:
        ctype, data, charset = _fetch(url)
    except Refused as e:
        return {"url": url, "error": f"not opened: {e}"}
    except Exception as e:
        return {"url": url, "error": f"could not open the link: {type(e).__name__}: {e}"}
    if "pdf" in ctype or data[:5] == b"%PDF-":
        try:
            text, kind = pdf_to_text(data), "pdf"
        except RuntimeError as e:
            return {"url": url, "error": str(e)}
        if not text:
            return {"url": url, "error": "this PDF has no extractable text (probably scanned images)"}
    else:
        text, kind = html_to_text(data.decode(charset, "replace")), "html"
        m = re.search(r"arxiv\.org/abs/([\w.\-/]+?)(?:v\d+)?(?:[?#]|$)", url)
        if m:
            text = f"(arXiv abstract page. Full paper as PDF: https://arxiv.org/pdf/{m.group(1)})\n\n" + text
    if len(_CACHE) >= _CACHE_MAX:
        _CACHE.pop(next(iter(_CACHE)))
    _CACHE[url] = (kind, text)
    return {"url": url, "kind": kind, "text": page(text, offset, PAGE_PDF if kind == "pdf" else PAGE_HTML)}


def handle(db_path: str, name: str, args: dict) -> dict:
    args = args or {}
    if name != "read_link":
        return {"error": f"unknown tool {name}"}
    try:
        off = int(args.get("offset") or 0)
    except (TypeError, ValueError):
        off = 0
    return read(str(args.get("url") or ""), off)


if __name__ == "__main__":
    import sys
    r = read(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 0)
    print(r.get("error") or r["text"])
