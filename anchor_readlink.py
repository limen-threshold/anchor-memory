"""anchor_readlink.py — let the AI open a link and read it, page by page (v1.35).

The newspaper (v1.30) brings home a title, a short excerpt and a link. Until now the AI could not
open that link, so "I want to read this paper" ended at the abstract. ``read_link`` fetches a web
page or a PDF and returns its text in pages:

- PDF: detected by content type or the ``%PDF-`` magic; text extracted in a separate process
  (``pdftotext`` from poppler when installed, else ``pypdf``) under a time limit, a memory limit
  (POSIX) and an output cap — a hostile PDF can fail, it cannot take the server down. With neither
  extractor installed the tool says which to install. Other binary types are refused, not decoded.
- HTML: parsed in one linear pass (scripts/styles dropped); the raw page is capped first.
- Paging: ``offset`` (characters). Every page ends with how much is left and the offset to pass
  next; the last page says so. arXiv abstract pages point at the full PDF first.
- Network safety: http(s) only. The connection goes to the very address that was checked —
  the name is resolved once, every address must be public (``ip.is_global``; IPv4-mapped and 6to4
  addresses are checked as the IPv4 they carry; 100.64/10 is refused), and the socket is opened to
  that address with the original Host header / TLS name. Every redirect hop goes through the same
  check. ``198.18.0.0/15`` is allowed because Clash/Surge-style "fake-IP" proxies hand those out
  for every name. When an HTTP(S) proxy is configured in the environment the proxy does the
  resolving; then only names that are themselves local (localhost, private literals) are refused.
  ANCHOR_READLINK_ALLOW_PRIVATE=1 turns the address check off. Download cap ANCHOR_READLINK_MAX_MB
  (20); one overall time budget per fetch (60 s).

Zero model, standard library only (plus the optional PDF extractor). Reading a link never stores
a memory; what the AI keeps is up to it.
"""
from __future__ import annotations

import http.client
import ipaddress
import os
import re
import socket
import ssl
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
import urllib.request
from html.parser import HTMLParser

PAGE_HTML = 4000
PAGE_PDF = 8000
HTML_RAW_CAP = 2 * 1024 * 1024
TEXT_CAP = 2_000_000          # characters kept per document
FETCH_BUDGET = 60.0           # seconds for one whole download
PDF_TIMEOUT = 120
PDF_MEM_MB = 1536
_CACHE: dict = {}
_CACHE_MAX = 8
_CACHE_LOCK = threading.Lock()
UA = {"User-Agent": "Mozilla/5.0 (Anchor read_link)"}
_FAKE_IP = ipaddress.ip_network("198.18.0.0/15")
_CGNAT = ipaddress.ip_network("100.64.0.0/10")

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


def _allow_private() -> bool:
    return os.getenv("ANCHOR_READLINK_ALLOW_PRIVATE", "").strip().lower() in ("1", "true", "yes")


def ip_ok(ip) -> bool:
    """Public address? IPv4-mapped / 6to4 are judged by the IPv4 inside; fake-IP proxy range allowed."""
    ip = ipaddress.ip_address(str(ip).split("%")[0])
    if ip.version == 6:
        if ip.ipv4_mapped:
            return ip_ok(ip.ipv4_mapped)
        if ip.sixtofour:
            return ip_ok(ip.sixtofour)
    if ip.version == 4 and ip in _FAKE_IP:
        return True
    if ip.version == 4 and ip in _CGNAT:
        return False
    return ip.is_global


def _resolve_checked(host: str, port: int) -> list:
    """All addresses for host; Refused if any is not public (a name must not be half-private)."""
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except socket.gaierror as e:
        raise Refused(f"cannot resolve {host}: {e}")
    addrs = []
    for fam, _, _, _, sa in infos:
        if not _allow_private() and not ip_ok(sa[0]):
            raise Refused(f"{host} points at a private or local address ({sa[0]}); "
                          f"set ANCHOR_READLINK_ALLOW_PRIVATE=1 to allow")
        addrs.append((fam, sa))
    return addrs


def _connect_checked(host: str, port: int, timeout: float):
    last = None
    for fam, sa in _resolve_checked(host, port):
        s = socket.socket(fam, socket.SOCK_STREAM)
        s.settimeout(timeout)
        try:
            s.connect(sa)
            return s
        except OSError as e:
            last = e
            s.close()
    raise last or OSError(f"could not connect to {host}")


class _CheckedHTTP(http.client.HTTPConnection):
    def connect(self):
        self.sock = _connect_checked(self.host, self.port, self.timeout)


class _CheckedHTTPS(http.client.HTTPSConnection):
    def connect(self):
        sock = _connect_checked(self.host, self.port, self.timeout)
        ctx = getattr(self, "_context", None) or ssl.create_default_context()
        self.sock = ctx.wrap_socket(sock, server_hostname=self.host)


class _HTTPHandler(urllib.request.HTTPHandler):
    def http_open(self, req):
        return self.do_open(_CheckedHTTP, req)


class _HTTPSHandler(urllib.request.HTTPSHandler):
    def https_open(self, req):
        return self.do_open(_CheckedHTTPS, req, context=ssl.create_default_context())


def _literal_local(host: str) -> bool:
    h = (host or "").strip("[]").lower()
    if h in ("localhost",) or h.endswith(".localhost") or h.endswith(".local"):
        return True
    try:
        return not ip_ok(h)
    except ValueError:
        return False


def _proxied(scheme: str) -> bool:
    return bool(urllib.request.getproxies().get(scheme))


def _check_url(url: str) -> None:
    p = urllib.parse.urlparse(url)
    if p.scheme not in ("http", "https") or not p.hostname:
        raise Refused("only http(s) links can be opened")
    if not _allow_private() and _literal_local(p.hostname):
        raise Refused(f"{p.hostname} is a local address; set ANCHOR_READLINK_ALLOW_PRIVATE=1 to allow")


class _Redirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        _check_url(newurl)            # scheme + literal check; the address check happens on connect
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _opener(scheme: str):
    if _proxied(scheme) or _allow_private():
        # A configured proxy resolves names itself (fake-IP setups would fail any local check);
        # only literally-local names are refused, in _check_url.
        return urllib.request.build_opener(_Redirects())
    return urllib.request.build_opener(urllib.request.ProxyHandler({}), _HTTPHandler(), _HTTPSHandler(), _Redirects())


def _fetch(url: str, budget: float = FETCH_BUDGET) -> tuple:
    _check_url(url)
    cap = int(float(os.getenv("ANCHOR_READLINK_MAX_MB", "20")) * 1024 * 1024)
    deadline = time.monotonic() + budget
    scheme = urllib.parse.urlparse(url).scheme
    with _opener(scheme).open(urllib.request.Request(url, headers=UA), timeout=min(30, budget)) as r:
        ctype = (r.headers.get("Content-Type") or "").lower()
        charset = r.headers.get_content_charset() or "utf-8"
        chunks, total = [], 0
        while True:
            if time.monotonic() > deadline:
                raise Refused(f"download took longer than {int(budget)} s")
            b = r.read(65536)
            if not b:
                break
            total += len(b)
            if total > cap:
                raise Refused(f"larger than {cap // 1024 // 1024} MB")
            chunks.append(b)
    return ctype, b"".join(chunks), charset


# ── PDF: extracted in a child process with limits ─────────────────────────────

def _extract_child(path: str) -> None:
    """Runs in the child: print the PDF's text (capped) to stdout."""
    try:
        import resource
        lim = PDF_MEM_MB * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_AS, (lim, lim))
    except Exception:
        pass
    import shutil
    exe = shutil.which("pdftotext")
    if exe:
        out = subprocess.run([exe, "-enc", "UTF-8", "-l", "500", path, "-"], capture_output=True, timeout=PDF_TIMEOUT - 10)
        if out.returncode != 0 and not out.stdout:
            sys.stderr.write("pdftotext failed: " + out.stderr.decode("utf-8", "replace")[:300])
            sys.exit(3)
        text = out.stdout.decode("utf-8", "replace")
    else:
        try:
            from pypdf import PdfReader
        except ImportError:
            sys.exit(2)
        parts, size = [], 0
        for page in PdfReader(path).pages[:500]:
            t = page.extract_text() or ""
            parts.append(t)
            size += len(t)
            if size > TEXT_CAP:
                break
        text = "\n\n".join(parts)
    sys.stdout.write(text[:TEXT_CAP])


def pdf_to_text(data: bytes) -> str:
    """PDF bytes → text, via a child process. Raises RuntimeError with a plain reason on failure."""
    fd, path = tempfile.mkstemp(suffix=".pdf")
    try:
        with os.fdopen(fd, "wb") as f:      # closed before the child opens it (Windows)
            f.write(data)
        try:
            out = subprocess.run([sys.executable, os.path.abspath(__file__), "--extract-pdf", path],
                                 capture_output=True, timeout=PDF_TIMEOUT)
        except subprocess.TimeoutExpired:
            raise RuntimeError(f"this PDF took longer than {PDF_TIMEOUT} s to read and was given up")
        if out.returncode == 2:
            raise RuntimeError("this is a PDF and no PDF reader is installed here — install poppler "
                               "(pdftotext) or `pip install pypdf`")
        if out.returncode != 0:
            raise RuntimeError("this PDF could not be read: " + (out.stderr.decode("utf-8", "replace").strip()[-300:] or f"exit {out.returncode}"))
        text = out.stdout[: TEXT_CAP * 4].decode("utf-8", "replace")
    finally:
        try:
            os.remove(path)
        except OSError:
            pass
    text = re.sub(r"[ \t\f\r]+", " ", text)
    return re.sub(r"\n\s*\n+", "\n\n", text).strip()[:TEXT_CAP]


# ── HTML ──────────────────────────────────────────────────────────────────────

class _Text(HTMLParser):
    _SKIP = {"script", "style", "noscript", "template"}
    _BREAK = {"p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "section", "article"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.out, self.skip = [], 0

    def handle_starttag(self, tag, attrs):
        if tag in self._SKIP:
            self.skip += 1
        elif tag in self._BREAK:
            self.out.append("\n")

    def handle_endtag(self, tag):
        if tag in self._SKIP and self.skip:
            self.skip -= 1
        elif tag in self._BREAK:
            self.out.append("\n")

    def handle_data(self, data):
        if not self.skip:
            self.out.append(data)


def html_to_text(raw: str) -> str:
    p = _Text()
    p.feed(raw[:HTML_RAW_CAP])
    p.close()
    text = "".join(p.out)
    text = re.sub(r"[ \t\f\r]+", " ", text)
    return re.sub(r"\n\s*\n+", "\n\n", text).strip()[:TEXT_CAP]


# ── paging and the tool ───────────────────────────────────────────────────────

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


_TEXTY = ("text/", "html", "xml", "json", "javascript")


def read(url: str, offset: int = 0) -> dict:
    url = (url or "").strip()
    with _CACHE_LOCK:
        hit = _CACHE.get(url)
    if hit:
        kind, text = hit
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
    elif ctype and not any(t in ctype for t in _TEXTY):
        return {"url": url, "error": f"not a document this tool reads ({ctype.split(';')[0]})"}
    else:
        try:
            raw = data.decode(charset, "replace")
        except LookupError:
            raw = data.decode("utf-8", "replace")
        is_html = "html" in ctype or "<html" in raw[:2000].lower()
        text, kind = (html_to_text(raw), "html") if is_html else (raw[:TEXT_CAP], "text")
        m = re.search(r"arxiv\.org/abs/([\w.\-/]+?)(?:v\d+)?(?:[?#]|$)", url)
        if m:
            text = f"(arXiv abstract page. Full paper as PDF: https://arxiv.org/pdf/{m.group(1)})\n\n" + text
    with _CACHE_LOCK:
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
    if len(sys.argv) == 3 and sys.argv[1] == "--extract-pdf":
        _extract_child(sys.argv[2])
        sys.exit(0)
    r = read(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 0)
    print(r.get("error") or r["text"])
