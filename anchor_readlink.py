"""anchor_readlink.py — let the AI open a link and read it, page by page (v1.35).

The newspaper (v1.30) brings home a title, a short excerpt and a link. Until now the AI could not
open that link, so "I want to read this paper" ended at the abstract. ``read_link`` fetches a web
page or a PDF and returns its text in pages.

Everything that touches the untrusted page — the download, decompression, HTML parsing and PDF
text extraction — runs in a separate child process that is killed after a fixed time
(ANCHOR_READLINK_TIMEOUT, default 90 s), with its output capped and (on Linux) its memory capped.
A slow-drip server, a page built to stall a parser or a hostile PDF can make one read fail; they
cannot hang or exhaust the server that called the tool.

- PDF: by content type or the ``%PDF-`` header; ``pdftotext`` (poppler) when installed, else
  ``pypdf``; with neither, the tool says which to install. Other binary types are refused.
- HTML: scripts/styles dropped; the raw page is capped at 2 MB before parsing.
- Paging: ``offset`` (characters); every page ends with how much is left and the offset to pass
  next; the last page says so. arXiv abstract pages point at the full PDF first.
- Network: http(s) only; the name is resolved once and every address must be public
  (``is_global``; IPv4 carried inside IPv6 — mapped, compatible, 6to4, NAT64 — is judged as IPv4;
  100.64.0.0/10 and multicast are refused); the socket is opened to that same checked address with
  the original Host header / TLS name, and every redirect hop goes through the same path.
  Environment proxies are NOT used by default (a proxy resolves names where this check cannot
  see them). Opt-ins, each weakening the check, documented in the release notes:
  ANCHOR_READLINK_USE_PROXY=1 (use HTTP(S)_PROXY; only literally-local names are then refused),
  ANCHOR_READLINK_FAKE_IP=1 (accept 198.18.0.0/15, which Clash/Surge "fake-IP" mode returns for
  every name — the real destination is then not checked), ANCHOR_READLINK_ALLOW_PRIVATE=1 (no
  address check at all). Download cap ANCHOR_READLINK_MAX_MB (20).

Zero model, standard library only (plus the optional PDF extractor). Reading a link never stores
a memory; what the AI keeps is up to it.
"""
from __future__ import annotations

import http.client
import ipaddress
import json
import os
import re
import socket
import ssl
import subprocess
import sys
import tempfile
import threading
import urllib.parse
import urllib.request

PAGE_HTML = 4000
PAGE_PDF = 8000
HTML_RAW_CAP = 2 * 1024 * 1024
TEXT_CAP = 2_000_000
MEM_MB = 1536
_CACHE: dict = {}
_CACHE_MAX = 8
_CACHE_LOCK = threading.Lock()
UA = {"User-Agent": "Mozilla/5.0 (Anchor read_link)", "Accept-Encoding": "identity"}
_FAKE_IP = ipaddress.ip_network("198.18.0.0/15")
_CGNAT = ipaddress.ip_network("100.64.0.0/10")
_NAT64 = ipaddress.ip_network("64:ff9b::/96")
_NAT64_LOCAL = ipaddress.ip_network("64:ff9b:1::/48")
_V4TRANSLATED = ipaddress.ip_network("::ffff:0:0:0/96")
_V4COMPAT = ipaddress.ip_network("::/96")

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


def _flag(name: str) -> bool:
    return os.getenv(name, "").strip().lower() in ("1", "true", "yes")


def ip_ok(ip) -> bool:
    """Public unicast address? IPv4 carried inside IPv6 is judged as that IPv4."""
    ip = ipaddress.ip_address(str(ip).split("%")[0])
    if ip.version == 6:
        if ip.ipv4_mapped:
            return ip_ok(ip.ipv4_mapped)
        if ip.sixtofour:
            return ip_ok(ip.sixtofour)
        if ip in _NAT64 or ip in _NAT64_LOCAL or ip in _V4TRANSLATED or (ip in _V4COMPAT and int(ip) > 1):
            return ip_ok(ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF))
    if ip.is_multicast:
        return False
    if ip.version == 4 and ip in _FAKE_IP:
        return _flag("ANCHOR_READLINK_FAKE_IP")
    if ip.version == 4 and ip in _CGNAT:
        return False
    return ip.is_global


def _resolve_checked(host: str, port: int) -> list:
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except socket.gaierror as e:
        raise Refused(f"cannot resolve {host}: {e}")
    addrs = []
    for fam, _, _, _, sa in infos:
        if not _flag("ANCHOR_READLINK_ALLOW_PRIVATE") and not ip_ok(sa[0]):
            hint = (" (this looks like a fake-IP proxy; see ANCHOR_READLINK_FAKE_IP)"
                    if ipaddress.ip_address(sa[0].split("%")[0]).version == 4 and ipaddress.ip_address(sa[0]) in _FAKE_IP else "")
            raise Refused(f"{host} points at a private or local address ({sa[0]}){hint}")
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
    if h == "localhost" or h.endswith(".localhost") or h.endswith(".local"):
        return True
    try:
        return not ip_ok(h)
    except ValueError:
        return False


def _check_url(url: str) -> None:
    p = urllib.parse.urlparse(url)
    if p.scheme not in ("http", "https") or not p.hostname:
        raise Refused("only http(s) links can be opened")
    if not _flag("ANCHOR_READLINK_ALLOW_PRIVATE") and _literal_local(p.hostname):
        raise Refused(f"{p.hostname} is a local address")


class _Redirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        _check_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _opener():
    if _flag("ANCHOR_READLINK_USE_PROXY") or _flag("ANCHOR_READLINK_ALLOW_PRIVATE"):
        return urllib.request.build_opener(_Redirects())
    # environment proxies are ignored on purpose: every hop connects directly to a checked address
    return urllib.request.build_opener(urllib.request.ProxyHandler({}), _HTTPHandler(), _HTTPSHandler(), _Redirects())


# ── the child: everything that touches the page ───────────────────────────────

_TEXTY = re.compile(r"^(text/|application/(xhtml\+xml|xml|json|javascript|ld\+json|rss\+xml|atom\+xml))")


def html_to_text(raw: str) -> str:
    from html.parser import HTMLParser

    class _Text(HTMLParser):
        SKIP = {"script", "style", "noscript", "template"}
        BREAK = {"p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "section", "article"}

        def __init__(self):
            super().__init__(convert_charrefs=True)
            self.out, self.skip = [], 0

        def handle_starttag(self, tag, attrs):
            if tag in self.SKIP:
                self.skip += 1
            elif tag in self.BREAK:
                self.out.append("\n")

        def handle_endtag(self, tag):
            if tag in self.SKIP and self.skip:
                self.skip -= 1
            elif tag in self.BREAK:
                self.out.append("\n")

        def handle_data(self, data):
            if not self.skip:
                self.out.append(data)

    p = _Text()
    p.feed(raw[:HTML_RAW_CAP])
    p.close()
    text = re.sub(r"[ \t\f\r]+", " ", "".join(p.out))
    return re.sub(r"\n\s*\n+", "\n\n", text).strip()[:TEXT_CAP]


def _pdf_text(data: bytes) -> str:
    import shutil
    fd, path = tempfile.mkstemp(suffix=".pdf", dir=os.getenv("ANCHOR_READLINK_TMPDIR") or None)
    try:
        with os.fdopen(fd, "wb") as f:      # closed before pdftotext opens it (Windows)
            f.write(data)
        exe = shutil.which("pdftotext")
        if exe:
            out = subprocess.run([exe, "-enc", "UTF-8", "-l", "500", path, "-"], capture_output=True,
                                 timeout=max(5.0, float(os.getenv("ANCHOR_READLINK_TIMEOUT", "90")) - 5))
            if out.returncode != 0 and not out.stdout:
                raise RuntimeError("this PDF could not be read: " + out.stderr.decode("utf-8", "replace").strip()[-200:])
            text = out.stdout[: TEXT_CAP * 4].decode("utf-8", "replace")
        else:
            try:
                from pypdf import PdfReader
            except ImportError:
                raise RuntimeError("this is a PDF and no PDF reader is installed here — install poppler "
                                   "(pdftotext) or `pip install pypdf`")
            parts, size = [], 0
            for pg in PdfReader(path).pages[:500]:
                t = pg.extract_text() or ""
                parts.append(t)
                size += len(t)
                if size > TEXT_CAP:
                    break
            text = "\n\n".join(parts)
    finally:
        try:
            os.remove(path)
        except OSError:
            pass
    text = re.sub(r"[ \t\f\r]+", " ", text)
    return re.sub(r"\n\s*\n+", "\n\n", text).strip()[:TEXT_CAP]


def _child(url: str) -> dict:
    try:
        import resource   # memory cap where the OS honours it (Linux); macOS ignores RLIMIT_AS
        lim = MEM_MB * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_AS, (lim, lim))
    except Exception:
        pass
    try:
        _check_url(url)
        cap = int(float(os.getenv("ANCHOR_READLINK_MAX_MB", "20")) * 1024 * 1024)
        with _opener().open(urllib.request.Request(url, headers=UA), timeout=30) as r:
            ctype = (r.headers.get("Content-Type") or "").lower().strip()
            enc = (r.headers.get("Content-Encoding") or "identity").lower()
            charset = r.headers.get_content_charset() or "utf-8"
            data = r.read(cap + 1)
        if len(data) > cap:
            return {"error": f"not opened: larger than {cap // 1024 // 1024} MB"}
        if enc in ("gzip", "x-gzip", "deflate"):
            import zlib
            d = zlib.decompressobj(16 + zlib.MAX_WBITS if "gzip" in enc else zlib.MAX_WBITS)
            data = d.decompress(data, cap)
        elif enc != "identity":
            return {"error": f"not opened: unsupported content encoding {enc}"}
    except Refused as e:
        return {"error": f"not opened: {e}"}
    except Exception as e:
        hint = ""
        if urllib.request.getproxies() and not _flag("ANCHOR_READLINK_USE_PROXY"):
            hint = " (a proxy is configured in the environment but not used; set ANCHOR_READLINK_USE_PROXY=1 to use it)"
        return {"error": f"could not open the link: {type(e).__name__}: {str(e)[:200]}{hint}"}
    try:
        if "pdf" in ctype or data[:5] == b"%PDF-":
            text = _pdf_text(data)
            if not text:
                return {"error": "this PDF has no extractable text (probably scanned images)"}
            return {"kind": "pdf", "text": text}
        ctype_main = ctype.split(";")[0].strip()
        if (ctype_main and not _TEXTY.match(ctype_main)) or b"\x00" in data[:4096]:
            return {"error": f"not a document this tool reads ({ctype_main or 'binary data'})"}
        try:
            raw = data.decode(charset, "replace")
        except (LookupError, UnicodeError):
            raw = data.decode("utf-8", "replace")
        if "html" in ctype_main or "<html" in raw[:2000].lower():
            return {"kind": "html", "text": html_to_text(raw)}
        return {"kind": "text", "text": raw[:TEXT_CAP]}
    except RuntimeError as e:
        return {"error": str(e)}
    except Exception as e:
        return {"error": f"could not read the document: {type(e).__name__}: {str(e)[:200]}"}


def _kill_tree(proc) -> None:
    try:
        if os.name == "posix":
            import signal
            os.killpg(proc.pid, signal.SIGKILL)       # the child and anything it started (pdftotext)
        else:
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True)
    except Exception:
        pass
    try:
        proc.kill()
    except Exception:
        pass


def _run_child(url: str) -> dict:
    import shutil
    timeout = float(os.getenv("ANCHOR_READLINK_TIMEOUT", "90"))
    tmpdir = tempfile.mkdtemp(prefix="anchor_readlink_")
    here = os.path.dirname(os.path.abspath(__file__))   # also a zip path when installed zipped
    code = f"import sys; sys.path.insert(0, {here!r}); import anchor_readlink as a; a._child_main({url!r})"
    kw = {"start_new_session": True} if os.name == "posix" else {"creationflags": getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)}
    try:
        proc = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                env={**os.environ, "ANCHOR_READLINK_TMPDIR": tmpdir, "PYTHONIOENCODING": "utf-8"}, **kw)
        try:
            out, err = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            _kill_tree(proc)
            proc.communicate()
            return {"error": f"not opened: gave up after {int(timeout)} s"}
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
    if not out:
        return {"error": "the reader stopped without an answer" + (f" (exit {proc.returncode}: {err.decode('utf-8', 'replace').strip()[-160:]})" if proc.returncode else "")}
    try:
        return json.loads(out.decode("utf-8", "replace"))
    except Exception:
        return {"error": "the reader's answer could not be read (too large or cut off)"}


def _child_main(url: str) -> None:
    data = json.dumps(_child(url), ensure_ascii=False).encode("utf-8")   # bytes: never the console code page
    sys.stdout.buffer.write(data)
    sys.stdout.flush()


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


_FAILED: dict = {}   # url -> (time, error): a failing link is not retried for 5 minutes


def read(url: str, offset: int = 0) -> dict:
    import time as _t
    url = (url or "").strip()
    with _CACHE_LOCK:
        hit = _CACHE.get(url)
        failed = _FAILED.get(url)
    if not hit and failed and _t.time() - failed[0] < 300:
        return {"url": url, "error": failed[1] + " (same answer as a moment ago; not retried for 5 minutes)"}
    if not hit:
        try:
            _check_url(url)                # cheap refusals without spawning a process
        except Refused as e:
            return {"url": url, "error": f"not opened: {e}"}
        r = _run_child(url)
        if r.get("error"):
            with _CACHE_LOCK:
                _FAILED[url] = (_t.time(), r["error"])
                if len(_FAILED) > 64:
                    _FAILED.pop(next(iter(_FAILED)))
            return {"url": url, "error": r["error"]}
        kind, text = r["kind"], r["text"]
        m = re.search(r"arxiv\.org/abs/([\w.\-/]+?)(?:v\d+)?(?:[?#]|$)", url)
        if m and kind != "pdf":
            text = f"(arXiv abstract page. Full paper as PDF: https://arxiv.org/pdf/{m.group(1)})\n\n" + text
        hit = (kind, text)
        with _CACHE_LOCK:
            if len(_CACHE) >= _CACHE_MAX:
                _CACHE.pop(next(iter(_CACHE)))
            _CACHE[url] = hit
    kind, text = hit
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
    if len(sys.argv) == 3 and sys.argv[1] == "--child":
        _child_main(sys.argv[2])
        sys.exit(0)
    r = read(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 0)
    print(r.get("error") or r["text"])
