"""SSRF protection: blocked addresses, redirect re-validation, IP pinning."""
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from app.tools import safe_http
from app.tools.safe_http import UnsafeURLError, safe_get, validate_url
from app.tools.scraper import fetch_page_text

BLOCKED = [
    "http://127.0.0.1/", "http://localhost/", "http://10.0.0.5/", "http://192.168.1.1/",
    "http://172.16.0.1/", "http://169.254.169.254/latest/meta-data/",  # cloud metadata
    "http://[::1]/", "http://[::ffff:127.0.0.1]/", "http://[fd00::1]/", "http://0.0.0.0/",
    "http://100.64.0.1/",                                              # carrier-grade NAT
    "file:///etc/passwd", "ftp://example.com/", "gopher://example.com/",
    "http://user:pass@93.184.216.34/", "http://93.184.216.34:22/", "http://93.184.216.34:6379/",
    "http:///nohost",
]


@pytest.mark.parametrize("url", BLOCKED)
def test_blocked_urls(url):
    with pytest.raises(UnsafeURLError):
        validate_url(url)


@pytest.mark.parametrize("url", ["http://93.184.216.34/", "https://93.184.216.34:443/x", "http://8.8.8.8:8080/"])
def test_public_ip_literals_allowed(url):
    parts, host, port, ip = validate_url(url)
    assert ip == host


def test_hostname_resolving_to_private_is_blocked(monkeypatch):
    monkeypatch.setattr(safe_http.socket, "getaddrinfo",
                        lambda *a, **k: [(2, 1, 6, "", ("10.1.2.3", 80)), (2, 1, 6, "", ("93.184.216.34", 80))])
    with pytest.raises(UnsafeURLError):  # ONE private address among public ones is enough to refuse
        validate_url("http://evil.example/")


def test_scraper_returns_empty_for_blocked_url():
    assert fetch_page_text("http://169.254.169.254/latest/meta-data/") == ""


class _Handler(BaseHTTPRequestHandler):
    seen_hosts: list = []

    def do_GET(self):
        _Handler.seen_hosts.append(self.headers.get("Host"))
        if self.path == "/ok":
            body = b"<html><body><p>hello public page</p></body></html>"
            self.send_response(200); self.send_header("Content-Type", "text/html")
        elif self.path == "/redir-internal":
            self.send_response(302); self.send_header("Location", "http://169.254.169.254/latest/meta-data/")
            body = b""
        elif self.path == "/redir-ok":
            self.send_response(302); self.send_header("Location", "/ok"); body = b""
        elif self.path == "/loop":
            self.send_response(302); self.send_header("Location", "/loop"); body = b""
        else:  # /big
            body = b"<html>" + b"x" * 500_000
            self.send_response(200); self.send_header("Content-Type", "text/html")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers(); self.wfile.write(body)

    def log_message(self, *a):
        pass


@pytest.fixture()
def local_site(monkeypatch):
    server = HTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    real = safe_http.resolve_public
    # pretend the test hostname is a public host that happens to live on loopback
    monkeypatch.setattr(safe_http, "resolve_public",
                        lambda host, p: ["127.0.0.1"] if host == "site.test" else real(host, p))
    monkeypatch.setattr(safe_http, "ALLOWED_PORTS", {80, 443, port})
    _Handler.seen_hosts.clear()
    yield f"http://site.test:{port}"
    server.shutdown()


def test_fetch_pins_ip_and_keeps_host_header(local_site):
    final, ctype, body = safe_get(local_site + "/ok")
    assert b"hello public page" in body and "html" in ctype
    assert _Handler.seen_hosts[-1].startswith("site.test:")  # Host header is the real name


def test_safe_redirect_followed(local_site):
    assert b"hello public page" in safe_get(local_site + "/redir-ok")[2]


def test_redirect_to_internal_address_blocked(local_site):
    with pytest.raises(UnsafeURLError):
        safe_get(local_site + "/redir-internal")
    assert fetch_page_text(local_site + "/redir-internal") == ""


def test_redirect_loop_stops(local_site):
    with pytest.raises(UnsafeURLError):
        safe_get(local_site + "/loop")


def test_response_size_is_capped(local_site):
    assert len(safe_get(local_site + "/big", max_bytes=10_000)[2]) <= 10_000
