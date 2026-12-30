
"""SSRF-safe HTTP fetching.

Every URL (and every redirect hop) is validated: http(s) only, no credentials in the URL,
only web ports, and the hostname must resolve ONLY to public IP addresses (no loopback,
private, link-local/cloud-metadata, CGNAT, multicast or reserved ranges).

To prevent DNS-rebinding, the request is sent to the IP we validated (Host header and TLS
SNI/certificate check still use the real hostname) and redirects are followed manually.

A monotonic wall-clock deadline limits the total request time, including response streaming.
"""

import ipaddress
import logging
import socket
import time
from urllib.parse import urljoin, urlsplit

import httpx

from app.config import settings

log = logging.getLogger(__name__)

ALLOWED_PORTS = {80, 443, 8080, 8443}
MAX_REDIRECTS = 4
DEFAULT_HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; AIResearchAgent/1.0)",
    "Accept": "text/html,application/xhtml+xml;q=0.9,*/*;q=0.5",
}
_VERIFY: bool | str = True  # TLS verification (tests may point this at a local CA)
_EXTRA_BLOCKED_V6 = [
    ipaddress.ip_network(network)
    for network in (
        "64:ff9b::/96",      # Well-known NAT64
        "64:ff9b:1::/48",    # Local-use NAT64
        "2002::/16",         # 6to4
        "2001::/32",         # Teredo
    )
]


class UnsafeURLError(ValueError):
    """The URL (or a redirect target) points somewhere we refuse to connect to."""


def _check_ip(ip_str: str) -> None:
    ip = ipaddress.ip_address(ip_str.split("%")[0])

    if ip.version == 6 and ip.ipv4_mapped:
        ip = ip.ipv4_mapped

    if not ip.is_global or ip.is_multicast:
        raise UnsafeURLError(f"blocked non-public address {ip}")

    if ip.version == 6 and any(ip in network for network in _EXTRA_BLOCKED_V6):
        raise UnsafeURLError(f"blocked tunnelled address {ip}")


def resolve_public(host: str, port: int) -> list[str]:
    """Resolve host and require EVERY returned address to be public. IPv4 first."""
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise UnsafeURLError(f"cannot resolve {host}") from exc

    ips = []

    for info in infos:
        _check_ip(info[4][0])
        ips.append(info[4][0])

    if not ips:
        raise UnsafeURLError(f"{host} has no addresses")

    return sorted(set(ips), key=lambda ip: (":" in ip, ip))


def validate_url(url: str):
    """Return (parts, host, port, pinned_ip) or raise UnsafeURLError."""
    parts = urlsplit(url)

    if parts.scheme not in ("http", "https"):
        raise UnsafeURLError("only http/https URLs are allowed")

    host = parts.hostname

    if not host:
        raise UnsafeURLError("URL has no host")

    if parts.username or parts.password:
        raise UnsafeURLError("credentials in URL are not allowed")

    try:
        port = parts.port or (443 if parts.scheme == "https" else 80)
    except ValueError as exc:
        raise UnsafeURLError("invalid port") from exc

    if port not in ALLOWED_PORTS:
        raise UnsafeURLError(f"port {port} is not allowed")

    return parts, host, port, resolve_public(host, port)[0]


def _remaining_time(deadline: float) -> float:
    """Return remaining wall-clock time or raise when the deadline has passed."""
    remaining = deadline - time.monotonic()

    if remaining <= 0:
        raise httpx.TimeoutException("Total request deadline exceeded")

    return remaining


def safe_get(
    url: str,
    *,
    timeout: float = 15.0,
    max_bytes: int | None = None,
    headers: dict | None = None,
) -> tuple[str, str, bytes]:
    """GET a public URL with a total wall-clock deadline."""
    if timeout <= 0:
        raise httpx.TimeoutException("Total request deadline exceeded")

    max_bytes = max_bytes or settings.scraper_max_bytes
    deadline = time.monotonic() + timeout
    current = url

    for _ in range(MAX_REDIRECTS + 1):
        remaining = _remaining_time(deadline)
        parts, host, port, ip = validate_url(current)

        # DNS resolution can take time, so check the deadline again afterwards.
        remaining = _remaining_time(deadline)

        ip_host = f"[{ip}]" if ":" in ip else ip
        pinned = parts._replace(netloc=f"{ip_host}:{port}").geturl()

        default_port = 443 if parts.scheme == "https" else 80
        hdrs = {
            **DEFAULT_HEADERS,
            **(headers or {}),
            "Host": host if port == default_port else f"{host}:{port}",
        }

        ext = {"sni_hostname": host} if parts.scheme == "https" else {}

        # trust_env=False: ignore proxy env vars, which would bypass IP pinning.
        # The per-operation timeout is also capped by the remaining total time.
        with (
            httpx.Client(
                timeout=httpx.Timeout(remaining),
                follow_redirects=False,
                trust_env=False,
                verify=_VERIFY,
            ) as client,
            client.stream("GET", pinned, headers=hdrs, extensions=ext) as resp,
        ):
            _remaining_time(deadline)

            if resp.status_code in (301, 302, 303, 307, 308):
                location = resp.headers.get("location")

                if not location:
                    raise UnsafeURLError("redirect without Location header")

                current = urljoin(current, location)
                continue

            resp.raise_for_status()
            body = bytearray()

            for chunk in resp.iter_bytes():
                # Check immediately after each chunk. This prevents a slow
                # response from keeping the request alive indefinitely.
                _remaining_time(deadline)

                remaining_bytes = max_bytes - len(body)

                if remaining_bytes <= 0:
                    break

                body.extend(chunk[:remaining_bytes])

                if len(body) >= max_bytes:
                    break

            _remaining_time(deadline)

            return (
                current,
                resp.headers.get("content-type", ""),
                bytes(body),
            )

    raise UnsafeURLError("too many redirects")
