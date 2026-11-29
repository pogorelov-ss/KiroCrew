"""The HTTP rules every direct inference endpoint client shares.

Background workloads that call an inference server directly (memory embeddings
through Ollama, Knowledge Library extraction through an OpenAI-compatible server)
send the operator's private text. These helpers keep a request on the endpoint the
operator chose: redirects are refused, so a server cannot forward the body to a host
nobody approved, and a loopback URL ignores proxy environment variables, so text
bound for this machine never leaves it through a proxy.
"""

from __future__ import annotations

import ipaddress
import urllib.parse
import urllib.request
from http.client import HTTPMessage
from typing import IO, Any


def is_loopback_host(host: str) -> bool:
    """True for ``localhost`` and a loopback IP literal (``127.0.0.0/8``, ``::1``).

    Any other name is a resolver answer, so it is not trusted as loopback.
    """
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


class RefuseRedirects(urllib.request.HTTPRedirectHandler):
    """Turn every redirect into an error so a request never leaves the configured URL."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: IO[bytes],
        code: int,
        msg: str,
        headers: HTTPMessage,
        newurl: str,
    ) -> "urllib.request.Request | None":
        return None


def build_opener(url: str) -> urllib.request.OpenerDirector:
    """An opener for *url* that refuses redirects and, for loopback, ignores proxies."""
    handlers: list[Any] = [RefuseRedirects()]
    if is_loopback_host(urllib.parse.urlsplit(url).hostname or ""):
        # A proxy from the environment would carry loopback-bound text off the host.
        handlers.append(urllib.request.ProxyHandler({}))
    return urllib.request.build_opener(*handlers)
