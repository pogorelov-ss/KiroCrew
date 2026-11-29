"""The extraction pool's worker for ``knowledge.extraction_provider = "openai_compatible"``.

One ``POST <base>/chat/completions`` per prompt: no history, no process, nothing to
recycle. Where it may send is :mod:`kiro_crew.knowledge.extraction_endpoint`.

It never falls back to a harness. A refused or unconfigured endpoint, one that cannot
be reached, times out, refuses the key, does not know the model or fails on the server
raises :class:`KnowledgeEndpointUnavailable`, a harness refusal: the batch stops, so the
rest of it never calls the server, the ingest job ends ``failed`` with the reason and
nothing is stored or hashed, and a later add or Retry extracts the document in full. A
reply the server gave but that cannot be used (a 400 for one chunk, a malformed body) is
an ordinary failed item, as on every other worker.

The gateway's extraction pool passes :func:`endpoint_worker_factory` to ``LLMPool``; no
other pool does, so Research Lab never reaches this module.
"""

from __future__ import annotations

import asyncio
import json
import logging
import socket
import urllib.error
import urllib.request
from typing import Optional

from kiro_crew.knowledge import llm_pool as _pool
from kiro_crew.knowledge.extraction_endpoint import (
    EXTRACTION_MAX_TOKENS,
    EndpointRefused,
    EndpointSettings,
    audit_decision,
    current_response_format,
    resolve_settings,
    selected_provider,
)
from kiro_crew.local_endpoint_http import build_opener

logger = logging.getLogger("kiro_crew.knowledge.llm_pool")

#: Reply-length cap for a request sent with no reply schema (the source summary,
#: a few sentences); a schema-bound request uses ``EXTRACTION_MAX_TOKENS``.
UNSTRUCTURED_MAX_TOKENS = 1500
#: Far past any reply under that cap; a larger body is not a completion.
_MAX_RESPONSE_BYTES = 1024 * 1024
#: Statuses that mean the server cannot serve this pool at all, not this one chunk:
#: a refused key, an unknown model or route, a timeout, rate limiting, a server error.
_ENDPOINT_WIDE_STATUSES = frozenset({401, 403, 404, 408, 429})


class KnowledgeEndpointUnavailable(_pool.KnowledgeHarnessUnavailable):
    """The extraction server cannot take chunks, so nothing is extracted elsewhere.

    A subclass of the harness refusal so it takes that path: the batch stops, the
    ingest job ends ``failed`` with this text and nothing is stored or hashed.
    """

    code = "knowledge_extraction_endpoint_unavailable"

    def __init__(self, reason: str) -> None:
        # Skip the parent's LTS text: this is not a build refusal.
        RuntimeError.__init__(
            self,
            "Knowledge Library extraction is set to run on an OpenAI-compatible server "
            f"(knowledge.extraction_provider), and {reason}, so nothing was added and no "
            "text was sent anywhere else. Fix that, then add the document again (a "
            "watched-folder file: press Retry on the Knowledge page). Documents already "
            "in the library stay searchable.",
        )


async def endpoint_worker_factory() -> Optional[_pool.Worker]:
    """An :class:`EndpointWorker` when the config names a provider, else ``None``.

    Any non-empty ``knowledge.extraction_provider`` builds one, so a misspelled value
    is refused by the worker's start rather than read as the harness default.
    """
    config = await asyncio.to_thread(read_config)
    if config is None:
        # A torn or unreadable file: keep the choice the gateway last applied, so a
        # half-written config cannot move a chosen server's chunks onto the harness.
        return EndpointWorker() if _last_applied_provider() else None
    if not selected_provider(config):
        return None
    return EndpointWorker()


async def started_endpoint_worker() -> Optional[_pool.Worker]:
    """What the extraction pool asks first for every worker (``LLMPool(worker_factory=)``).

    A started :class:`EndpointWorker`, or ``None`` to keep the harness path. The start
    runs here, not in the pool, so a refused endpoint raises from the pool's
    ``_create_worker`` as a worker that failed to start does.
    """
    worker = await endpoint_worker_factory()
    if worker is not None:
        await worker.start()
    return worker


def read_config() -> Optional[dict]:
    """The raw merged config, or ``None`` when a file exists but cannot be read. BLOCKING.

    Unlike ``llm_pool._read_config``, which answers ``{}`` for a torn file and so reads
    it as "no provider", this tells the two apart.
    """
    from kiro_crew.config.loader import read_merged_config_files
    from kiro_crew.config.paths import config_dir

    home = config_dir()
    try:
        data = read_merged_config_files(
            home / "config.json", home / "config.local.json", strict=True
        )
    except Exception:
        return None
    return data if isinstance(data, dict) else {}


def _last_applied_provider() -> str:
    """``knowledge.extraction_provider`` as the config watcher last applied it, or ``""``."""
    from kiro_crew.config import live

    try:
        snapshot = live.snapshot()
    except Exception:
        return ""
    value = getattr(getattr(snapshot, "knowledge", None), "extraction_provider", "")
    return value if isinstance(value, str) else ""


def _post(
    opener: urllib.request.OpenerDirector,
    url: str,
    body: bytes,
    headers: dict[str, str],
    timeout: float,
) -> tuple[int, bytes]:
    """POST *body*; the status and up to the size cap of the reply. BLOCKING.

    A refused redirect arrives as an ``HTTPError`` carrying the 3xx status.
    """
    request = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with opener.open(request, timeout=timeout) as resp:
            return int(resp.status), resp.read(_MAX_RESPONSE_BYTES + 1)
    except urllib.error.HTTPError as exc:
        exc.close()
        return int(exc.code), b""


class EndpointWorker(_pool.Worker):
    """Stateless worker: one ``/chat/completions`` request per prompt.

    The settings are resolved again for every request (a config read and a vault read,
    off the loop), so a changed model, address or opt-in applies to the next chunk, and
    a provider switched away mid-batch refuses the chunk instead of reaching a harness.
    That refusal also reports the worker dead, so the pool's next ``acquire`` builds a
    worker for whatever the config now selects.
    """

    def __init__(self) -> None:
        self._alive = True
        self._opener: Optional[urllib.request.OpenerDirector] = None
        self._opener_url = ""
        self._warned_reasoning = False

    async def _settings(self) -> EndpointSettings:
        config = await asyncio.to_thread(read_config)
        try:
            if config is None:
                raise EndpointRefused("the config file could not be read")
            settings = await asyncio.to_thread(resolve_settings, config)
        except EndpointRefused as exc:
            if config is not None and not selected_provider(config):
                self._alive = False
            logger.warning("Extraction endpoint refused: %s", exc)
            await asyncio.to_thread(audit_decision, None, "denied", str(exc))
            raise KnowledgeEndpointUnavailable(str(exc)) from None
        await asyncio.to_thread(audit_decision, settings, "approved")
        if self._opener is None or self._opener_url != settings.base_url:
            self._opener = build_opener(settings.base_url)
            self._opener_url = settings.base_url
        return settings

    async def start(self) -> None:
        settings = await self._settings()
        logger.info(
            "LLMPool: extraction worker on the OpenAI-compatible server at %s (%s), model %s",
            settings.host,
            "loopback" if settings.loopback else "remote",
            settings.model,
        )

    def _body(self, settings: EndpointSettings, prompt: str) -> bytes:
        body: dict = {
            "model": settings.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
            "max_tokens": UNSTRUCTURED_MAX_TOKENS,
            "stream": False,
            # A reasoning preamble would spend the token budget before the JSON
            # starts; chat templates that support thinking read this flag.
            "chat_template_kwargs": {"enable_thinking": False},
        }
        response_format = current_response_format()
        if response_format is not None:
            body["response_format"] = response_format
            body["max_tokens"] = EXTRACTION_MAX_TOKENS
        return json.dumps(body).encode("utf-8")

    async def send_message(self, prompt: str, timeout: float = _pool.DEFAULT_TIMEOUT) -> str:
        """POST one request and return the reply text.

        The configured endpoint timeout replaces *timeout*: callers size theirs for a
        harness session, and a local server answering several workers is slower.
        """
        settings = await self._settings()
        assert self._opener is not None
        headers = {"Content-Type": "application/json"}
        if settings.api_key:
            headers["Authorization"] = f"Bearer {settings.api_key}"
        limit = float(settings.timeout_secs)
        try:
            status, raw = await asyncio.wait_for(
                asyncio.to_thread(
                    _post,
                    self._opener,
                    settings.chat_url,
                    self._body(settings, prompt),
                    headers,
                    limit,
                ),
                timeout=limit + 5.0,
            )
        except (asyncio.TimeoutError, TimeoutError, socket.timeout):
            raise KnowledgeEndpointUnavailable(
                f"the server at {settings.host} did not answer within {settings.timeout_secs}s"
            ) from None
        except (urllib.error.URLError, ConnectionError, OSError) as exc:
            if isinstance(getattr(exc, "reason", None), TimeoutError):
                raise KnowledgeEndpointUnavailable(
                    f"the server at {settings.host} did not answer within "
                    f"{settings.timeout_secs}s"
                ) from None
            # The class only: the message can carry the address.
            logger.warning(
                "Extraction endpoint at %s unreachable: %s", settings.host, type(exc).__name__
            )
            raise KnowledgeEndpointUnavailable(
                f"the server at {settings.host} could not be reached"
            ) from None
        if 300 <= status < 400:
            raise KnowledgeEndpointUnavailable(
                f"the server at {settings.host} answered with a redirect, which is refused"
            )
        if status in _ENDPOINT_WIDE_STATUSES or status >= 500:
            raise KnowledgeEndpointUnavailable(
                f"the server at {settings.host} answered HTTP {status} for model {settings.model}"
            )
        if status != 200:
            raise RuntimeError(f"extraction server answered HTTP {status}")
        return self._reply_text(settings, raw)

    def _reply_text(self, settings: EndpointSettings, raw: bytes) -> str:
        if len(raw) > _MAX_RESPONSE_BYTES:
            raise RuntimeError("extraction server reply exceeds the size cap")
        try:
            data = json.loads(raw)
            choice = data["choices"][0]
            message = choice["message"]
            if not isinstance(choice, dict) or not isinstance(message, dict):
                raise TypeError("choice or message is not an object")
        except (ValueError, KeyError, IndexError, TypeError):
            raise RuntimeError("extraction server returned a malformed reply") from None
        if message.get("reasoning_content") and not self._warned_reasoning:
            # Only ``content`` is read, but the model spent tokens thinking: its
            # template ignored enable_thinking.
            self._warned_reasoning = True
            logger.warning(
                "Extraction endpoint: model %s returned reasoning text despite "
                "enable_thinking=false",
                settings.model,
            )
        if choice.get("finish_reason") == "length":
            # Half a JSON object: failing here keeps a repair pass from storing it
            # as a partial extraction.
            raise RuntimeError("extraction server cut the reply off at the output cap")
        content = message.get("content")
        return content if isinstance(content, str) else ""

    async def shutdown(self) -> None:
        self._alive = False
        self._opener = None

    def is_alive(self) -> bool:
        return self._alive

    async def reset_conversation(self) -> None:
        # No transcript: every request carries one message.
        self.calls_since_reset = 0
