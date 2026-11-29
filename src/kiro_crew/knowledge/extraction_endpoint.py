"""Where Knowledge Library extraction may send document chunks when it runs on an
OpenAI-compatible server (``knowledge.extraction_provider = "openai_compatible"``).

**The address is the owner's, not the agent's.** ``config.json`` is writable by the
agent, so a base URL there would let a prompt-injected agent send every document to a
host it controls. The address and the optional API key are read from two fixed
dashboard-vault entries (:data:`VAULT_BASE_URL`, :data:`VAULT_API_KEY`), which the agent
can neither read nor write. Config carries only the provider choice, the model id, the
request timeout and the remote opt-in.

**Egress.** A loopback address (``localhost`` or a loopback literal) keeps the text on
this machine and ignores proxy environment variables. Any other host needs
``knowledge.extraction_endpoint_allow_remote`` AND ``https``. Redirects are refused
(:mod:`kiro_crew.local_endpoint_http`). An LTS build refuses the provider outright, so
``network.egress`` is never asked: no governance scope names this provider yet.
No error message carries the stored address: it is a vault value and may hold a pasted
credential.

This module imports nothing from the pool, so :mod:`kiro_crew.knowledge.extractor` can
read :data:`EXTRACTION_RESPONSE_FORMAT` and :func:`structured_reply` cheaply. The worker
is :mod:`kiro_crew.knowledge.llm_pool_endpoint`.
"""

from __future__ import annotations

import contextlib
import contextvars
import logging
import re
import urllib.parse
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any, Optional

from kiro_crew.config.memory_sections import (
    EXTRACTION_ENDPOINT_VAULT_API_KEY,
    EXTRACTION_ENDPOINT_VAULT_BASE_URL,
    EXTRACTION_PROVIDER_OPENAI_COMPATIBLE,
    extraction_endpoint_timeout,
)
from kiro_crew.local_endpoint_http import is_loopback_host

logger = logging.getLogger("kiro_crew.knowledge.llm_pool")

PROVIDER = EXTRACTION_PROVIDER_OPENAI_COMPATIBLE
VAULT_BASE_URL = EXTRACTION_ENDPOINT_VAULT_BASE_URL
VAULT_API_KEY = EXTRACTION_ENDPOINT_VAULT_API_KEY

_MODEL_MAX = 128
#: Hosted ids and self-hosted ones (``org/model:Q4_K_M``); the id travels in a JSON body.
_MODEL_RE = re.compile(r"[0-9A-Za-z][0-9A-Za-z._:/@+-]*")

#: SEL identity of an endpoint decision: background work, no user session.
_SEL_SESSION_KEY = "_bg"
_SEL_AGENT = "knowledge-extraction"
SEL_OPERATION = "knowledge.extraction_endpoint"


class EndpointRefused(Exception):
    """The configured endpoint may not receive chunks. The text is safe to show."""


@dataclass(frozen=True)
class EndpointSettings:
    """The validated endpoint for one request."""

    base_url: str
    model: str
    timeout_secs: int
    allow_remote: bool
    api_key: str = field(default="", repr=False)

    @property
    def chat_url(self) -> str:
        return self.base_url + "/chat/completions"

    @property
    def host(self) -> str:
        return urllib.parse.urlsplit(self.base_url).hostname or ""

    @property
    def loopback(self) -> bool:
        return is_loopback_host(self.host)


def _knowledge_section(config: dict) -> dict:
    raw = config.get("knowledge") if isinstance(config, dict) else None
    return raw if isinstance(raw, dict) else {}


def selected_provider(config: dict) -> str:
    """The stored ``knowledge.extraction_provider``, stripped; ``""`` is the harness.

    Read raw, as the pool reads its other keys, and never coerced: a misspelled value
    must refuse extraction rather than send the chunks to the harness.
    """
    value = _knowledge_section(config).get("extraction_provider")
    if value is None:
        return ""
    # A stored non-string is a choice this build cannot read: refuse it, never the harness.
    return value.strip() if isinstance(value, str) else NOT_A_STRING


#: What :func:`selected_provider` answers for a stored value that is not a string.
NOT_A_STRING = "<not a string>"


def model_name(value: object) -> str:
    """The model id *value* names, or ``""`` when it is unusable."""
    if not isinstance(value, str):
        return ""
    name = value.strip()
    if len(name) > _MODEL_MAX or not _MODEL_RE.fullmatch(name):
        return ""
    return name


def url_refusal(url: str, allow_remote: bool) -> str:
    """Why *url* may not receive chunks, or ``""`` when it may. Never echoes *url*."""
    try:
        parts = urllib.parse.urlsplit(url)
        host = parts.hostname or ""
        _ = parts.port  # raises ValueError on a malformed port
    except ValueError:
        return f"the stored {VAULT_BASE_URL} is not a valid URL"
    if parts.scheme not in ("http", "https") or not host:
        return f"the stored {VAULT_BASE_URL} must be an http:// or https:// URL with a host"
    if parts.username is not None or parts.password is not None:
        return f"the stored {VAULT_BASE_URL} must not carry credentials"
    if parts.query or parts.fragment:
        return f"the stored {VAULT_BASE_URL} must not carry a query or fragment"
    if is_loopback_host(host):
        return ""
    if not allow_remote:
        return (
            f"the stored {VAULT_BASE_URL} is not a loopback address; set "
            "knowledge.extraction_endpoint_allow_remote to send document text to another host"
        )
    if parts.scheme != "https":
        return f"the stored {VAULT_BASE_URL} must use https:// for a host that is not loopback"
    return ""


def _read_vault() -> tuple[str, str]:
    from kiro_crew.config.paths import config_dir
    from kiro_crew.secrets.vault import SecretVault

    try:
        found = SecretVault(config_dir()).get_many([VAULT_BASE_URL, VAULT_API_KEY])
    except Exception as exc:
        # The class only: a vault path or entry value does not belong in a log line.
        logger.warning("Extraction endpoint: the vault could not be read: %s", type(exc).__name__)
        raise EndpointRefused("the secrets vault could not be read") from None
    url, key = found.get(VAULT_BASE_URL), found.get(VAULT_API_KEY)
    return (
        url.reveal().strip() if url is not None else "",
        key.reveal().strip() if key is not None else "",
    )


def resolve_settings(config: dict) -> EndpointSettings:
    """The endpoint *config* and the vault describe, or raise :class:`EndpointRefused`.

    BLOCKING: reads the vault file. Call off the event loop.
    """
    from kiro_crew import edition

    provider = selected_provider(config)
    if provider != PROVIDER:
        raise EndpointRefused(
            f"knowledge.extraction_provider is {provider!r}, which is not a provider this "
            f"build knows; set it to {PROVIDER!r} or leave it empty"
            if provider
            else "knowledge.extraction_provider no longer selects the extraction server"
        )
    if edition.is_lts():
        # No governance scope names this provider yet, so an administrator could not
        # refuse it; it stays off in LTS until one does.
        raise EndpointRefused("an LTS build does not run extraction on a direct server")
    section = _knowledge_section(config)
    model = model_name(section.get("extraction_endpoint_model"))
    if not model:
        raise EndpointRefused("knowledge.extraction_endpoint_model is not set to a model id")
    raw_url, api_key = _read_vault()
    if not raw_url:
        raise EndpointRefused(f"no {VAULT_BASE_URL} is stored under Settings > Secrets")
    if "\r" in api_key or "\n" in api_key:
        raise EndpointRefused(f"the stored {VAULT_API_KEY} is not a single line")
    allow_remote = section.get("extraction_endpoint_allow_remote") is True
    base_url = raw_url.rstrip("/")
    refusal = url_refusal(base_url, allow_remote)
    if refusal:
        raise EndpointRefused(refusal)
    return EndpointSettings(
        base_url=base_url,
        model=model,
        timeout_secs=extraction_endpoint_timeout(section.get("extraction_endpoint_timeout_secs")),
        allow_remote=allow_remote,
        api_key=api_key,
    )


# ── audit ──

#: The last decision audited in this process, so a refusal every chunk re-checks, or an
#: allow every request re-confirms, reaches SEL once until it changes.
_LAST_DECISION: list[tuple[str, ...]] = []


def audit_decision(settings: Optional[EndpointSettings], outcome: str, error: str = "") -> None:
    """Write the SEL row for an endpoint decision when it differs from the last one.

    BLOCKING (SEL write); best-effort. Names the host, never the full address.
    """
    host = settings.host if settings is not None else ""
    key = (
        outcome,
        host,
        settings.model if settings is not None else "",
        str(settings.allow_remote) if settings is not None else "",
        error,
    )
    if _LAST_DECISION and _LAST_DECISION[0] == key:
        return
    _LAST_DECISION[:] = [key]
    metadata: dict[str, Any] = {}
    if settings is not None:
        metadata = {"loopback": settings.loopback, "allow_remote": settings.allow_remote}
    try:
        from kiro_crew.sel import sel

        sel().log_tool_invocation(
            session_key=_SEL_SESSION_KEY,
            agent=_SEL_AGENT,
            tool_name=SEL_OPERATION,
            outcome=outcome,
            resources=f"host={host} model={key[2]}" if settings is not None else "",
            error=error,
            metadata=metadata,
        )
    except Exception:
        logger.debug("Extraction endpoint: SEL audit failed", exc_info=True)


# ── the reply schema ──

_ENTITY_TYPES = ["person", "service", "api", "concept", "org", "technology"]
_RELATION_TYPES = ["owns", "uses", "works_on", "part_of", "calls", "depends_on"]
_CATEGORIES = [
    "design_doc",
    "runbook",
    "meeting_notes",
    "code_doc",
    "presentation",
    "report",
    "policy",
    "personal_notes",
    "external_reference",
]
EXTRACTION_MAX_ENTITIES = 15
EXTRACTION_MAX_RELATIONS = 10
EXTRACTION_MAX_NAME_CHARS = 80
EXTRACTION_MAX_DESCRIPTION_CHARS = 120
EXTRACTION_MAX_SUMMARY_CHARS = 600
EXTRACTION_MAX_TITLE_CHARS = 100

_NAME = {"type": "string", "maxLength": EXTRACTION_MAX_NAME_CHARS}
_DESCRIPTION = {"type": "string", "maxLength": EXTRACTION_MAX_DESCRIPTION_CHARS}

#: ``extractor.EXTRACTION_PROMPT``'s shape, plus caps the prompt does not state: an
#: uncapped local model enumerates entities until it runs out of tokens mid-JSON.
EXTRACTION_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "title": {"type": "string", "maxLength": EXTRACTION_MAX_TITLE_CHARS},
        "entities": {
            "type": "array",
            "maxItems": EXTRACTION_MAX_ENTITIES,
            "items": {
                "type": "object",
                "properties": {
                    "name": _NAME,
                    "type": {"type": "string", "enum": _ENTITY_TYPES},
                    "description": _DESCRIPTION,
                },
                "required": ["name", "type", "description"],
            },
        },
        "relations": {
            "type": "array",
            "maxItems": EXTRACTION_MAX_RELATIONS,
            "items": {
                "type": "object",
                "properties": {
                    "source": _NAME,
                    "target": _NAME,
                    "type": {"type": "string", "enum": _RELATION_TYPES},
                    "description": _DESCRIPTION,
                },
                "required": ["source", "target", "type", "description"],
            },
        },
        "category": {"type": "string", "enum": _CATEGORIES},
        "summary": {"type": "string", "maxLength": EXTRACTION_MAX_SUMMARY_CHARS},
    },
    "required": ["title", "entities", "relations", "category", "summary"],
}


def schema_reply_char_bound(schema: dict) -> int:
    """The longest compact JSON text *schema* allows, in characters.

    Every string must carry ``maxLength`` or ``enum`` and every array ``maxItems``:
    an unbounded field has no longest reply, so it raises ``ValueError`` instead of
    yielding a cap the model can outrun. Escapes are not counted.
    """
    kind = schema.get("type")
    if kind == "string":
        if "enum" in schema:
            return max(len(str(value)) for value in schema["enum"]) + 2
        if "maxLength" not in schema:
            raise ValueError("a string in the reply schema has no maxLength")
        return int(schema["maxLength"]) + 2
    if kind == "array":
        if "maxItems" not in schema:
            raise ValueError("an array in the reply schema has no maxItems")
        return 2 + int(schema["maxItems"]) * (schema_reply_char_bound(schema["items"]) + 1)
    if kind == "object":
        return 2 + sum(
            len(name) + 4 + schema_reply_char_bound(value)
            for name, value in schema["properties"].items()
        )
    raise ValueError(f"the reply schema has an unsupported type: {kind!r}")


#: Characters per token assumed when turning the schema's longest reply into a token
#: cap. English prose runs near 4 and JSON punctuation or non-Latin text near 2, so 2
#: keeps the cap above the longest reply the schema allows.
_MIN_CHARS_PER_TOKEN = 2
#: Reply-length cap for a schema-bound extraction request: the schema's longest
#: reply fits under it, so the cap never cuts a valid reply short.
EXTRACTION_MAX_TOKENS = schema_reply_char_bound(EXTRACTION_SCHEMA) // _MIN_CHARS_PER_TOKEN

EXTRACTION_RESPONSE_FORMAT: dict = {
    "type": "json_schema",
    "json_schema": {"name": "extraction", "schema": EXTRACTION_SCHEMA},
}

#: The ``response_format`` the endpoint worker sends with the prompts sent inside
#: :func:`structured_reply`. A context variable rather than a ``send`` argument, so the
#: pool, the harness workers and every stand-in keep their one signature; an asyncio
#: task copies it when ``send_batch`` creates the task.
_RESPONSE_FORMAT: contextvars.ContextVar[Optional[dict]] = contextvars.ContextVar(
    "knowledge_extraction_response_format", default=None
)


@contextlib.contextmanager
def structured_reply(response_format: dict) -> Iterator[None]:
    """Ask an endpoint worker for *response_format* on every prompt sent in the block.

    The harness workers read nothing from it.
    """
    token = _RESPONSE_FORMAT.set(response_format)
    try:
        yield
    finally:
        _RESPONSE_FORMAT.reset(token)


def current_response_format() -> Optional[dict]:
    return _RESPONSE_FORMAT.get()
