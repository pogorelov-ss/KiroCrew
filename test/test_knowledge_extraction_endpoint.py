"""The OpenAI-compatible extraction worker, its egress rules, and how the pool picks it.

The worker talks to a real aiohttp server bound to loopback inside the test, so the
request body, headers and failure handling are observed on the wire. The config and
the vault are stubbed at the two module seams the worker reads them through
(``llm_pool_endpoint.read_config`` and ``extraction_endpoint._read_vault``), except in the
tests that pin those reads themselves.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import socket
from collections.abc import AsyncIterator
from types import SimpleNamespace
from typing import Any

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from kiro_crew.config.memory_sections import (
    EXTRACTION_ENDPOINT_TIMEOUT_SECS_DEFAULT,
    EXTRACTION_ENDPOINT_TIMEOUT_SECS_MAX,
    EXTRACTION_ENDPOINT_TIMEOUT_SECS_MIN,
    KnowledgeConfig,
)
from kiro_crew.config.section_builders import _build_knowledge_config
from kiro_crew.knowledge import extraction_endpoint, llm_pool, llm_pool_endpoint
from kiro_crew.knowledge.extraction_endpoint import (
    EXTRACTION_MAX_DESCRIPTION_CHARS,
    EXTRACTION_MAX_ENTITIES,
    EXTRACTION_MAX_NAME_CHARS,
    EXTRACTION_MAX_RELATIONS,
    EXTRACTION_MAX_SUMMARY_CHARS,
    EXTRACTION_MAX_TITLE_CHARS,
    EXTRACTION_RESPONSE_FORMAT,
    EXTRACTION_SCHEMA,
    PROVIDER,
    VAULT_API_KEY,
    VAULT_BASE_URL,
    EndpointRefused,
    resolve_settings,
    schema_reply_char_bound,
    structured_reply,
    url_refusal,
)
from kiro_crew.knowledge.extractor import EntityExtractor
from kiro_crew.knowledge.llm_pool import LLMPool
from kiro_crew.knowledge.llm_pool_endpoint import (
    EXTRACTION_MAX_TOKENS,
    UNSTRUCTURED_MAX_TOKENS,
    EndpointWorker,
    KnowledgeEndpointUnavailable,
    endpoint_worker_factory,
    started_endpoint_worker,
)

pytestmark = [pytest.mark.timeout(60), pytest.mark.asyncio]

# Test-only model name: the worker sends whatever the config names.
_MODEL = "local-test-model"
_REPLY = {
    "title": "Payments service design",
    "entities": [{"name": "PayAPI", "type": "service", "description": "Takes payments"}],
    "relations": [],
    "category": "design_doc",
    "summary": "The payments design.",
}


class _FakeEndpoint:
    """A minimal /chat/completions server that records every request."""

    def __init__(self) -> None:
        self.bodies: list[dict] = []
        self.headers: list[dict] = []
        self.status = 200
        # Set: every request waits on it (a hung server); close() releases it.
        self.hold: asyncio.Event | None = None
        self.reply_message: dict = {"role": "assistant", "content": json.dumps(_REPLY)}
        self.finish_reason = "stop"
        self.redirect_to: str | None = None
        self.redirect_hits = 0
        self.server: TestServer | None = None

    async def _handle(self, request: web.Request) -> web.Response:
        self.bodies.append(await request.json())
        self.headers.append(dict(request.headers))
        if self.hold is not None:
            await self.hold.wait()
        if self.redirect_to is not None:
            return web.Response(status=307, headers={"Location": self.redirect_to})
        if self.status != 200:
            return web.Response(status=self.status, text="model exploded")
        return web.json_response(
            {
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": self.finish_reason,
                        "message": self.reply_message,
                    }
                ],
                "usage": {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18},
            }
        )

    async def _redirected(self, request: web.Request) -> web.Response:
        self.redirect_hits += 1
        return web.json_response({})

    async def start(self) -> str:
        app = web.Application()
        app.router.add_post("/v1/chat/completions", self._handle)
        app.router.add_post("/elsewhere", self._redirected)
        self.server = TestServer(app, host="127.0.0.1")
        await self.server.start_server()
        return f"http://127.0.0.1:{self.server.port}/v1"

    async def close(self) -> None:
        if self.hold is not None:
            self.hold.set()
        if self.server is not None:
            await self.server.close()


@contextlib.asynccontextmanager
async def _serving() -> AsyncIterator[tuple[_FakeEndpoint, str]]:
    ep = _FakeEndpoint()
    base = await ep.start()
    try:
        yield ep, base
    finally:
        await ep.close()


def _config(**knowledge: Any) -> dict:
    section: dict = {
        "extraction_provider": "openai_compatible",
        "extraction_endpoint_model": _MODEL,
    }
    section.update(knowledge)
    return {"knowledge": section}


class _Sel:
    def __init__(self) -> None:
        self.rows: list[dict] = []

    def log_tool_invocation(self, **row: Any) -> None:
        self.rows.append(row)


@pytest.fixture
def wired(monkeypatch: pytest.MonkeyPatch):
    """Point the worker at a config dict and a vault pair the test controls."""
    state: dict[str, Any] = {"config": _config(), "vault": ("", "")}
    sel = _Sel()
    monkeypatch.setattr(llm_pool, "_read_config", lambda: state["config"])
    monkeypatch.setattr(llm_pool_endpoint, "read_config", lambda: state["config"])
    monkeypatch.setattr(extraction_endpoint, "_read_vault", lambda: state["vault"])
    monkeypatch.setattr("kiro_crew.sel.sel", lambda: sel)
    monkeypatch.setattr(extraction_endpoint, "_LAST_DECISION", [])
    state["sel"] = sel
    return state


class TestWorkerWire:
    async def test_body_carries_model_schema_and_disables_thinking(self, wired):
        async with _serving() as (ep, base):
            wired["vault"] = (base, "")
            worker = EndpointWorker()
            await worker.start()
            with structured_reply(EXTRACTION_RESPONSE_FORMAT):
                reply = await worker.send_message("chunk one")
            assert json.loads(reply) == _REPLY
            body = ep.bodies[0]
            assert body["model"] == _MODEL
            assert body["messages"] == [{"role": "user", "content": "chunk one"}]
            assert body["chat_template_kwargs"] == {"enable_thinking": False}
            assert body["max_tokens"] == EXTRACTION_MAX_TOKENS
            assert body["stream"] is False
            assert body["response_format"] == EXTRACTION_RESPONSE_FORMAT
            assert "Authorization" not in ep.headers[0]

    async def test_no_schema_outside_structured_reply_and_no_history(self, wired):
        async with _serving() as (ep, base):
            wired["vault"] = (base, "")
            worker = EndpointWorker()
            await worker.send_message("summary prompt")
            await worker.send_message("second")
            assert "response_format" not in ep.bodies[0]
            assert ep.bodies[0]["max_tokens"] == UNSTRUCTURED_MAX_TOKENS
            assert ep.bodies[1]["messages"] == [{"role": "user", "content": "second"}]

    async def test_a_stored_key_is_sent_as_a_bearer_token(self, wired):
        async with _serving() as (ep, base):
            wired["vault"] = (base, "local-secret")
            await EndpointWorker().send_message("x")
            assert ep.headers[0]["Authorization"] == "Bearer local-secret"

    async def test_a_redirect_is_refused_and_the_chunk_is_not_resent(self, wired):
        async with _serving() as (ep, base):
            ep.redirect_to = base.removesuffix("/v1") + "/elsewhere"
            wired["vault"] = (base, "")
            with pytest.raises(KnowledgeEndpointUnavailable, match="redirect"):
                await EndpointWorker().send_message("x")
            assert ep.redirect_hits == 0

    @pytest.mark.parametrize("status", [401, 404, 429, 500, 503])
    async def test_an_endpoint_wide_status_is_a_harness_refusal(self, wired, status):
        async with _serving() as (ep, base):
            ep.status = status
            wired["vault"] = (base, "")
            with pytest.raises(KnowledgeEndpointUnavailable, match=f"HTTP {status}") as info:
                await EndpointWorker().send_message("x")
            assert isinstance(info.value, llm_pool.KnowledgeHarnessUnavailable)
            # The server's own text is not relayed.
            assert "exploded" not in str(info.value)

    async def test_a_per_chunk_status_is_an_ordinary_failure(self, wired):
        async with _serving() as (ep, base):
            ep.status = 400
            wired["vault"] = (base, "")
            with pytest.raises(RuntimeError) as info:
                await EndpointWorker().send_message("x")
            assert not isinstance(info.value, llm_pool.KnowledgeHarnessUnavailable)

    async def test_a_malformed_reply_is_an_ordinary_failure(self, wired):
        async with _serving() as (ep, base):
            ep.reply_message = "not an object"  # type: ignore[assignment]
            wired["vault"] = (base, "")
            with pytest.raises(RuntimeError, match="malformed") as info:
                await EndpointWorker().send_message("x")
            assert not isinstance(info.value, KnowledgeEndpointUnavailable)

    async def test_a_cut_off_reply_is_an_ordinary_failure(self, wired):
        async with _serving() as (ep, base):
            ep.finish_reason = "length"
            ep.reply_message = {"role": "assistant", "content": '{"title": "Half", "entities": ['}
            wired["vault"] = (base, "")
            with pytest.raises(RuntimeError, match="cut the reply off") as info:
                await EndpointWorker().send_message("x")
            assert not isinstance(info.value, KnowledgeEndpointUnavailable)

    async def test_only_content_is_returned_when_reasoning_leaks(self, wired):
        async with _serving() as (ep, base):
            ep.reply_message = {"role": "assistant", "content": "{}", "reasoning_content": "hm"}
            wired["vault"] = (base, "")
            assert await EndpointWorker().send_message("x") == "{}"

    async def test_an_unreachable_server_is_a_harness_refusal(self, wired):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        wired["vault"] = (f"http://127.0.0.1:{port}/v1", "")
        with pytest.raises(KnowledgeEndpointUnavailable, match="could not be reached") as info:
            await EndpointWorker().send_message("x")
        assert str(port) not in str(info.value)

    async def test_a_hung_server_costs_one_timeout(self, wired, monkeypatch):
        # The held server never answers, so any timeout expires; 1 s keeps the test short.
        monkeypatch.setattr(
            extraction_endpoint,
            "extraction_endpoint_timeout",
            lambda raw: 1,  # flake-ok: the held server never answers, so nothing races it
        )
        async with _serving() as (ep, base):
            ep.hold = asyncio.Event()
            wired["vault"] = (base, "")
            with pytest.raises(KnowledgeEndpointUnavailable, match="did not answer within 1s"):
                await EndpointWorker().send_message("x")


class TestOutputCap:
    def test_the_longest_reply_the_schema_allows_fits_under_the_cap(self):
        longest = {
            "title": "t" * EXTRACTION_MAX_TITLE_CHARS,
            "entities": [
                {
                    "name": "n" * EXTRACTION_MAX_NAME_CHARS,
                    "type": "technology",
                    "description": "d" * EXTRACTION_MAX_DESCRIPTION_CHARS,
                }
            ]
            * EXTRACTION_MAX_ENTITIES,
            "relations": [
                {
                    "source": "s" * EXTRACTION_MAX_NAME_CHARS,
                    "target": "t" * EXTRACTION_MAX_NAME_CHARS,
                    "type": "depends_on",
                    "description": "d" * EXTRACTION_MAX_DESCRIPTION_CHARS,
                }
            ]
            * EXTRACTION_MAX_RELATIONS,
            "category": "external_reference",
            "summary": "s" * EXTRACTION_MAX_SUMMARY_CHARS,
        }
        chars = len(json.dumps(longest, separators=(",", ":")))
        assert chars <= schema_reply_char_bound(EXTRACTION_SCHEMA)
        # Two characters per token is the dense case (JSON punctuation, non-Latin text).
        assert EXTRACTION_MAX_TOKENS * 2 >= chars
        assert EXTRACTION_MAX_TOKENS > UNSTRUCTURED_MAX_TOKENS

    @pytest.mark.parametrize(
        "schema",
        [
            {"type": "string"},
            {"type": "array", "items": {"type": "string", "maxLength": 3}},
            {"type": "object", "properties": {"name": {"type": "string"}}},
        ],
    )
    def test_an_unbounded_field_has_no_cap(self, schema):
        with pytest.raises(ValueError):
            schema_reply_char_bound(schema)


class TestEgressRules:
    @pytest.mark.parametrize(
        "url", ["http://localhost:13305/api/v1", "http://127.0.0.1:8080/v1", "http://[::1]:1/v1"]
    )
    def test_loopback_is_allowed_by_default(self, url):
        assert url_refusal(url, allow_remote=False) == ""

    def test_a_remote_host_needs_the_opt_in(self):
        assert "allow_remote" in url_refusal("https://gpu.example/v1", allow_remote=False)
        assert url_refusal("https://gpu.example/v1", allow_remote=True) == ""

    def test_a_remote_host_needs_https(self):
        assert "https" in url_refusal("http://10.0.0.5/v1", allow_remote=True)

    def test_a_name_that_only_resolves_to_loopback_is_remote(self):
        assert url_refusal("http://localhost.example/v1", allow_remote=False)

    @pytest.mark.parametrize(
        "url",
        [
            "ftp://127.0.0.1/v1",
            "http://user:pw@127.0.0.1/v1",
            "http://127.0.0.1/v1?k=secret",
            "http://127.0.0.1:99999/v1",
            "not a url",
        ],
    )
    def test_bad_urls_are_refused_without_echoing_them(self, url):
        reason = url_refusal(url, allow_remote=True)
        assert reason
        assert "secret" not in reason and "pw" not in reason


class TestSettings:
    def test_an_unknown_provider_refuses_rather_than_using_the_harness(self, wired):
        wired["vault"] = ("http://127.0.0.1:1/v1", "")
        with pytest.raises(EndpointRefused, match="not a provider"):
            resolve_settings(_config(extraction_provider="openai_compat"))

    def test_a_non_string_provider_refuses_rather_than_using_the_harness(self, wired):
        wired["vault"] = ("http://127.0.0.1:1/v1", "")
        with pytest.raises(EndpointRefused, match="not a provider"):
            resolve_settings(_config(extraction_provider=["openai_compatible"]))

    def test_lts_refuses_the_provider(self, wired, monkeypatch):
        monkeypatch.setattr("kiro_crew.edition.is_lts", lambda: True)
        wired["vault"] = ("http://127.0.0.1:1/v1", "")
        with pytest.raises(EndpointRefused, match="LTS"):
            resolve_settings(_config())

    @pytest.mark.parametrize("model", ["", "  ", "bad model", "x" * 200, 7])
    def test_a_missing_or_bad_model_refuses(self, wired, model):
        wired["vault"] = ("http://127.0.0.1:1/v1", "")
        with pytest.raises(EndpointRefused, match="extraction_endpoint_model"):
            resolve_settings(_config(extraction_endpoint_model=model))

    def test_no_stored_address_refuses_and_names_the_vault_entry(self, wired):
        with pytest.raises(EndpointRefused, match=VAULT_BASE_URL):
            resolve_settings(_config())

    def test_a_multi_line_key_refuses(self, wired):
        wired["vault"] = ("http://127.0.0.1:1/v1", "a\nb")
        with pytest.raises(EndpointRefused, match=VAULT_API_KEY):
            resolve_settings(_config())

    def test_timeout_and_opt_in_are_read_and_clamped(self, wired):
        wired["vault"] = ("http://127.0.0.1:1/v1/", "key-value")
        settings = resolve_settings(
            _config(
                # flake-ok: a stored value below the floor, read and clamped; nothing waits on it
                extraction_endpoint_timeout_secs=1,
                extraction_endpoint_allow_remote="yes",
            )
        )
        assert settings.timeout_secs == EXTRACTION_ENDPOINT_TIMEOUT_SECS_MIN
        assert settings.allow_remote is False
        assert settings.chat_url == "http://127.0.0.1:1/v1/chat/completions"
        assert "key-value" not in repr(settings)

    def test_the_address_is_read_from_the_vault(self, monkeypatch):
        from kiro_crew.config.paths import config_dir
        from kiro_crew.secrets.vault import SecretVault

        SecretVault(config_dir()).set_many_sync(
            {VAULT_BASE_URL: " http://127.0.0.1:9/v1 ", VAULT_API_KEY: "k"}
        )
        assert extraction_endpoint._read_vault() == ("http://127.0.0.1:9/v1", "k")

    def test_config_cannot_carry_the_address(self):
        """The DTO has no URL or key field: the agent-writable file cannot redirect."""
        names = set(KnowledgeConfig.__dataclass_fields__)
        endpoint = {n for n in names if n.startswith("extraction_endpoint")}
        assert endpoint == {
            "extraction_endpoint_model",
            "extraction_endpoint_timeout_secs",
            "extraction_endpoint_allow_remote",
        }

    def test_loader_defaults_and_values(self):
        default = _build_knowledge_config({})
        assert default.extraction_provider == ""
        assert default.extraction_endpoint_model == ""
        assert default.extraction_endpoint_timeout_secs == EXTRACTION_ENDPOINT_TIMEOUT_SECS_DEFAULT
        assert default.extraction_endpoint_allow_remote is False
        read = _build_knowledge_config(
            {
                "extraction_provider": " openai_compat ",
                "extraction_endpoint_model": " m ",
                "extraction_endpoint_timeout_secs": 10_000,
                "extraction_endpoint_allow_remote": True,
            }
        )
        # Kept as stored so the pool can refuse it, not coerced to the harness.
        assert read.extraction_provider == "openai_compat"
        assert read.extraction_endpoint_model == "m"
        assert read.extraction_endpoint_timeout_secs == EXTRACTION_ENDPOINT_TIMEOUT_SECS_MAX
        assert read.extraction_endpoint_allow_remote is True


class TestUnreadableConfig:
    def test_a_torn_file_reads_as_unreadable_not_empty(self):
        from kiro_crew.config.paths import config_dir

        path = config_dir() / "config.json"
        path.write_text('{"knowledge": {"extraction_provider": "openai_compat', encoding="utf-8")
        assert llm_pool_endpoint.read_config() is None
        path.write_text(json.dumps(_config()), encoding="utf-8")
        assert llm_pool_endpoint.read_config() == _config()

    async def test_a_torn_file_keeps_a_chosen_server_off_the_harness(self, wired, monkeypatch):
        wired["config"] = None
        monkeypatch.setattr(
            "kiro_crew.config.live.snapshot",
            lambda: SimpleNamespace(knowledge=SimpleNamespace(extraction_provider=PROVIDER)),
        )
        worker = await endpoint_worker_factory()
        assert isinstance(worker, EndpointWorker)
        with pytest.raises(KnowledgeEndpointUnavailable, match="config file could not be read"):
            await worker.start()

    async def test_a_torn_file_with_no_chosen_server_keeps_the_harness(self, wired, monkeypatch):
        wired["config"] = None
        monkeypatch.setattr("kiro_crew.config.live.snapshot", lambda: None)
        assert await endpoint_worker_factory() is None


class TestAudit:
    async def test_a_repeated_refusal_is_audited_once(self, wired):
        worker = EndpointWorker()
        for _ in range(3):
            with pytest.raises(KnowledgeEndpointUnavailable):
                await worker.send_message("x")
        rows = wired["sel"].rows
        assert [r["outcome"] for r in rows] == ["denied"]
        assert rows[0]["tool_name"] == extraction_endpoint.SEL_OPERATION
        assert VAULT_BASE_URL in rows[0]["error"]

    async def test_an_allow_is_audited_once_and_names_the_host_only(self, wired):
        async with _serving() as (ep, base):
            wired["vault"] = (base, "k")
            worker = EndpointWorker()
            await worker.send_message("a")
            await worker.send_message("b")
        rows = wired["sel"].rows
        assert [r["outcome"] for r in rows] == ["approved"]
        assert rows[0]["resources"] == f"host=127.0.0.1 model={_MODEL}"
        assert rows[0]["metadata"] == {"loopback": True, "allow_remote": False}


class _Harness(llm_pool.Worker):
    """A stand-in harness worker; building one in an endpoint test is the failure."""

    built = 0

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        type(self).built += 1

    async def start(self) -> None:
        return None

    async def send_message(self, prompt: str, timeout: float = 60.0) -> str:
        return json.dumps(_REPLY)

    async def shutdown(self) -> None:
        return None

    def is_alive(self) -> bool:
        return True

    async def reset_conversation(self) -> None:
        return None


@pytest.fixture
def harness(monkeypatch: pytest.MonkeyPatch):
    _Harness.built = 0
    monkeypatch.setattr(llm_pool, "AcpWorker", _Harness)
    monkeypatch.setattr(llm_pool, "_get_acp_backend", lambda **kw: "kiro")
    monkeypatch.setattr(llm_pool, "_get_sandbox_mode", lambda *a: "auto")
    monkeypatch.setattr(llm_pool, "_get_harness_sandbox", lambda *a: None)
    monkeypatch.setattr(
        llm_pool, "capabilities_for", lambda backend: SimpleNamespace(acp_client_spawnable=True)
    )
    monkeypatch.setattr(llm_pool, "harness_sandbox_mode", lambda *a: "auto")
    return _Harness


class TestPoolSelection:
    async def test_the_extraction_pool_builds_endpoint_workers(self, wired, harness):
        async with _serving() as (ep, base):
            wired["vault"] = (base, "")
            pool = LLMPool(pool_size=2, worker_factory=started_endpoint_worker)
            try:
                assert await pool.send("x")
                assert all(isinstance(w, EndpointWorker) for w in pool._workers)
            finally:
                await pool.shutdown()
        assert harness.built == 0

    async def test_a_stored_harness_pick_is_not_read_while_the_provider_is_set(
        self, wired, harness, monkeypatch
    ):
        def never(**kwargs):
            raise AssertionError("the harness pick was read for an endpoint worker")

        monkeypatch.setattr(llm_pool, "_get_acp_backend", never)
        async with _serving() as (ep, base):
            wired["vault"] = (base, "")
            pool = LLMPool(
                pool_size=1,
                worker_factory=started_endpoint_worker,
                backend_key="extraction_backend",
            )
            try:
                assert await pool.send("x")
                assert all(isinstance(w, EndpointWorker) for w in pool._workers)
            finally:
                await pool.shutdown()
        assert harness.built == 0

    async def test_an_empty_provider_keeps_the_harness(self, wired, harness):
        wired["config"] = {"knowledge": {}}
        assert await endpoint_worker_factory() is None
        pool = LLMPool(pool_size=1, worker_factory=started_endpoint_worker)
        try:
            await pool.send("x")
        finally:
            await pool.shutdown()
        assert harness.built == 1

    async def test_a_pool_without_the_factory_ignores_the_provider(self, wired, harness):
        pool = LLMPool(pool_size=1)
        try:
            await pool.send("x")
        finally:
            await pool.shutdown()
        assert harness.built == 1

    async def test_a_refused_endpoint_fails_the_start_without_a_harness(self, wired, harness):
        pool = LLMPool(pool_size=2, worker_factory=started_endpoint_worker)
        try:
            with pytest.raises(KnowledgeEndpointUnavailable):
                await pool.send("x")
        finally:
            await pool.shutdown()
        assert harness.built == 0

    async def test_a_provider_switched_away_refuses_and_reports_dead(self, wired, harness):
        async with _serving() as (ep, base):
            wired["vault"] = (base, "")
            worker = EndpointWorker()
            await worker.send_message("x")
            wired["config"] = {"knowledge": {}}
            with pytest.raises(KnowledgeEndpointUnavailable, match="no longer selects"):
                await worker.send_message("y")
            assert worker.is_alive() is False
            assert len(ep.bodies) == 1
        assert harness.built == 0


class TestBatchStopsOnEndpointFailure:
    async def test_a_failing_server_stops_the_batch_and_fails_the_ingest(self, wired, harness):
        async with _serving() as (ep, base):
            ep.status = 503
            wired["vault"] = (base, "")
            pool = LLMPool(pool_size=2, worker_factory=started_endpoint_worker)
            extractor = EntityExtractor(pool=pool)
            try:
                with pytest.raises(KnowledgeEndpointUnavailable):
                    await extractor.extract_batch([f"chunk {i}" for i in range(8)])
            finally:
                await pool.shutdown()
            # At most one request per worker; the queued chunks were never sent.
            assert len(ep.bodies) <= 2
        assert harness.built == 0

    async def test_an_unusable_reply_does_not_stop_the_batch(self, wired, harness):
        async with _serving() as (ep, base):
            ep.reply_message = {"role": "assistant", "content": "no json here"}
            wired["vault"] = (base, "")
            pool = LLMPool(pool_size=2, worker_factory=started_endpoint_worker)
            try:
                results = await EntityExtractor(pool=pool).extract_batch(["a", "b", "c"])
            finally:
                await pool.shutdown()
            assert len(ep.bodies) == 3
            assert all(r["entities"] == [] for r in results)

    async def test_the_schema_reaches_every_batch_item(self, wired, harness):
        async with _serving() as (ep, base):
            wired["vault"] = (base, "")
            pool = LLMPool(pool_size=2, worker_factory=started_endpoint_worker)
            try:
                results = await EntityExtractor(pool=pool).extract_batch(["a", "b", "c"])
            finally:
                await pool.shutdown()
            assert [r["title"] for r in results] == [_REPLY["title"]] * 3
            assert all(b["response_format"] == EXTRACTION_RESPONSE_FORMAT for b in ep.bodies)
