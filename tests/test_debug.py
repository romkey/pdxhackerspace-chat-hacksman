"""Debug traces: what admins see of the RAG pipeline and EventManager."""

import asyncio
import json
import logging
from collections.abc import AsyncIterator, Callable

# Any: trace data and request bodies are JSON.
from typing import Any

import httpx
import pytest

from chat_hacksman import debug
from chat_hacksman.events import EventQuery, EventsError, EventsRequestError, EventsService
from chat_hacksman.llm import LlmError, LlmService, StreamState
from chat_hacksman.models import ContextChunk
from tests.conftest import Handler, MakeClient
from tests.test_admin import SSO, _login
from tests.test_api import fake_retrieve, llm_result
from tests.test_auth import FakeProvider
from tests.test_events import BASE, answer, occurrence, tool
from tests.test_rag import FakeClient, _hit, _install, _service

MockHttp = Callable[[Handler], None]


def _stages(entries: list[dict[str, Any]]) -> list[str]:
    return [entry["stage"] for entry in entries]


def _titles(entries: list[dict[str, Any]], stage: str) -> list[str]:
    return [entry["title"] for entry in entries if entry["stage"] == stage]


# --- The trace ------------------------------------------------------------------


def test_adding_without_a_trace_does_nothing() -> None:
    assert debug.current() is None
    assert not debug.enabled()
    debug.add("rag", "nobody is listening")
    trace = debug.DebugTrace()
    with debug.tracing(trace):
        assert debug.enabled()
        debug.add("rag", "kept", {"n": 1})
    debug.add("rag", "after")
    assert [(entry.stage, entry.title, entry.data) for entry in trace.result()] == [
        ("rag", "kept", {"n": 1})
    ]
    assert trace.entries[0].at_ms >= 0


def test_a_full_trace_counts_what_it_drops(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(debug, "MAX_ENTRIES", 2)
    trace = debug.DebugTrace()
    for number in range(5):
        trace.add("log", f"line {number}")
    entries = trace.result()
    assert [entry.title for entry in entries[:2]] == ["line 0", "line 1"]
    assert entries[-1].title.startswith("3 more entries were dropped")


def test_log_lines_go_to_the_active_trace_only() -> None:
    debug.install_log_handler()
    debug.install_log_handler()  # Twice is harmless.
    handlers = logging.getLogger("chat_hacksman").handlers
    assert sum(isinstance(handler, debug.TraceLogHandler) for handler in handlers) == 1
    log = logging.getLogger("chat_hacksman.example")
    trace = debug.DebugTrace()
    log.warning("before")
    with debug.tracing(trace):
        log.warning("Rerank refused status=%d", 400)
    log.warning("after")
    assert [entry.title for entry in trace.entries] == [
        "WARNING chat_hacksman.example: Rerank refused status=400"
    ]


def test_chunk_summary_shows_scores_and_the_start_of_the_text() -> None:
    chunk = ContextChunk(
        collection="hs_member",
        score=0.123456,
        rerank_score=2.5,
        text="x" * 700,
        metadata={"source": "wiki", "title": "Laser", "url": "", "heading_path": []},
    )
    summary = debug.chunk_summary(chunk)
    assert summary["score"] == 0.1235
    assert summary["rerank_score"] == 2.5
    assert summary["source"] == "wiki"
    # Empty fields are left out.
    assert "url" not in summary
    assert "heading_path" not in summary
    assert summary["text"].endswith("… (700 characters)")
    assert debug.preview(" short ") == "short"


# --- What the pipeline adds ---------------------------------------------------------


def test_retrieval_traces_every_hit_and_the_choice(monkeypatch: pytest.MonkeyPatch) -> None:
    service = _service()
    client = FakeClient(
        {
            "hs_member": [_hit("Badge in at the front door.", 0.03, source="wiki", title="Access")],
            "hs_catalog": [_hit("A book about lasers.", 0.02, source="library", title="Lasers")],
        }
    )
    _install(monkeypatch, service, client)
    trace = debug.DebugTrace()
    with debug.tracing(trace):
        chosen = asyncio.run(service.retrieve("how do I get in?"))
    entries = [entry.model_dump() for entry in trace.result()]
    rag = [entry for entry in entries if entry["stage"] == "rag"]
    assert rag[0]["data"]["query"] == "how do I get in?"
    assert rag[0]["data"]["collections"] == ["hs_member", "hs_catalog"]
    assert rag[1]["title"].startswith("hs_member: 1 hits")
    assert rag[1]["data"][0]["title"] == "Access"
    assert rag[2]["data"][0]["source"] == "library"
    assert _titles(entries, "rerank") == ["No reranker configured; using search order"]
    (select,) = [entry for entry in entries if entry["stage"] == "select"]
    assert len(select["data"]) == len(chosen) == 2
    assert select["data"][0]["number"] == 1
    assert {row["kind"] for row in select["data"]} == {"wiki", "library"}


def test_eventmanager_answers_are_traced_as_they_came(mock_http: MockHttp) -> None:
    mock_http(lambda request: answer(occurrence(status="cancelled")))
    trace = debug.DebugTrace()
    with debug.tracing(trace):
        asyncio.run(EventsService(base_url=BASE).find(EventQuery(query="laser")))
    (entry,) = trace.result()
    assert entry.stage == "events"
    assert entry.title == "EventManager answered HTTP 200 with 1 occurrences"
    assert entry.data["params"] == {"direction": "upcoming", "limit": "5", "q": "laser"}
    # The occurrence as EventManager sent it, status and all.
    assert entry.data["response"]["occurrences"][0]["status"] == "cancelled"


def test_eventmanager_refusals_and_failures_are_traced(mock_http: MockHttp) -> None:
    mock_http(lambda request: httpx.Response(400, text="bad date"))
    trace = debug.DebugTrace()
    with debug.tracing(trace), pytest.raises(EventsRequestError):
        asyncio.run(EventsService(base_url=BASE).find(EventQuery()))
    assert trace.entries[0].title == "EventManager answered HTTP 400"
    assert trace.entries[0].data["response"] == "bad date"

    def unreachable(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    mock_http(unreachable)
    trace = debug.DebugTrace()
    with debug.tracing(trace), pytest.raises(EventsError, match="ConnectError"):
        asyncio.run(EventsService(base_url=BASE).find(EventQuery()))
    assert trace.entries[0].title == "EventManager request failed: ConnectError"


def test_tool_calls_trace_the_arguments_and_what_the_model_got(mock_http: MockHttp) -> None:
    mock_http(lambda request: answer(occurrence()))
    trace = debug.DebugTrace()
    with debug.tracing(trace):
        asyncio.run(tool().run("find_events", '{"query": "laser"}', 3))
    entries = trace.result()
    assert _stages([entry.model_dump() for entry in entries]) == ["tool", "events", "tool"]
    assert entries[0].data == {"arguments": '{"query": "laser"}'}
    assert entries[2].title == "find_events gave the model 1 sources, numbered from 3"
    assert '<source id="3"' in entries[2].data["text"]


# --- The API -------------------------------------------------------------------------


def _answer_fake(monkeypatch: pytest.MonkeyPatch) -> None:
    async def chat_stream(
        self: LlmService, *, state: StreamState, **kwargs: Any
    ) -> AsyncIterator[str]:  # Any: chat_stream's keywords.
        logging.getLogger("chat_hacksman.llm").info("model answering")
        state.parts.append("Wear glasses [1].")
        yield "Wear glasses [1]."

    monkeypatch.setattr(LlmService, "chat_stream", chat_stream)


def test_an_admin_asking_for_debug_gets_the_trace(
    make_client: MakeClient, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    # The trace has the lines the server logs at LOG_LEVEL: INFO here.
    caplog.set_level(logging.INFO, logger="chat_hacksman")
    fake_retrieve(monkeypatch)
    _answer_fake(monkeypatch)
    with make_client() as client:
        response = client.post(
            "/api/chat", json={"question": "PPE?", "stream": True, "debug": True}
        )
        plain = client.post("/api/chat", json={"question": "PPE?", "stream": True})
    done = json.loads(response.text.splitlines()[-1])
    stages = _stages(done["debug"])
    assert stages[0] == "rewrite"
    assert {"rewrite", "slack", "context", "log"} <= set(stages)
    (context,) = [entry for entry in done["debug"] if entry["stage"] == "context"]
    assert context["data"][0]["text"] == "Safety glasses are required."
    # Log lines written while answering, including the model's, are in it.
    assert any("model answering" in title for title in _titles(done["debug"], "log"))
    assert json.loads(plain.text.splitlines()[-1])["debug"] is None


def test_debug_comes_with_a_failed_chat(
    make_client: MakeClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_retrieve(monkeypatch)

    async def chat_stream(
        self: LlmService, *, state: StreamState, **kwargs: Any
    ) -> AsyncIterator[str]:  # Any: chat_stream's keywords.
        raise LlmError("model down")
        yield ""

    monkeypatch.setattr(LlmService, "chat_stream", chat_stream)

    async def chat(self: LlmService, **kwargs: Any) -> Any:  # Any: chat's keywords.
        raise LlmError("model down")

    monkeypatch.setattr(LlmService, "chat", chat)
    with make_client() as client:
        streamed = client.post(
            "/api/chat", json={"question": "PPE?", "stream": True, "debug": True}
        )
        whole = client.post("/api/chat", json={"question": "PPE?", "debug": True})
    (error,) = [json.loads(line) for line in streamed.text.splitlines()]
    assert error["type"] == "error"
    assert "context" in _stages(error["debug"])
    assert whole.status_code == 502
    assert "context" in _stages(whole.json()["debug"])


def test_prefetched_and_fallback_events_are_traced(
    make_client: MakeClient, monkeypatch: pytest.MonkeyPatch, mock_http: MockHttp
) -> None:
    fake_retrieve(monkeypatch)
    _answer_fake(monkeypatch)
    mock_http(lambda request: answer(occurrence()))
    with make_client(events_api_url=BASE, events_mode="prefetch") as client:
        response = client.post(
            "/api/chat", json={"question": "what's on?", "stream": True, "debug": True}
        )
    done = json.loads(response.text.splitlines()[-1])
    events = _titles(done["debug"], "events")
    assert "EventManager answered HTTP 200 with 1 occurrences" in events
    assert "EVENTS_MODE=prefetch: added 1 occurrences to the sources" in events

    with make_client() as client:
        response = client.post(
            "/api/chat", json={"question": "upcoming events", "stream": True, "debug": True}
        )
    done = json.loads(response.text.splitlines()[-1])
    (fallback,) = _titles(done["debug"], "events")
    assert fallback.startswith("EventManager isn't configured; added 0 entries")


def test_members_get_no_trace(
    make_client: MakeClient, monkeypatch: pytest.MonkeyPatch, mock_http: MockHttp
) -> None:
    fake_retrieve(monkeypatch)

    async def chat(self: LlmService, **kwargs: Any) -> Any:  # Any: chat's keywords.
        return llm_result()

    monkeypatch.setattr(LlmService, "chat", chat)
    provider = FakeProvider()
    mock_http(provider.handler)
    with make_client(**SSO) as alice, make_client(**SSO) as bob:
        _login(alice, provider, "alice", ["chat-admins"])
        _login(bob, provider, "bob", [])
        assert alice.post("/api/chat", json={"question": "q", "debug": True}).json()["debug"]
        assert bob.post("/api/chat", json={"question": "q", "debug": True}).json()["debug"] is None
