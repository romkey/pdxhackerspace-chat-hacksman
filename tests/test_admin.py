"""Admins and members: who sees which history and feedback, and the settings."""

import asyncio
import json
import sqlite3
from collections.abc import AsyncIterator, Callable, MutableMapping
from datetime import UTC, datetime, timedelta
from pathlib import Path

# Any: request bodies are JSON; ASGI messages are dicts.
from typing import Any, cast

import pytest
from fastapi.testclient import TestClient

from chat_hacksman.auth import groups_from_claims
from chat_hacksman.config import Settings
from chat_hacksman.database import SqliteDatabase
from chat_hacksman.llm import LlmResult, LlmService, StreamState
from chat_hacksman.models import AppSettings
from chat_hacksman.server import INTERRUPTED_NOTE, create_app
from chat_hacksman.storage import Storage
from tests.conftest import Handler, MakeClient
from tests.test_api import fake_retrieve, llm_result
from tests.test_auth import CLIENT_ID, ISSUER, PASSWORD, FakeProvider, _start_sso

MockHttp = Callable[[Handler], None]

SSO = {"oidc_issuer": ISSUER, "oidc_client_id": CLIENT_ID, "oidc_admin_group": "chat-admins"}


def _login(client: TestClient, provider: FakeProvider, username: str, groups: list[str]) -> None:
    provider.claims["preferred_username"] = username
    provider.claims["groups"] = groups
    state = _start_sso(client, provider)
    response = client.get(f"/auth/oidc/callback?state={state}&code=abc", follow_redirects=False)
    assert response.status_code == 303


@pytest.fixture
def answers(monkeypatch: pytest.MonkeyPatch) -> None:
    """Retrieval finds a source and the model answers from it."""
    fake_retrieve(monkeypatch)

    async def chat(self: LlmService, **kwargs: Any) -> LlmResult:  # Any: chat's keywords.
        return llm_result()

    monkeypatch.setattr(LlmService, "chat", chat)


def test_groups_from_claims() -> None:
    assert groups_from_claims({"groups": ["a", " b ", "", 3]}, "groups") == {"a", "b"}
    assert groups_from_claims({"roles": "admins"}, "roles") == {"admins"}
    assert groups_from_claims({"groups": {"a": 1}}, "groups") == frozenset()
    assert groups_from_claims({}, "groups") == frozenset()


def test_admin_group_member_is_an_admin_and_others_are_not(
    make_client: MakeClient, mock_http: MockHttp
) -> None:
    provider = FakeProvider()
    mock_http(provider.handler)
    with make_client(**SSO) as alice, make_client(**SSO) as bob:
        _login(alice, provider, "alice", ["members", "chat-admins"])
        _login(bob, provider, "bob", ["members"])
        assert alice.get("/api/whoami").json() == {
            "login_required": True,
            "username": "alice",
            "is_admin": True,
            "admin_dropped": False,
        }
        assert bob.get("/api/whoami").json()["is_admin"] is False

        for method, path in [
            ("GET", "/api/settings"),
            ("PUT", "/api/settings"),
            ("GET", "/api/models"),
            ("GET", "/api/rag/collections"),
            ("GET", "/api/users"),
            ("DELETE", "/api/timings"),
            ("GET", "/api/reports/unanswered"),
            ("GET", "/api/reports/negative-feedback"),
            ("DELETE", "/api/history?all=true"),
        ]:
            assert bob.request(method, path, json={}).status_code == 403, path
        assert alice.get("/api/settings").status_code == 200
        assert alice.get("/api/users").status_code == 200


def test_no_admin_group_means_no_sso_admins(make_client: MakeClient, mock_http: MockHttp) -> None:
    provider = FakeProvider()
    mock_http(provider.handler)
    with make_client(oidc_issuer=ISSUER, oidc_client_id=CLIENT_ID) as client:
        _login(client, provider, "alice", ["chat-admins"])
        assert client.get("/api/whoami").json()["is_admin"] is False


def test_groups_claim_setting(make_client: MakeClient, mock_http: MockHttp) -> None:
    provider = FakeProvider()
    mock_http(provider.handler)
    with make_client(**SSO, oidc_groups_claim="roles") as client:
        provider.claims["roles"] = ["chat-admins"]
        _login(client, provider, "alice", [])
        assert client.get("/api/whoami").json()["is_admin"] is True


def test_local_login_is_an_admin(make_client: MakeClient) -> None:
    with make_client(local_login_username="op", local_login_password=PASSWORD) as client:
        client.post("/login", data={"username": "op", "password": PASSWORD})
        assert client.get("/api/whoami").json()["is_admin"] is True
        assert client.get("/api/settings").status_code == 200


def test_admin_can_drop_privileges_until_logging_out(
    make_client: MakeClient, mock_http: MockHttp
) -> None:
    provider = FakeProvider()
    mock_http(provider.handler)
    with make_client(**SSO) as alice, make_client(**SSO) as bob, make_client(**SSO) as carol:
        _login(alice, provider, "alice", ["chat-admins"])
        _login(bob, provider, "bob", [])
        _login(carol, provider, "carol", ["chat-admins"])
        # A member has nothing to drop.
        assert bob.post("/api/admin/drop").status_code == 403

        dropped = alice.post("/api/admin/drop")
        assert dropped.status_code == 200
        assert dropped.json()["is_admin"] is False
        assert dropped.json()["admin_dropped"] is True
        who = alice.get("/api/whoami").json()
        assert (who["is_admin"], who["admin_dropped"]) == (False, True)
        assert alice.get("/api/settings").status_code == 403
        assert alice.get("/api/users").status_code == 403
        assert alice.get("/api/history?user=bob").status_code == 403
        # Dropped once is dropped for the session.
        assert alice.post("/api/admin/drop").status_code == 403

        # Only alice's session changed: carol is still an admin, and the
        # users list still shows alice as one.
        users = {user["username"]: user for user in carol.get("/api/users").json()}
        assert users["alice"]["is_admin"] is True

        alice.post("/logout")
        _login(alice, provider, "alice", ["chat-admins"])
        who = alice.get("/api/whoami").json()
        assert (who["is_admin"], who["admin_dropped"]) == (True, False)
        assert alice.get("/api/settings").status_code == 200


def test_without_login_there_is_no_admin_to_drop(make_client: MakeClient) -> None:
    with make_client() as client:
        assert client.post("/api/admin/drop").status_code == 409
        assert client.get("/api/whoami").json()["is_admin"] is True


@pytest.mark.usefixtures("answers")
def test_members_see_only_their_own_history_and_feedback(
    make_client: MakeClient, mock_http: MockHttp
) -> None:
    provider = FakeProvider()
    mock_http(provider.handler)
    with make_client(**SSO) as alice, make_client(**SSO) as bob, make_client(**SSO) as carol:
        _login(alice, provider, "alice", ["chat-admins"])
        _login(bob, provider, "bob", [])
        _login(carol, provider, "carol", [])
        alice_chat = alice.post("/api/chat", json={"question": "alice asks"}).json()
        bob_chat = bob.post("/api/chat", json={"question": "bob asks"}).json()
        carol.post("/api/chat", json={"question": "carol asks"})

        assert [row["question"] for row in bob.get("/api/history").json()] == ["bob asks"]
        assert bob.get("/api/history").json()[0]["username"] == "bob"
        # A member can't ask for someone else's.
        assert bob.get("/api/history?user=alice").status_code == 403
        assert bob.get("/api/history?user=bob").status_code == 200
        everyone = alice.get("/api/history").json()
        assert [row["username"] for row in everyone] == ["carol", "bob", "alice"]
        just_bob = alice.get("/api/history?user=bob").json()
        assert [row["question"] for row in just_bob] == ["bob asks"]

        # Feedback: on your own chat, yes; on someone else's, it doesn't exist.
        rated = {"rating": "down", "text": "wrong", "history_id": bob_chat["history_id"]}
        assert bob.post("/api/feedback", json=rated).status_code == 200
        others = {"rating": "up", "history_id": alice_chat["history_id"]}
        assert bob.post("/api/feedback", json=others).status_code == 404
        assert bob.post("/api/feedback", json={"rating": "up", "history_id": 9999}).status_code == (
            404
        )
        assert carol.post("/api/feedback", json={"rating": "up"}).status_code == 200
        assert [row["username"] for row in bob.get("/api/feedback").json()] == ["bob"]
        assert [row["username"] for row in alice.get("/api/feedback").json()] == ["carol", "bob"]
        assert alice.get("/api/feedback?user=carol").json()[0]["rating"] == "up"
        # Only your own grade can be changed; to anyone else it doesn't exist.
        carols = carol.get("/api/feedback").json()[0]["id"]
        assert bob.put(f"/api/feedback/{carols}", json={"rating": "down"}).status_code == 404
        assert carol.put(f"/api/feedback/{carols}", json={"rating": "up"}).status_code == 200
        # An admin can rate anyone's chat.
        assert alice.post("/api/feedback", json=rated).status_code == 200
        assert alice.put(f"/api/feedback/{carols}", json={"rating": "up"}).status_code == 200

        users = {user["username"]: user for user in alice.get("/api/users").json()}
        assert set(users) == {"alice", "bob", "carol"}
        assert users["alice"]["is_admin"] is True
        assert users["bob"]["chats"] == 1
        assert users["bob"]["feedback_down"] == 1
        assert users["carol"]["feedback_up"] == 1
        assert users["bob"]["last_login_at"] is not None

        # Clearing and deleting touch only your own chats...
        assert bob.delete("/api/history/latest").json() == {"deleted_rows": 1}
        assert bob.delete("/api/history").json() == {"deleted_rows": 0}
        assert len(alice.get("/api/history").json()) == 2
        assert carol.delete("/api/history").json() == {"deleted_rows": 1}
        assert [row["username"] for row in alice.get("/api/history").json()] == ["alice"]
        # ...unless an admin asks for everyone's.
        carol.post("/api/chat", json={"question": "again"})
        assert alice.delete("/api/history?all=true").json() == {"deleted_rows": 2}


@pytest.mark.usefixtures("answers")
def test_history_and_feedback_survive_a_restart(
    make_client: MakeClient, mock_http: MockHttp
) -> None:
    provider = FakeProvider()
    mock_http(provider.handler)
    with make_client(**SSO) as first:
        _login(first, provider, "bob", [])
        chat = first.post("/api/chat", json={"question": "PPE?"}).json()
        first.post("/api/feedback", json={"rating": "up", "history_id": chat["history_id"]})
    with make_client(**SSO) as second:
        _login(second, provider, "bob", [])
        history = second.get("/api/history").json()
        feedback = second.get("/api/feedback").json()
    assert [(row["question"], row["username"]) for row in history] == [("PPE?", "bob")]
    assert [(row["history_id"], row["username"]) for row in feedback] == [
        (chat["history_id"], "bob")
    ]


def test_schema_4_database_gains_usernames(tmp_path: Path) -> None:
    db = tmp_path / "old.db"
    defaults = AppSettings(system_prompt="x")
    storage = Storage(SqliteDatabase(db), defaults)
    storage.append_history(
        provider="openai",
        model="m",
        system_prompt="x",
        question="old question",
        answer="old answer",
        rag_collections=[],
        rag_hits=0,
        config_snapshot={},
    )
    storage.create_login_session("hash", "bob", datetime.now(UTC) + timedelta(days=1))
    # Back to how version 4 left it.
    with sqlite3.connect(db) as conn:
        conn.execute("DROP INDEX chat_history_username")
        conn.execute("DROP INDEX chat_feedback_username")
        conn.execute("ALTER TABLE chat_history DROP COLUMN username")
        conn.execute("ALTER TABLE chat_feedback DROP COLUMN username")
        conn.execute("ALTER TABLE login_sessions DROP COLUMN is_admin")
        conn.execute("PRAGMA user_version = 4")
    conn.close()

    migrated = Storage(SqliteDatabase(db), defaults)
    [row] = migrated.get_history()
    assert row.question == "old question"
    assert row.username is None
    # Old sessions end, so everyone logs in again and gets their role.
    assert migrated.get_login_session("hash") is None
    assert migrated.get_history(username="bob") == []


@pytest.mark.parametrize(
    ("during_tools", "saved_answer"),
    [
        (False, "Wear glasses" + INTERRUPTED_NOTE),
        # The text before a tool call is dropped while the tool runs.
        (True, INTERRUPTED_NOTE.strip()),
    ],
)
def test_streamed_chat_is_saved_when_the_browser_disconnects(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, during_tools: bool, saved_answer: str
) -> None:
    fake_retrieve(monkeypatch)
    started = asyncio.Event()

    async def chat_stream(
        self: LlmService, *, state: StreamState, **kwargs: Any
    ) -> AsyncIterator[str]:  # Any: chat_stream's keywords.
        state.parts.append("Wear glasses")
        yield "Wear glasses"
        if during_tools:
            state.parts.clear()
        started.set()
        await asyncio.sleep(30)  # the browser leaves before this ends
        state.result = llm_result()

    monkeypatch.setattr(LlmService, "chat_stream", chat_stream)
    app = create_app(Settings(db_path=tmp_path / "chat_hacksman.db"))
    body = json.dumps({"question": "PPE?", "stream": True}).encode()
    sent: list[MutableMapping[str, Any]] = []

    async def run() -> None:
        requested = False

        async def receive() -> dict[str, Any]:
            nonlocal requested
            if not requested:
                requested = True
                return {"type": "http.request", "body": body, "more_body": False}
            await started.wait()
            return {"type": "http.disconnect"}

        async def send(message: MutableMapping[str, Any]) -> None:
            sent.append(message)

        scope = {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.3"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/api/chat",
            "raw_path": b"/api/chat",
            "query_string": b"",
            "root_path": "",
            "headers": [(b"content-type", b"application/json"), (b"host", b"testserver")],
            "client": ("127.0.0.1", 1234),
            "server": ("testserver", 80),
        }
        await asyncio.wait_for(app(scope, receive, send), timeout=10)

    asyncio.run(run())
    [row] = app.state.services.storage.get_history()
    assert row.question == "PPE?"
    assert row.answer == saved_answer


@pytest.mark.usefixtures("answers")
def test_without_login_deleting_your_history_keeps_named_chats(make_client: MakeClient) -> None:
    with make_client() as client:
        storage = cast(Storage, client.app.state.services.storage)  # type: ignore[attr-defined]
        for question in ("bob's first", "bob's second"):
            storage.append_history(
                provider="openai",
                model="m",
                system_prompt="x",
                question=question,
                answer="a",
                rag_collections=[],
                rag_hits=0,
                config_snapshot={},
                username="bob",
            )
        client.post("/api/chat", json={"question": "anonymous one"})
        client.post("/api/chat", json={"question": "anonymous two"})

        assert client.delete("/api/history/latest").json() == {"deleted_rows": 1}
        assert client.delete("/api/history").json() == {"deleted_rows": 1}
        remaining = client.get("/api/history").json()
        assert [row["question"] for row in remaining] == ["bob's second", "bob's first"]
        # Everyone's still goes, when asked for.
        assert client.delete("/api/history?all=true").json() == {"deleted_rows": 2}
