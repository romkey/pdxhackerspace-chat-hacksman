import dataclasses
import os
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from chat_hacksman.config import Settings
from chat_hacksman.database import Database, PostgresDatabase, SqliteDatabase
from chat_hacksman.rag import RagService
from chat_hacksman.server import create_app

Handler = Callable[[httpx.Request], httpx.Response]
MakeClient = Callable[..., TestClient]


@pytest.fixture(autouse=True)
def slack_directory(monkeypatch: pytest.MonkeyPatch) -> None:
    """The Slack channel directory is unknown, so no test reads it from
    Qdrant by accident. A test that wants one sets RagService.slack_channels
    itself; tests/test_rag.py overrides this fixture to test the real one."""
    monkeypatch.setattr(RagService, "slack_channels", lambda self: None)


# A PostgreSQL database the tests may empty; without it, the PostgreSQL
# half of the database tests is skipped. CI and docker-compose.test.yaml set it.
TEST_DATABASE_URL = os.environ.get("TEST_DATABASE_URL", "").strip()


@pytest.fixture(params=["sqlite", "postgres"])
def database_settings(request: pytest.FixtureRequest, tmp_path: Path) -> Settings:
    """Settings for an empty database: a new SQLite file, or the test
    PostgreSQL database with every table dropped. Tests that use a
    database run once on each."""
    if request.param == "sqlite":
        return Settings(db_path=tmp_path / "chat_hacksman.db")
    if not TEST_DATABASE_URL:
        pytest.skip("TEST_DATABASE_URL isn't set")
    with PostgresDatabase(TEST_DATABASE_URL).connect() as conn:
        conn.execute("DROP SCHEMA public CASCADE")
        conn.execute("CREATE SCHEMA public")
    return Settings(db_path=tmp_path / "unused.db", database_url=TEST_DATABASE_URL)


@pytest.fixture
def database(database_settings: Settings) -> Database:
    """An empty database, SQLite or PostgreSQL, not yet migrated."""
    if database_settings.database_url:
        return PostgresDatabase(database_settings.database_url)
    return SqliteDatabase(database_settings.db_path)


@pytest.fixture
def make_client(database_settings: Settings) -> Iterator[MakeClient]:
    """Builds a TestClient for an app with its own database (SQLite or
    PostgreSQL; the clients a test makes share it); keyword arguments
    override Settings fields."""
    clients: list[TestClient] = []

    def make(**overrides: Any) -> TestClient:  # Any: Settings fields have mixed types.
        settings = dataclasses.replace(database_settings, **overrides)
        client = TestClient(create_app(settings))
        clients.append(client)
        return client

    yield make
    for client in clients:
        client.close()


@pytest.fixture
def mock_http(monkeypatch: pytest.MonkeyPatch) -> Callable[[Handler], None]:
    """Routes every httpx.AsyncClient the app creates to a handler function."""
    real_async_client = httpx.AsyncClient

    def install(handler: Handler) -> None:
        def factory(**kwargs: Any) -> httpx.AsyncClient:  # Any: httpx's own kwargs.
            kwargs.pop("transport", None)
            return real_async_client(transport=httpx.MockTransport(handler), **kwargs)

        monkeypatch.setattr(httpx, "AsyncClient", factory)

    return install
