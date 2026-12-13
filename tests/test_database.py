"""The two databases, DATABASE_URL, and the migrations run at startup."""

import logging
import threading
from pathlib import Path

import pytest

from chat_hacksman.config import ConfigError, Settings
from chat_hacksman.database import (
    Database,
    PostgresDatabase,
    SqliteDatabase,
    _postgres_sql,
    open_database,
)
from chat_hacksman.migrations import SCHEMA_VERSION, SchemaTooNewError, migrate
from chat_hacksman.models import AppSettings
from chat_hacksman.storage import Storage

URL = "postgresql://bot:s3cret@db.example:6543/chat"


def _append(storage: Storage, *, system_prompt: str = "p", question: str = "q") -> int:
    return storage.append_history(
        provider="openai",
        model="m",
        system_prompt=system_prompt,
        question=question,
        answer="a",
        rag_collections=[],
        rag_hits=0,
        config_snapshot={},
    )


def _version(database: Database) -> int:
    with database.connect() as conn:
        if database.dialect == "sqlite":
            row = conn.execute("PRAGMA user_version").fetchone()
            return int(row["user_version"]) if row else 0
        row = conn.execute("SELECT version FROM schema_version").fetchone()
        return int(row["version"]) if row else 0


def _set_version(database: Database, version: int) -> None:
    with database.connect() as conn:
        if database.dialect == "sqlite":
            conn.execute(f"PRAGMA user_version = {version:d}")
        else:
            conn.execute("UPDATE schema_version SET version = ?", (version,))


def test_database_url_picks_postgres() -> None:
    settings = Settings.from_env({"DATABASE_URL": URL})
    assert settings.database_url == URL
    database = open_database(db_path=settings.db_path, database_url=settings.database_url)
    assert isinstance(database, PostgresDatabase)
    assert database.describe() == "PostgreSQL database chat on db.example:6543"


def test_without_database_url_it_is_sqlite(tmp_path: Path) -> None:
    settings = Settings.from_env({"CHAT_HACKSMAN_DB_PATH": str(tmp_path / "x" / "chat.db")})
    assert settings.database_url is None
    database = open_database(db_path=settings.db_path, database_url=settings.database_url)
    assert isinstance(database, SqliteDatabase)
    assert database.describe() == f"SQLite at {(tmp_path / 'x' / 'chat.db').resolve()}"


def test_database_url_must_be_postgres_and_is_never_shown() -> None:
    with pytest.raises(ConfigError, match="postgresql://") as raised:
        Settings.from_env({"DATABASE_URL": "mysql://bot:s3cret@db/chat"})
    assert "s3cret" not in str(raised.value)
    assert "s3cret" not in repr(Settings.from_env({"DATABASE_URL": URL}))


def test_sql_for_both_databases_has_no_percent() -> None:
    assert _postgres_sql("SELECT a FROM t WHERE b = ? AND c = ?") == (
        "SELECT a FROM t WHERE b = %s AND c = %s"
    )
    with pytest.raises(ValueError, match="%"):
        _postgres_sql("SELECT a FROM t WHERE b LIKE 'x%'")


def test_a_new_database_is_migrated_once(
    database: Database, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger="chat_hacksman.migrations")
    storage = Storage(database, AppSettings(system_prompt="x"))
    _append(storage)
    assert _version(database) == SCHEMA_VERSION
    assert f"from version 0 to {SCHEMA_VERSION}" in caplog.text

    caplog.clear()
    again = Storage(database, AppSettings(system_prompt="x"))
    assert len(again.get_history()) == 1
    assert f"schema version {SCHEMA_VERSION}" in caplog.text
    assert "migrated" not in caplog.text


def test_a_newer_schema_is_refused(database: Database) -> None:
    migrate(database)
    _set_version(database, SCHEMA_VERSION + 1)
    with pytest.raises(SchemaTooNewError, match="run a newer release"):
        migrate(database)
    assert _version(database) == SCHEMA_VERSION + 1


def test_long_prompts_and_nul_characters_are_saved(database: Database) -> None:
    storage = Storage(database, AppSettings(system_prompt="x"))
    long_prompt = "Answer from the sources. " * 2000  # bigger than a btree index entry
    first = _append(storage, system_prompt=long_prompt, question="what\x00is this")
    second = _append(storage, system_prompt=long_prompt)
    newer, older = storage.get_history()
    assert (newer.id, older.id) == (second, first)
    assert newer.prompt_id == older.prompt_id
    # PostgreSQL can't store NUL, so it's dropped there.
    assert older.question in {"what\x00is this", "whatis this"}


def test_copies_starting_together_migrate_once(database_settings: Settings) -> None:
    if not database_settings.database_url:
        pytest.skip("only PostgreSQL is shared between processes")
    url = database_settings.database_url
    errors: list[BaseException] = []

    def start() -> None:
        try:
            migrate(PostgresDatabase(url))
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=start) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert errors == []
    with PostgresDatabase(url).connect() as conn:
        rows = conn.execute("SELECT version FROM schema_version").fetchall()
    assert rows == [{"version": SCHEMA_VERSION}]


def test_postgres_connections_are_closed(database_settings: Settings) -> None:
    if not database_settings.database_url:
        pytest.skip("PostgreSQL only")
    database = PostgresDatabase(database_settings.database_url)
    storage = Storage(database, AppSettings(system_prompt="x"))
    for _ in range(5):
        _append(storage)
        storage.get_history()
    with database.connect() as conn:
        row = conn.execute(
            "SELECT count(*) AS n FROM pg_stat_activity WHERE datname = current_database()"
        ).fetchone()
    assert row == {"n": 1}  # only this one
