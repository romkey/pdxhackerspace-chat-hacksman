"""The database: a local SQLite file (the default) or PostgreSQL (DATABASE_URL).

Storage writes its SQL once, with ? placeholders, in the SQL both
understand; each backend runs it and returns rows as dicts.
"""

import sqlite3
from abc import ABC, abstractmethod
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path

# Any: column values are str, int, float or None, by column.
from typing import Any, Literal

import psycopg
from psycopg.conninfo import conninfo_to_dict
from psycopg.rows import dict_row

Row = dict[str, Any]
Params = Sequence[Any]
Dialect = Literal["sqlite", "postgres"]

# Seconds to wait for PostgreSQL to accept a connection, and for one statement.
CONNECT_TIMEOUT_SECONDS = 10
STATEMENT_TIMEOUT_MS = 30_000


class Result:
    """What a statement returned: its rows and how many rows it changed."""

    def __init__(self, cursor: Any) -> None:  # Any: a sqlite3 or psycopg cursor.
        self._cursor = cursor

    @property
    def rowcount(self) -> int:
        return max(int(self._cursor.rowcount), 0)

    def fetchone(self) -> Row | None:
        row: Row | None = self._cursor.fetchone()
        return row

    def fetchall(self) -> list[Row]:
        return list(self._cursor.fetchall())


class Connection(ABC):
    """One connection, in one transaction."""

    @abstractmethod
    def execute(self, sql: str, params: Params = ()) -> Result: ...

    @abstractmethod
    def executemany(self, sql: str, rows: Iterable[Params]) -> None: ...

    def insert(self, sql: str, params: Params) -> int:
        """Runs an INSERT ... RETURNING id, and returns the id."""
        rows = self.execute(sql, params).fetchall()
        return int(rows[0]["id"])


class Database(ABC):
    dialect: Dialect

    @abstractmethod
    @contextmanager
    def connect(self) -> Iterator[Connection]:
        """A connection that commits on success, rolls back on error, and closes."""

    @abstractmethod
    def describe(self) -> str:
        """Where the database is, for the log; never a password."""


class _SqliteConnection(Connection):
    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn

    def execute(self, sql: str, params: Params = ()) -> Result:
        return Result(self._conn.execute(sql, params))

    def executemany(self, sql: str, rows: Iterable[Params]) -> None:
        self._conn.executemany(sql, rows)


def _dict_row(cursor: sqlite3.Cursor, row: tuple[Any, ...]) -> Row:
    return {column[0]: value for column, value in zip(cursor.description, row, strict=True)}


class SqliteDatabase(Database):
    dialect: Dialect = "sqlite"

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    @contextmanager
    def connect(self) -> Iterator[Connection]:
        conn = sqlite3.connect(self.path)
        conn.row_factory = _dict_row
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            with conn:
                yield _SqliteConnection(conn)
        finally:
            conn.close()

    def describe(self) -> str:
        return f"SQLite at {self.path.resolve()}"


def _postgres_sql(sql: str) -> str:
    """Storage's ? placeholders as psycopg's %s. Storage's SQL has no %
    and no ? but its placeholders, and this keeps it that way."""
    if "%" in sql:
        raise ValueError("SQL for both databases can't contain %")
    return sql.replace("?", "%s")


def _postgres_params(params: Params) -> tuple[Any, ...]:
    # PostgreSQL text can't hold NUL, which SQLite stores; a question
    # with one would otherwise fail to save.
    return tuple(value.replace("\x00", "") if isinstance(value, str) else value for value in params)


class _PostgresConnection(Connection):
    def __init__(self, conn: psycopg.Connection[Row]) -> None:
        self._conn = conn

    def execute(self, sql: str, params: Params = ()) -> Result:
        return Result(self._conn.execute(_postgres_sql(sql), _postgres_params(params)))

    def executemany(self, sql: str, rows: Iterable[Params]) -> None:
        with self._conn.cursor() as cursor:
            cursor.executemany(_postgres_sql(sql), [_postgres_params(row) for row in rows])


class PostgresDatabase(Database):
    dialect: Dialect = "postgres"

    def __init__(self, url: str) -> None:
        self.url = url

    @contextmanager
    def connect(self) -> Iterator[Connection]:
        # psycopg 3's with block commits or rolls back, then closes the
        # connection (psycopg 2's didn't close it).
        with psycopg.connect(
            self.url,
            row_factory=dict_row,
            connect_timeout=CONNECT_TIMEOUT_SECONDS,
            options=f"-c statement_timeout={STATEMENT_TIMEOUT_MS}",
        ) as conn:
            yield _PostgresConnection(conn)

    def describe(self) -> str:
        info = conninfo_to_dict(self.url)
        host = info.get("host") or "localhost"
        port = info.get("port") or "5432"
        return f"PostgreSQL database {info.get('dbname', '')!s} on {host}:{port}"


def open_database(*, db_path: Path, database_url: str | None) -> Database:
    """PostgreSQL if DATABASE_URL is set, otherwise the SQLite file."""
    return PostgresDatabase(database_url) if database_url else SqliteDatabase(db_path)
