"""The database schema, and the migrations that bring an older database up
to it. Storage runs them when the app starts, on SQLite and PostgreSQL.

To change the schema: bump SCHEMA_VERSION, and add a step for the new
version to both _migrate_sqlite and _migrate_postgres.
"""

import json
import logging

from chat_hacksman.database import Connection, Database, Row

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 7

# DEFAULT_SYSTEM_PROMPT before 0.9.0; a saved copy of it is dropped so the
# member bot's prompt takes over.
OLD_DEFAULT_SYSTEM_PROMPT = "You are Chat Hacksman, an expert assistant for hackerspace members."

# PostgreSQL advisory lock held while migrating, so two copies of the app
# starting at once don't both migrate.
POSTGRES_MIGRATION_LOCK = 0x63686174


class SchemaTooNewError(RuntimeError):
    """The database was migrated by a newer version of the app."""


def migrate(database: Database) -> None:
    """Brings the database's schema up to SCHEMA_VERSION."""
    with database.connect() as conn:
        migrate_dialect = _migrate_sqlite if database.dialect == "sqlite" else _migrate_postgres
        before = migrate_dialect(conn)
    if before == SCHEMA_VERSION:
        logger.info("Database: %s, schema version %d", database.describe(), SCHEMA_VERSION)
    else:
        logger.info(
            "Database: %s, migrated the schema from version %d to %d",
            database.describe(),
            before,
            SCHEMA_VERSION,
        )


def _check_not_newer(version: int) -> None:
    if version > SCHEMA_VERSION:
        raise SchemaTooNewError(
            f"The database's schema is version {version}, newer than this version of "
            f"chat-hacksman knows ({SCHEMA_VERSION}); run a newer release"
        )


# Version 7: the sidebar beside the chat, as an admin last saved it (its HTML,
# already cleaned, and the suggested questions). No row means the defaults.
SIDEBAR_TABLE_SQLITE = """
    CREATE TABLE IF NOT EXISTS sidebar (
        id INTEGER PRIMARY KEY CHECK (id = 1),
        html TEXT NOT NULL,
        questions_json TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        updated_by TEXT
    )
"""
SIDEBAR_TABLE_POSTGRES = """
    CREATE TABLE IF NOT EXISTS sidebar (
        id INTEGER PRIMARY KEY CHECK (id = 1),
        html TEXT NOT NULL,
        questions_json TEXT NOT NULL,
        updated_at TEXT COLLATE "C" NOT NULL,
        updated_by TEXT COLLATE "C"
    )
"""


# --- SQLite -------------------------------------------------------------


def _migrate_sqlite(conn: Connection) -> int:
    """The version in PRAGMA user_version; 0 is a new or version 1 database."""
    version = int(_one(conn, "PRAGMA user_version")["user_version"])
    _check_not_newer(version)
    # WAL survives restarts; it lets readers and the writer not block each other.
    conn.execute("PRAGMA journal_mode = WAL")
    _create_sqlite_tables(conn)
    # Version 1 is the schema above, which older databases reach through
    # CREATE TABLE IF NOT EXISTS and the prompt_id column.
    _add_column(conn, "chat_history", "prompt_id", "INTEGER")
    if version < 2:
        _migrate_to_openai_chat(conn)
    if version < 3:
        _migrate_to_answer_log(conn)
    if version < 4:
        # Version 4: each saved chat keeps its stage timings.
        conn.execute("ALTER TABLE chat_history ADD COLUMN timings_json TEXT NOT NULL DEFAULT '{}'")
    if version < 5:
        _migrate_to_usernames(conn)
    if version < 6:
        # Version 6: an admin can drop their privileges for one session.
        _add_column(conn, "login_sessions", "admin_dropped", "INTEGER NOT NULL DEFAULT 0")
    if version < 7:
        conn.execute(SIDEBAR_TABLE_SQLITE)
    conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION:d}")
    return version


def _create_sqlite_tables(conn: Connection) -> None:
    """The tables as version 1 had them."""
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS app_settings (
            id INTEGER PRIMARY KEY CHECK (id = 1),
            payload_json TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS prompt_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            prompt_text TEXT NOT NULL UNIQUE
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS chat_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            provider TEXT NOT NULL,
            model TEXT NOT NULL,
            system_prompt TEXT NOT NULL,
            question TEXT NOT NULL,
            answer TEXT NOT NULL,
            rag_collections_json TEXT NOT NULL,
            rag_hits INTEGER NOT NULL,
            config_snapshot_json TEXT NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS feed_events (
            event_id INTEGER PRIMARY KEY,
            slug TEXT NOT NULL,
            title TEXT NOT NULL,
            description TEXT NOT NULL,
            more_info_url TEXT NOT NULL,
            visibility TEXT NOT NULL,
            open_to TEXT NOT NULL,
            recurrence_type TEXT NOT NULL,
            start_time TEXT NOT NULL,
            duration INTEGER NOT NULL,
            payload_json TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS feed_occurrences (
            occurrence_id INTEGER PRIMARY KEY,
            slug TEXT NOT NULL,
            occurs_at TEXT NOT NULL,
            occurs_at_unix INTEGER NOT NULL,
            ends_at_unix INTEGER NOT NULL,
            duration INTEGER NOT NULL,
            is_cancelled INTEGER NOT NULL,
            is_postponed INTEGER NOT NULL,
            in_progress INTEGER NOT NULL,
            postponed_until TEXT,
            open_to TEXT NOT NULL,
            event_id INTEGER,
            payload_json TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS chat_feedback (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            rating TEXT NOT NULL,
            text TEXT NOT NULL,
            history_id INTEGER,
            question TEXT NOT NULL,
            answer TEXT NOT NULL,
            provider TEXT NOT NULL,
            model TEXT NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS llm_base_url_status (
            url TEXT PRIMARY KEY,
            is_available INTEGER NOT NULL,
            last_changed_at TEXT NOT NULL,
            last_checked_at TEXT NOT NULL
        )
        """
    )
    # Logged-in browsers: a hash of each session cookie, never the cookie.
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS login_sessions (
            token_hash TEXT PRIMARY KEY,
            username TEXT NOT NULL,
            created_at TEXT NOT NULL,
            expires_at TEXT NOT NULL
        )
        """
    )
    # The running tally of chat stage timings: one row per stage,
    # and the chat and error counts since the tally began.
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS chat_timing_stats (
            stage TEXT PRIMARY KEY,
            count INTEGER NOT NULL,
            total_ms REAL NOT NULL,
            min_ms REAL NOT NULL,
            max_ms REAL NOT NULL,
            last_ms REAL NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS chat_timing_counts (
            id INTEGER PRIMARY KEY CHECK (id = 1),
            chats INTEGER NOT NULL,
            errors INTEGER NOT NULL,
            since TEXT NOT NULL
        )
        """
    )
    # Everyone who has logged in; admin is as of their last login.
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS users (
            username TEXT PRIMARY KEY,
            is_admin INTEGER NOT NULL,
            first_login_at TEXT NOT NULL,
            last_login_at TEXT NOT NULL
        )
        """
    )


def _migrate_to_openai_chat(conn: Connection) -> None:
    """Version 2: the chat server comes from LLM_URL, not saved settings.

    Drops the saved provider, base URL and model (an Ollama tag such as
    llama3.2:latest means nothing to other servers; LLM_MODEL takes
    over), the Ollama-only tweaks, and the list of base URLs used.
    """
    conn.execute("DROP TABLE IF EXISTS llm_base_url_history")
    conn.execute("DELETE FROM llm_base_url_status")
    row = conn.execute("SELECT payload_json FROM app_settings WHERE id = 1").fetchone()
    if not row:
        return
    payload = json.loads(row["payload_json"])
    if not isinstance(payload, dict):
        return
    for key in ("provider", "llm_base_url", "model"):
        payload.pop(key, None)
    tweaks = payload.get("tweaks")
    if isinstance(tweaks, dict):
        for key in ("num_ctx", "repeat_penalty"):
            tweaks.pop(key, None)
    conn.execute("UPDATE app_settings SET payload_json = ? WHERE id = 1", (json.dumps(payload),))


def _migrate_to_answer_log(conn: Connection) -> None:
    """Version 3: each chat records the retrieved document IDs, their
    topics, and whether it was answered from sources. The saved
    collections (the old per-source ones) go back to the default, and so
    does the system prompt if it was the old default."""
    conn.execute("ALTER TABLE chat_history ADD COLUMN doc_ids_json TEXT NOT NULL DEFAULT '[]'")
    conn.execute("ALTER TABLE chat_history ADD COLUMN topics_json TEXT NOT NULL DEFAULT '[]'")
    conn.execute("ALTER TABLE chat_history ADD COLUMN answered INTEGER")
    row = conn.execute("SELECT payload_json FROM app_settings WHERE id = 1").fetchone()
    if not row:
        return
    payload = json.loads(row["payload_json"])
    if isinstance(payload, dict):
        payload.pop("enabled_rag_collections", None)
        if payload.get("system_prompt") == OLD_DEFAULT_SYSTEM_PROMPT:
            payload.pop("system_prompt")
        conn.execute(
            "UPDATE app_settings SET payload_json = ? WHERE id = 1", (json.dumps(payload),)
        )


def _migrate_to_usernames(conn: Connection) -> None:
    """Version 5: chats and feedback record who made them, and sessions
    whether they're an admin's. Existing sessions end, so everyone logs
    in again and gets the right role; older chats and feedback have no
    username, so only admins see them."""
    _add_column(conn, "chat_history", "username", "TEXT")
    _add_column(conn, "chat_feedback", "username", "TEXT")
    _add_column(conn, "login_sessions", "is_admin", "INTEGER NOT NULL DEFAULT 0")
    conn.execute("DELETE FROM login_sessions")
    conn.execute("CREATE INDEX IF NOT EXISTS chat_history_username ON chat_history (username, id)")
    conn.execute(
        "CREATE INDEX IF NOT EXISTS chat_feedback_username ON chat_feedback (username, id)"
    )


def _add_column(conn: Connection, table: str, column: str, definition: str) -> None:
    """Adds a column unless the table has it (an older test database may)."""
    names = {str(row["name"]) for row in conn.execute(f"PRAGMA table_info({table})").fetchall()}
    if column not in names:
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")


# --- PostgreSQL ---------------------------------------------------------


def _migrate_postgres(conn: Connection) -> int:
    """The version in the schema_version table; 0 is a new database.

    A new database gets version 6's schema at once (PostgreSQL support
    began there); later versions add steps after it. It all runs in one
    transaction, so a failed migration changes nothing.
    """
    conn.execute("SELECT pg_advisory_xact_lock(?)", (POSTGRES_MIGRATION_LOCK,))
    conn.execute("CREATE TABLE IF NOT EXISTS schema_version (version INTEGER NOT NULL)")
    row = conn.execute("SELECT version FROM schema_version").fetchone()
    version = int(row["version"]) if row else 0
    _check_not_newer(version)
    if version < 6:
        _create_postgres_tables(conn)
    if version < 7:
        conn.execute(SIDEBAR_TABLE_POSTGRES)
    if row is None:
        conn.execute("INSERT INTO schema_version (version) VALUES (?)", (SCHEMA_VERSION,))
    else:
        conn.execute("UPDATE schema_version SET version = ?", (SCHEMA_VERSION,))
    return version


# Times are ISO 8601 text in UTC, as in SQLite; the C collation compares
# them, and usernames, byte by byte as SQLite does.
_POSTGRES_TABLES = (
    """
    CREATE TABLE app_settings (
        id INTEGER PRIMARY KEY CHECK (id = 1),
        payload_json TEXT NOT NULL,
        updated_at TEXT COLLATE "C" NOT NULL
    )
    """,
    """
    CREATE TABLE prompt_history (
        id BIGINT GENERATED BY DEFAULT AS IDENTITY PRIMARY KEY,
        created_at TEXT COLLATE "C" NOT NULL,
        prompt_text TEXT NOT NULL
    )
    """,
    # A long prompt is too big for a btree index, so the hash is unique.
    "CREATE UNIQUE INDEX prompt_history_text ON prompt_history (md5(prompt_text))",
    """
    CREATE TABLE chat_history (
        id BIGINT GENERATED BY DEFAULT AS IDENTITY PRIMARY KEY,
        created_at TEXT COLLATE "C" NOT NULL,
        username TEXT COLLATE "C",
        provider TEXT NOT NULL,
        model TEXT NOT NULL,
        system_prompt TEXT NOT NULL,
        prompt_id BIGINT,
        question TEXT NOT NULL,
        answer TEXT NOT NULL,
        rag_collections_json TEXT NOT NULL,
        rag_hits INTEGER NOT NULL,
        config_snapshot_json TEXT NOT NULL,
        doc_ids_json TEXT NOT NULL DEFAULT '[]',
        topics_json TEXT NOT NULL DEFAULT '[]',
        answered INTEGER,
        timings_json TEXT NOT NULL DEFAULT '{}'
    )
    """,
    "CREATE INDEX chat_history_username ON chat_history (username, id)",
    """
    CREATE TABLE feed_events (
        event_id BIGINT PRIMARY KEY,
        slug TEXT NOT NULL,
        title TEXT NOT NULL,
        description TEXT NOT NULL,
        more_info_url TEXT NOT NULL,
        visibility TEXT NOT NULL,
        open_to TEXT NOT NULL,
        recurrence_type TEXT NOT NULL,
        start_time TEXT COLLATE "C" NOT NULL,
        duration BIGINT NOT NULL,
        payload_json TEXT NOT NULL,
        updated_at TEXT COLLATE "C" NOT NULL
    )
    """,
    """
    CREATE TABLE feed_occurrences (
        occurrence_id BIGINT PRIMARY KEY,
        slug TEXT NOT NULL,
        occurs_at TEXT COLLATE "C" NOT NULL,
        occurs_at_unix BIGINT NOT NULL,
        ends_at_unix BIGINT NOT NULL,
        duration BIGINT NOT NULL,
        is_cancelled INTEGER NOT NULL,
        is_postponed INTEGER NOT NULL,
        in_progress INTEGER NOT NULL,
        postponed_until TEXT,
        open_to TEXT NOT NULL,
        event_id BIGINT,
        payload_json TEXT NOT NULL,
        updated_at TEXT COLLATE "C" NOT NULL
    )
    """,
    """
    CREATE TABLE chat_feedback (
        id BIGINT GENERATED BY DEFAULT AS IDENTITY PRIMARY KEY,
        created_at TEXT COLLATE "C" NOT NULL,
        username TEXT COLLATE "C",
        rating TEXT NOT NULL,
        text TEXT NOT NULL,
        history_id BIGINT,
        question TEXT NOT NULL,
        answer TEXT NOT NULL,
        provider TEXT NOT NULL,
        model TEXT NOT NULL
    )
    """,
    "CREATE INDEX chat_feedback_username ON chat_feedback (username, id)",
    """
    CREATE TABLE llm_base_url_status (
        url TEXT PRIMARY KEY,
        is_available INTEGER NOT NULL,
        last_changed_at TEXT COLLATE "C" NOT NULL,
        last_checked_at TEXT COLLATE "C" NOT NULL
    )
    """,
    # Logged-in browsers: a hash of each session cookie, never the cookie.
    """
    CREATE TABLE login_sessions (
        token_hash TEXT PRIMARY KEY,
        username TEXT COLLATE "C" NOT NULL,
        created_at TEXT COLLATE "C" NOT NULL,
        expires_at TEXT COLLATE "C" NOT NULL,
        is_admin INTEGER NOT NULL DEFAULT 0,
        admin_dropped INTEGER NOT NULL DEFAULT 0
    )
    """,
    # The running tally of chat stage timings: one row per stage,
    # and the chat and error counts since the tally began.
    """
    CREATE TABLE chat_timing_stats (
        stage TEXT PRIMARY KEY,
        count BIGINT NOT NULL,
        total_ms DOUBLE PRECISION NOT NULL,
        min_ms DOUBLE PRECISION NOT NULL,
        max_ms DOUBLE PRECISION NOT NULL,
        last_ms DOUBLE PRECISION NOT NULL
    )
    """,
    """
    CREATE TABLE chat_timing_counts (
        id INTEGER PRIMARY KEY CHECK (id = 1),
        chats BIGINT NOT NULL,
        errors BIGINT NOT NULL,
        since TEXT COLLATE "C" NOT NULL
    )
    """,
    # Everyone who has logged in; admin is as of their last login.
    """
    CREATE TABLE users (
        username TEXT COLLATE "C" PRIMARY KEY,
        is_admin INTEGER NOT NULL,
        first_login_at TEXT COLLATE "C" NOT NULL,
        last_login_at TEXT COLLATE "C" NOT NULL
    )
    """,
)


def _create_postgres_tables(conn: Connection) -> None:
    """Version 6's schema."""
    for statement in _POSTGRES_TABLES:
        conn.execute(statement)


def _one(conn: Connection, sql: str) -> Row:
    row = conn.execute(sql).fetchone()
    if row is None:
        raise RuntimeError(f"{sql} returned nothing")
    return row
