import json
from datetime import UTC, datetime

# Any: feed records and stored snapshots are untyped JSON.
from typing import Any, Literal

from chat_hacksman.auth import Viewer
from chat_hacksman.database import Connection, Database
from chat_hacksman.migrations import migrate
from chat_hacksman.models import (
    AppSettings,
    EventRecord,
    FeedbackCreateRequest,
    FeedbackRecord,
    HistoryRecord,
    OccurrenceRecord,
    StageAverage,
    TimingStatsResponse,
    UserSummary,
)
from chat_hacksman.timing import stage_sort_key


class Storage:
    def __init__(self, database: Database, default_settings: AppSettings) -> None:
        """Opens the database, and migrates it to the current schema."""
        self.database = database
        self.default_settings = default_settings
        migrate(database)

    def _ensure_prompt_id(self, conn: Connection, system_prompt: str) -> int:
        normalized_prompt = system_prompt.strip()
        row = conn.execute(
            "SELECT id FROM prompt_history WHERE prompt_text = ? LIMIT 1",
            (normalized_prompt,),
        ).fetchone()
        if row:
            return int(row["id"])
        created_at = datetime.now(UTC).isoformat()
        return conn.insert(
            """
            INSERT INTO prompt_history (created_at, prompt_text)
            VALUES (?, ?)
            RETURNING id
            """,
            (created_at, normalized_prompt),
        )

    def create_login_session(
        self, token_hash: str, username: str, expires_at: datetime, *, is_admin: bool = False
    ) -> None:
        """Starts a session, and records the login in users."""
        now = datetime.now(UTC).isoformat()
        with self.database.connect() as conn:
            conn.execute("DELETE FROM login_sessions WHERE expires_at <= ?", (now,))
            conn.execute(
                "INSERT INTO login_sessions "
                "(token_hash, username, created_at, expires_at, is_admin) "
                "VALUES (?, ?, ?, ?, ?)",
                (token_hash, username, now, expires_at.isoformat(), int(is_admin)),
            )
            conn.execute(
                """
                INSERT INTO users (username, is_admin, first_login_at, last_login_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT (username) DO UPDATE SET
                    is_admin = excluded.is_admin,
                    last_login_at = excluded.last_login_at
                """,
                (username, int(is_admin), now, now),
            )

    def get_login_session(self, token_hash: str) -> Viewer | None:
        """Who an unexpired session belongs to, or None."""
        with self.database.connect() as conn:
            row = conn.execute(
                "SELECT username, is_admin, admin_dropped FROM login_sessions "
                "WHERE token_hash = ? AND expires_at > ?",
                (token_hash, datetime.now(UTC).isoformat()),
            ).fetchone()
        if row is None:
            return None
        dropped = bool(row["is_admin"]) and bool(row["admin_dropped"])
        return Viewer(
            str(row["username"]), bool(row["is_admin"]) and not dropped, admin_dropped=dropped
        )

    def drop_admin(self, token_hash: str) -> None:
        """Makes this session a member's until it ends; logging in again
        starts a new session with the login's own role."""
        with self.database.connect() as conn:
            conn.execute(
                "UPDATE login_sessions SET admin_dropped = 1 WHERE token_hash = ?", (token_hash,)
            )

    def delete_login_session(self, token_hash: str) -> None:
        with self.database.connect() as conn:
            conn.execute("DELETE FROM login_sessions WHERE token_hash = ?", (token_hash,))

    def get_settings(self) -> AppSettings:
        with self.database.connect() as conn:
            row = conn.execute("SELECT payload_json FROM app_settings WHERE id = 1").fetchone()
            if not row:
                return self.default_settings
            payload = json.loads(row["payload_json"])
            if "enabled_rag_collections" not in payload:
                payload["enabled_rag_collections"] = self.default_settings.enabled_rag_collections
            if "system_prompt" not in payload:
                payload["system_prompt"] = self.default_settings.system_prompt
            return AppSettings.model_validate(payload)

    def save_settings(self, settings: AppSettings) -> AppSettings:
        now = datetime.now(UTC).isoformat()
        payload_json = settings.model_dump_json()
        with self.database.connect() as conn:
            conn.execute(
                """
                INSERT INTO app_settings (id, payload_json, updated_at)
                VALUES (1, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    payload_json = excluded.payload_json,
                    updated_at = excluded.updated_at
                """,
                (payload_json, now),
            )
        return settings

    def get_sidebar(self) -> tuple[str, list[str], datetime, str | None] | None:
        """The saved sidebar (HTML, questions, when and by whom), or None for the defaults."""
        with self.database.connect() as conn:
            row = conn.execute(
                "SELECT html, questions_json, updated_at, updated_by FROM sidebar WHERE id = 1"
            ).fetchone()
        if not row:
            return None
        questions = [str(q) for q in json.loads(row["questions_json"])]
        return (
            row["html"],
            questions,
            datetime.fromisoformat(row["updated_at"]),
            row["updated_by"],
        )

    def save_sidebar(self, html: str, questions: list[str], *, username: str | None) -> None:
        now = datetime.now(UTC).isoformat()
        with self.database.connect() as conn:
            conn.execute(
                """
                INSERT INTO sidebar (id, html, questions_json, updated_at, updated_by)
                VALUES (1, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    html = excluded.html,
                    questions_json = excluded.questions_json,
                    updated_at = excluded.updated_at,
                    updated_by = excluded.updated_by
                """,
                (html, json.dumps(questions), now, username),
            )

    def reset_sidebar(self) -> None:
        """Back to the defaults."""
        with self.database.connect() as conn:
            conn.execute("DELETE FROM sidebar WHERE id = 1")

    def get_llm_status(self, url: str) -> tuple[bool, datetime, datetime] | None:
        normalized = url.strip()
        if not normalized:
            return None
        with self.database.connect() as conn:
            row = conn.execute(
                """
                SELECT is_available, last_changed_at, last_checked_at
                FROM llm_base_url_status
                WHERE url = ?
                """,
                (normalized,),
            ).fetchone()
        if not row:
            return None
        return (
            bool(row["is_available"]),
            datetime.fromisoformat(row["last_changed_at"]),
            datetime.fromisoformat(row["last_checked_at"]),
        )

    def upsert_llm_status(
        self,
        *,
        url: str,
        is_available: bool,
        last_changed_at: datetime,
        last_checked_at: datetime,
    ) -> None:
        normalized = url.strip()
        if not normalized:
            return
        with self.database.connect() as conn:
            conn.execute(
                """
                INSERT INTO llm_base_url_status (
                    url,
                    is_available,
                    last_changed_at,
                    last_checked_at
                )
                VALUES (?, ?, ?, ?)
                ON CONFLICT(url) DO UPDATE SET
                    is_available = excluded.is_available,
                    last_changed_at = excluded.last_changed_at,
                    last_checked_at = excluded.last_checked_at
                """,
                (
                    normalized,
                    int(is_available),
                    last_changed_at.isoformat(),
                    last_checked_at.isoformat(),
                ),
            )

    def append_history(
        self,
        *,
        provider: str,
        model: str,
        system_prompt: str,
        question: str,
        answer: str,
        rag_collections: list[str],
        rag_hits: int,
        config_snapshot: dict[str, Any],
        doc_ids: list[str] | None = None,
        topics: list[str] | None = None,
        answered: bool | None = None,
        timings: dict[str, float] | None = None,
        username: str | None = None,
    ) -> int:
        created_at = datetime.now(UTC).isoformat()
        with self.database.connect() as conn:
            prompt_id = self._ensure_prompt_id(conn, system_prompt)
            return conn.insert(
                """
                INSERT INTO chat_history (
                    created_at,
                    provider,
                    model,
                    system_prompt,
                    question,
                    answer,
                    rag_collections_json,
                    rag_hits,
                    config_snapshot_json,
                    prompt_id,
                    doc_ids_json,
                    topics_json,
                    answered,
                    timings_json,
                    username
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                RETURNING id
                """,
                (
                    created_at,
                    provider,
                    model,
                    system_prompt,
                    question,
                    answer,
                    json.dumps(rag_collections),
                    rag_hits,
                    json.dumps(config_snapshot),
                    prompt_id if prompt_id > 0 else None,
                    json.dumps(doc_ids or []),
                    json.dumps(topics or []),
                    None if answered is None else int(answered),
                    json.dumps(timings or {}),
                    username,
                ),
            )

    def get_history(self, *, limit: int = 100, username: str | None = None) -> list[HistoryRecord]:
        """The newest chats: everyone's, or only username's if given."""
        safe_limit = max(1, min(limit, 500))
        where, params = _user_filter(username)
        with self.database.connect() as conn:
            rows = conn.execute(
                f"""
                SELECT
                    id,
                    created_at,
                    username,
                    prompt_id,
                    provider,
                    model,
                    system_prompt,
                    question,
                    answer,
                    rag_collections_json,
                    rag_hits,
                    config_snapshot_json,
                    doc_ids_json,
                    topics_json,
                    answered,
                    timings_json
                FROM chat_history
                {where}
                ORDER BY id DESC
                LIMIT ?
                """,  # noqa: S608 - where is one of two fixed strings
                (*params, safe_limit),
            ).fetchall()

        records: list[HistoryRecord] = []
        for row in rows:
            records.append(
                HistoryRecord(
                    id=row["id"],
                    created_at=datetime.fromisoformat(row["created_at"]),
                    username=row["username"],
                    prompt_id=row["prompt_id"],
                    provider=row["provider"],
                    model=row["model"],
                    system_prompt=row["system_prompt"],
                    question=row["question"],
                    answer=row["answer"],
                    rag_collections=json.loads(row["rag_collections_json"]),
                    rag_hits=row["rag_hits"],
                    config_snapshot=json.loads(row["config_snapshot_json"]),
                    doc_ids=json.loads(row["doc_ids_json"]),
                    topics=json.loads(row["topics_json"]),
                    answered=None if row["answered"] is None else bool(row["answered"]),
                    timings=json.loads(row["timings_json"]),
                )
            )
        return records

    def record_timings(self, timings: dict[str, float], *, error: bool = False) -> None:
        """Add one chat's stage timings (milliseconds) to the running tally."""
        with self.database.connect() as conn:
            conn.execute(
                """
                INSERT INTO chat_timing_counts (id, chats, errors, since)
                VALUES (1, 1, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    chats = chat_timing_counts.chats + 1,
                    errors = chat_timing_counts.errors + excluded.errors
                """,
                (int(error), datetime.now(UTC).isoformat()),
            )
            conn.executemany(
                """
                INSERT INTO chat_timing_stats (stage, count, total_ms, min_ms, max_ms, last_ms)
                VALUES (?, 1, ?, ?, ?, ?)
                ON CONFLICT(stage) DO UPDATE SET
                    count = chat_timing_stats.count + 1,
                    total_ms = chat_timing_stats.total_ms + excluded.total_ms,
                    min_ms = CASE WHEN excluded.min_ms < chat_timing_stats.min_ms
                                  THEN excluded.min_ms ELSE chat_timing_stats.min_ms END,
                    max_ms = CASE WHEN excluded.max_ms > chat_timing_stats.max_ms
                                  THEN excluded.max_ms ELSE chat_timing_stats.max_ms END,
                    last_ms = excluded.last_ms
                """,
                [(stage, ms, ms, ms, ms) for stage, ms in timings.items()],
            )

    def get_timing_stats(self) -> TimingStatsResponse:
        """Average, min, max and last time per stage since the tally began."""
        with self.database.connect() as conn:
            counts = conn.execute(
                "SELECT chats, errors, since FROM chat_timing_counts WHERE id = 1"
            ).fetchone()
            rows = conn.execute(
                "SELECT stage, count, total_ms, min_ms, max_ms, last_ms FROM chat_timing_stats"
            ).fetchall()
        if counts is None:
            return TimingStatsResponse()
        ordered = sorted(rows, key=lambda row: stage_sort_key(str(row["stage"])))
        return TimingStatsResponse(
            chats=counts["chats"],
            errors=counts["errors"],
            since=datetime.fromisoformat(counts["since"]),
            stages=[
                StageAverage(
                    stage=row["stage"],
                    count=row["count"],
                    average_ms=round(row["total_ms"] / row["count"], 2),
                    min_ms=round(row["min_ms"], 2),
                    max_ms=round(row["max_ms"], 2),
                    last_ms=round(row["last_ms"], 2),
                )
                for row in ordered
            ],
        )

    def reset_timing_stats(self) -> None:
        """Start the running tally again. Saved chats keep their own timings."""
        with self.database.connect() as conn:
            conn.execute("DELETE FROM chat_timing_stats")
            conn.execute("DELETE FROM chat_timing_counts")

    def get_unanswered(self, *, since: datetime) -> list[tuple[int, datetime, str, list[str]]]:
        """(history id, time, question, topics) of chats since `since` that
        weren't answered from sources, oldest first."""
        with self.database.connect() as conn:
            rows = conn.execute(
                """
                SELECT id, created_at, question, topics_json
                FROM chat_history
                WHERE answered = 0 AND created_at >= ?
                ORDER BY id
                """,
                (since.isoformat(),),
            ).fetchall()
        return [
            (
                int(row["id"]),
                datetime.fromisoformat(row["created_at"]),
                row["question"],
                json.loads(row["topics_json"]),
            )
            for row in rows
        ]

    def get_negative_feedback(
        self, *, since: datetime
    ) -> list[tuple[int, datetime, str, str, str, list[str]]]:
        """(feedback id, time, note, question, answer, doc ids) of thumbs-down
        feedback since `since`, newest first."""
        with self.database.connect() as conn:
            rows = conn.execute(
                """
                SELECT f.id, f.created_at, f.text, f.question, f.answer,
                       COALESCE(h.doc_ids_json, '[]') AS doc_ids_json
                FROM chat_feedback f
                LEFT JOIN chat_history h ON h.id = f.history_id
                WHERE f.rating = 'down' AND f.created_at >= ?
                ORDER BY f.id DESC
                """,
                (since.isoformat(),),
            ).fetchall()
        return [
            (
                int(row["id"]),
                datetime.fromisoformat(row["created_at"]),
                row["text"],
                row["question"],
                row["answer"],
                json.loads(row["doc_ids_json"]),
            )
            for row in rows
        ]

    def clear_history(self, *, username: str | None, everyone: bool = False) -> int:
        """Deletes username's chats (None: those saved without one), or
        with everyone, all of them."""
        where, params = ("", ()) if everyone else _owner_filter(username)
        with self.database.connect() as conn:
            cursor = conn.execute(f"DELETE FROM chat_history {where}", params)  # noqa: S608
            return cursor.rowcount

    def delete_latest_history(self, *, username: str | None) -> int:
        """Deletes username's newest chat (None: the newest saved without one)."""
        where, params = _owner_filter(username)
        with self.database.connect() as conn:
            cursor = conn.execute(
                f"""
                DELETE FROM chat_history
                WHERE id = (
                    SELECT id
                    FROM chat_history
                    {where}
                    ORDER BY id DESC
                    LIMIT 1
                )
                """,  # noqa: S608 - where is one of two fixed strings
                params,
            )
            return cursor.rowcount

    def history_owner(self, history_id: int) -> tuple[bool, str | None]:
        """Whether a chat exists, and who asked it."""
        with self.database.connect() as conn:
            row = conn.execute(
                "SELECT username FROM chat_history WHERE id = ?", (history_id,)
            ).fetchone()
        return (True, row["username"]) if row else (False, None)

    def append_feedback(
        self, feedback: FeedbackCreateRequest, *, username: str | None = None
    ) -> int:
        created_at = datetime.now(UTC).isoformat()
        with self.database.connect() as conn:
            return conn.insert(
                """
                INSERT INTO chat_feedback (
                    created_at,
                    rating,
                    text,
                    history_id,
                    question,
                    answer,
                    provider,
                    model,
                    username
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                RETURNING id
                """,
                (
                    created_at,
                    feedback.rating,
                    feedback.text.strip(),
                    feedback.history_id,
                    feedback.question.strip(),
                    feedback.answer.strip(),
                    feedback.provider.strip(),
                    feedback.model.strip(),
                    username,
                ),
            )

    def feedback_owner(self, feedback_id: int) -> tuple[bool, str | None]:
        """Whether feedback feedback_id exists, and who gave it."""
        with self.database.connect() as conn:
            row = conn.execute(
                "SELECT username FROM chat_feedback WHERE id = ?", (feedback_id,)
            ).fetchone()
        return (True, row["username"]) if row else (False, None)

    def update_feedback(self, feedback_id: int, *, rating: str, text: str) -> None:
        """Changes a grade in place, so regrading an answer doesn't add a row."""
        with self.database.connect() as conn:
            conn.execute(
                "UPDATE chat_feedback SET rating = ?, text = ? WHERE id = ?",
                (rating, text.strip(), feedback_id),
            )

    def get_feedback(
        self, *, limit: int = 100, username: str | None = None
    ) -> list[FeedbackRecord]:
        """The newest feedback: everyone's, or only username's if given."""
        safe_limit = max(1, min(limit, 500))
        where, params = _user_filter(username)
        with self.database.connect() as conn:
            rows = conn.execute(
                f"""
                SELECT
                    id,
                    created_at,
                    username,
                    rating,
                    text,
                    history_id,
                    question,
                    answer,
                    provider,
                    model
                FROM chat_feedback
                {where}
                ORDER BY id DESC
                LIMIT ?
                """,  # noqa: S608 - where is one of two fixed strings
                (*params, safe_limit),
            ).fetchall()

        records: list[FeedbackRecord] = []
        for row in rows:
            rating: Literal["up", "down"] = "up" if row["rating"] == "up" else "down"
            records.append(
                FeedbackRecord(
                    id=row["id"],
                    created_at=datetime.fromisoformat(row["created_at"]),
                    username=row["username"],
                    rating=rating,
                    text=row["text"],
                    history_id=row["history_id"],
                    question=row["question"],
                    answer=row["answer"],
                    provider=row["provider"],
                    model=row["model"],
                )
            )
        return records

    def list_users(self) -> list[UserSummary]:
        """Everyone who has logged in or has saved chats or feedback, with
        their counts; the most recently active first."""
        with self.database.connect() as conn:
            rows = conn.execute(
                """
                WITH names AS (
                    SELECT username FROM users
                    UNION SELECT username FROM chat_history WHERE username IS NOT NULL
                    UNION SELECT username FROM chat_feedback WHERE username IS NOT NULL
                ),
                chats AS (
                    SELECT username, COUNT(*) AS chats, MAX(created_at) AS last_chat_at
                    FROM chat_history WHERE username IS NOT NULL GROUP BY username
                ),
                ratings AS (
                    SELECT username,
                           SUM(CASE WHEN rating = 'up' THEN 1 ELSE 0 END) AS up,
                           SUM(CASE WHEN rating = 'down' THEN 1 ELSE 0 END) AS down
                    FROM chat_feedback WHERE username IS NOT NULL GROUP BY username
                )
                SELECT n.username, u.is_admin, u.first_login_at, u.last_login_at,
                       COALESCE(c.chats, 0) AS chats, c.last_chat_at,
                       COALESCE(r.up, 0) AS up, COALESCE(r.down, 0) AS down,
                       CASE WHEN COALESCE(u.last_login_at, '') > COALESCE(c.last_chat_at, '')
                            THEN COALESCE(u.last_login_at, '')
                            ELSE COALESCE(c.last_chat_at, '') END AS last_active
                FROM names n
                LEFT JOIN users u ON u.username = n.username
                LEFT JOIN chats c ON c.username = n.username
                LEFT JOIN ratings r ON r.username = n.username
                ORDER BY last_active DESC, n.username
                """
            ).fetchall()
        return [
            UserSummary(
                username=row["username"],
                is_admin=bool(row["is_admin"]),
                first_login_at=_time(row["first_login_at"]),
                last_login_at=_time(row["last_login_at"]),
                chats=int(row["chats"]),
                last_chat_at=_time(row["last_chat_at"]),
                feedback_up=int(row["up"]),
                feedback_down=int(row["down"]),
            )
            for row in rows
        ]

    def upsert_events(self, events: list[dict[str, Any]]) -> int:
        if not events:
            return 0

        updated_at = datetime.now(UTC).isoformat()
        upserted = 0
        with self.database.connect() as conn:
            for item in events:
                event_id = item.get("id")
                if not isinstance(event_id, int):
                    continue
                slug = str(item.get("slug", ""))
                title = str(item.get("title", ""))
                description = str(item.get("description", ""))
                more_info_url = str(item.get("more_info_url", ""))
                visibility = str(item.get("visibility", ""))
                open_to = str(item.get("open_to", ""))
                recurrence_type = str(item.get("recurrence_type", ""))
                start_time = str(item.get("start_time", ""))
                duration = item.get("duration")
                if not isinstance(duration, int):
                    duration = 0

                conn.execute(
                    """
                    INSERT INTO feed_events (
                        event_id,
                        slug,
                        title,
                        description,
                        more_info_url,
                        visibility,
                        open_to,
                        recurrence_type,
                        start_time,
                        duration,
                        payload_json,
                        updated_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(event_id) DO UPDATE SET
                        slug = excluded.slug,
                        title = excluded.title,
                        description = excluded.description,
                        more_info_url = excluded.more_info_url,
                        visibility = excluded.visibility,
                        open_to = excluded.open_to,
                        recurrence_type = excluded.recurrence_type,
                        start_time = excluded.start_time,
                        duration = excluded.duration,
                        payload_json = excluded.payload_json,
                        updated_at = excluded.updated_at
                    """,
                    (
                        event_id,
                        slug,
                        title,
                        description,
                        more_info_url,
                        visibility,
                        open_to,
                        recurrence_type,
                        start_time,
                        duration,
                        json.dumps(item),
                        updated_at,
                    ),
                )
                upserted += 1
        return upserted

    def get_events(self, *, limit: int = 200) -> list[EventRecord]:
        safe_limit = max(1, min(limit, 1000))
        with self.database.connect() as conn:
            rows = conn.execute(
                """
                SELECT
                    event_id,
                    slug,
                    title,
                    description,
                    more_info_url,
                    visibility,
                    open_to,
                    recurrence_type,
                    start_time,
                    duration,
                    payload_json
                FROM feed_events
                ORDER BY start_time ASC, event_id ASC
                LIMIT ?
                """,
                (safe_limit,),
            ).fetchall()

        result: list[EventRecord] = []
        for row in rows:
            result.append(
                EventRecord(
                    event_id=row["event_id"],
                    slug=row["slug"],
                    title=row["title"],
                    description=row["description"],
                    more_info_url=row["more_info_url"],
                    visibility=row["visibility"],
                    open_to=row["open_to"],
                    recurrence_type=row["recurrence_type"],
                    start_time=row["start_time"],
                    duration=row["duration"],
                    payload=json.loads(row["payload_json"]),
                )
            )
        return result

    def upsert_occurrences(self, occurrences: list[dict[str, Any]]) -> int:
        if not occurrences:
            return 0

        updated_at = datetime.now(UTC).isoformat()
        upserted = 0
        with self.database.connect() as conn:
            for item in occurrences:
                occurrence_id = item.get("id")
                if not isinstance(occurrence_id, int):
                    continue
                slug = str(item.get("slug", ""))
                occurs_at = str(item.get("occurs_at", ""))
                occurs_at_unix = item.get("occurs_at_unix")
                ends_at_unix = item.get("ends_at_unix")
                duration = item.get("duration")
                if not isinstance(occurs_at_unix, int):
                    occurs_at_unix = 0
                if not isinstance(ends_at_unix, int):
                    ends_at_unix = 0
                if not isinstance(duration, int):
                    duration = 0
                is_cancelled = bool(item.get("is_cancelled", False))
                is_postponed = bool(item.get("is_postponed", False))
                in_progress = bool(item.get("in_progress", False))
                postponed_until = item.get("postponed_until")
                postponed_until_str = str(postponed_until) if postponed_until is not None else None
                open_to = str(item.get("open_to", ""))

                event_info = item.get("event")
                event_id = None
                if isinstance(event_info, dict) and isinstance(event_info.get("id"), int):
                    event_id = event_info.get("id")

                conn.execute(
                    """
                    INSERT INTO feed_occurrences (
                        occurrence_id,
                        slug,
                        occurs_at,
                        occurs_at_unix,
                        ends_at_unix,
                        duration,
                        is_cancelled,
                        is_postponed,
                        in_progress,
                        postponed_until,
                        open_to,
                        event_id,
                        payload_json,
                        updated_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(occurrence_id) DO UPDATE SET
                        slug = excluded.slug,
                        occurs_at = excluded.occurs_at,
                        occurs_at_unix = excluded.occurs_at_unix,
                        ends_at_unix = excluded.ends_at_unix,
                        duration = excluded.duration,
                        is_cancelled = excluded.is_cancelled,
                        is_postponed = excluded.is_postponed,
                        in_progress = excluded.in_progress,
                        postponed_until = excluded.postponed_until,
                        open_to = excluded.open_to,
                        event_id = excluded.event_id,
                        payload_json = excluded.payload_json,
                        updated_at = excluded.updated_at
                    """,
                    (
                        occurrence_id,
                        slug,
                        occurs_at,
                        occurs_at_unix,
                        ends_at_unix,
                        duration,
                        int(is_cancelled),
                        int(is_postponed),
                        int(in_progress),
                        postponed_until_str,
                        open_to,
                        event_id,
                        json.dumps(item),
                        updated_at,
                    ),
                )
                upserted += 1
        return upserted

    def get_occurrences(self, *, limit: int = 500) -> list[OccurrenceRecord]:
        safe_limit = max(1, min(limit, 5000))
        with self.database.connect() as conn:
            rows = conn.execute(
                """
                SELECT
                    occurrence_id,
                    slug,
                    occurs_at,
                    occurs_at_unix,
                    ends_at_unix,
                    duration,
                    is_cancelled,
                    is_postponed,
                    in_progress,
                    postponed_until,
                    open_to,
                    event_id,
                    payload_json
                FROM feed_occurrences
                ORDER BY occurs_at_unix ASC, occurrence_id ASC
                LIMIT ?
                """,
                (safe_limit,),
            ).fetchall()

        result: list[OccurrenceRecord] = []
        for row in rows:
            result.append(
                OccurrenceRecord(
                    occurrence_id=row["occurrence_id"],
                    slug=row["slug"],
                    occurs_at=row["occurs_at"],
                    occurs_at_unix=row["occurs_at_unix"],
                    ends_at_unix=row["ends_at_unix"],
                    duration=row["duration"],
                    is_cancelled=bool(row["is_cancelled"]),
                    is_postponed=bool(row["is_postponed"]),
                    in_progress=bool(row["in_progress"]),
                    postponed_until=row["postponed_until"],
                    open_to=row["open_to"],
                    event_id=row["event_id"],
                    payload=json.loads(row["payload_json"]),
                )
            )
        return result


def _user_filter(username: str | None) -> tuple[str, tuple[str, ...]]:
    """A WHERE clause limiting rows to username's, or none for everyone's."""
    return ("WHERE username = ?", (username,)) if username is not None else ("", ())


def _owner_filter(username: str | None) -> tuple[str, tuple[str, ...]]:
    """A WHERE clause limiting rows to username's; None means rows saved
    without a username (no login), never everyone's."""
    if username is None:
        return "WHERE username IS NULL", ()
    return "WHERE username = ?", (username,)


def _time(value: str | None) -> datetime | None:
    return datetime.fromisoformat(value) if value else None
