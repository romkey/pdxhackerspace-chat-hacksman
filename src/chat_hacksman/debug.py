"""Debug traces: what one chat got from the RAG pipeline and EventManager.

An admin who turns debug on in the control panel gets, with each answer, a
trace of the steps that produced it: the search query, every candidate
chunk from each collection with its scores, what the reranker and the
selection did, each EventManager request with the occurrences it returned
as they came, what the model was given from each tool call, and every log
line the app wrote while answering.

The trace for the chat being answered is kept in a context variable, so
code deep in the pipeline can add to it without being passed it; when no
trace is active (debug off, or a member's chat) adding does nothing.
"""

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from time import perf_counter

# Any: trace data is free-form JSON.
from typing import Any

from chat_hacksman.models import ContextChunk, DebugEntry

# The most entries one trace keeps; later ones are counted, not kept.
MAX_ENTRIES = 400
# How much of a chunk's text a trace shows.
TEXT_PREVIEW_CHARS = 600
# Loggers whose lines go in the trace.
TRACED_LOGGERS = ("chat_hacksman", "httpx")


@dataclass(slots=True)
class DebugTrace:
    """The entries for one chat, in the order they happened."""

    entries: list[DebugEntry] = field(default_factory=list)
    dropped: int = 0
    started: float = field(default_factory=perf_counter)

    def add(self, stage: str, title: str, data: Any = None) -> None:
        if len(self.entries) >= MAX_ENTRIES:
            self.dropped += 1
            return
        self.entries.append(
            DebugEntry(
                stage=stage,
                title=title,
                at_ms=round((perf_counter() - self.started) * 1000.0, 1),
                data=data,
            )
        )

    def result(self) -> list[DebugEntry]:
        """The entries, with a note at the end if some were dropped."""
        if not self.dropped:
            return list(self.entries)
        note = DebugEntry(
            stage="debug",
            title=f"{self.dropped} more entries were dropped (at most {MAX_ENTRIES} are kept)",
            at_ms=round((perf_counter() - self.started) * 1000.0, 1),
        )
        return [*self.entries, note]


_current: ContextVar[DebugTrace | None] = ContextVar("debug_trace", default=None)


def current() -> DebugTrace | None:
    """The trace for the chat being answered; None if debug is off."""
    return _current.get()


def add(stage: str, title: str, data: Any = None) -> None:
    """Add to the active trace, if there is one."""
    trace = _current.get()
    if trace is not None:
        trace.add(stage, title, data)


def enabled() -> bool:
    return _current.get() is not None


@contextmanager
def tracing(trace: DebugTrace | None) -> Iterator[None]:
    """Make `trace` the active trace for the code inside (None: no trace)."""
    token = _current.set(trace)
    try:
        yield
    finally:
        _current.reset(token)


def preview(text: str, limit: int = TEXT_PREVIEW_CHARS) -> str:
    text = text.strip()
    return text if len(text) <= limit else text[:limit] + f"… ({len(text)} characters)"


def chunk_summary(chunk: ContextChunk) -> dict[str, Any]:
    """What a trace shows of a chunk: where it came from, its scores and
    the start of its text."""
    meta = chunk.metadata
    summary: dict[str, Any] = {
        "collection": chunk.collection,
        "source": meta.get("source"),
        "title": meta.get("title"),
        "heading_path": meta.get("heading_path"),
        "score": round(chunk.score, 4),
        "rerank_score": (round(chunk.rerank_score, 4) if chunk.rerank_score is not None else None),
        "authority": meta.get("authority"),
        "tier": meta.get("tier"),
        "url": meta.get("url"),
        "updated_at": meta.get("updated_at"),
        "stale_after": meta.get("stale_after"),
        "superseded_by": meta.get("superseded_by"),
        "text": preview(chunk.text),
    }
    return {key: value for key, value in summary.items() if value not in (None, "", [])}


class TraceLogHandler(logging.Handler):
    """Copies log lines into the active trace, so a debug trace shows the
    warnings and progress the server log does, for this chat only."""

    def emit(self, record: logging.LogRecord) -> None:
        trace = _current.get()
        if trace is None:
            return
        try:
            message = record.getMessage()
        except Exception:
            message = str(record.msg)
        trace.add("log", f"{record.levelname} {record.name}: {message}")


def install_log_handler() -> None:
    """Send the traced loggers' lines to the active trace. Safe to call
    more than once. The loggers still pass lines on to the root logger."""
    for name in TRACED_LOGGERS:
        target = logging.getLogger(name)
        if not any(isinstance(handler, TraceLogHandler) for handler in target.handlers):
            target.addHandler(TraceLogHandler(level=logging.DEBUG))
