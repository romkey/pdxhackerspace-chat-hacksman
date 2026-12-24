"""Events from EventManager's query API, as the model's find_events tool.

EventManager (GET {EVENTS_API_URL}/api/v1/occurrences, see
docs/plans/event-manager-events-api.md) answers which occurrences match a
subject in a time window, past or future. Each occurrence it returns
becomes a numbered source, so the model cites it like any other.
"""

import json
import logging
import re
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from datetime import date, datetime, timedelta
from time import perf_counter

# Any: the tool's arguments and EventManager's answers are untyped JSON.
from typing import Any
from zoneinfo import ZoneInfo

import httpx

from chat_hacksman import debug
from chat_hacksman.llm import ToolOutcome, format_now, format_source
from chat_hacksman.models import ContextChunk

logger = logging.getLogger(__name__)

TOOL_NAME = "find_events"
OCCURRENCES_PATH = "/api/v1/occurrences"
UPCOMING, PAST, ANY = "upcoming", "past", "any"
# "any" is ours, not EventManager's: it is asked both ways and the answers joined.
DIRECTIONS = (UPCOMING, PAST, ANY)
# Words in a question that mean it is about events that already happened,
# for the prefetch (a model that calls the tool chooses the direction itself).
PAST_WORDS = frozenset(
    {
        "ago",
        "happened",
        "history",
        "last",
        "past",
        "previous",
        "previously",
        "recent",
        "recently",
        "yesterday",
    }
)
_WORD = re.compile(r"[a-z']+")
# How a tool note names the entries of each direction.
WINDOW_WORDS = {UPCOMING: "upcoming", PAST: "past", ANY: "upcoming and past"}
KINDS = ("event", "training", "maintenance", "reservation")
MAX_LIMIT = 20
DEFAULT_LIMIT = 5
# Longest subject sent to EventManager; a few words are all it needs.
MAX_QUERY_CHARS = 200
# Longest description kept per occurrence; EventManager already cuts to 500.
DESCRIPTION_CHARS = 600
SOURCE_NAME = "events calendar"
CHECKING = "Checking the calendar…"

FIND_EVENTS_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": (
            "Look up the space's calendar: events, classes, training sessions, "
            "maintenance windows and equipment reservations. It holds past "
            "occurrences as well as current and future ones. Use it for any "
            "question about when something happens or happened, what is or was "
            "on at a given time, or whether the space has ever held something. "
            "Each occurrence comes back as a numbered source to cite."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": (
                        "What it is about, in a few words: 'laser cutter training', "
                        "'Dorkbot', 'open house'. Leave out to list everything in "
                        "the window."
                    ),
                },
                "direction": {
                    "type": "string",
                    "enum": list(DIRECTIONS),
                    "description": (
                        "upcoming: from now on, soonest first (the default). "
                        "past: already over, most recent first; use it for 'when "
                        "was the last', 'what happened' and other questions about "
                        "what is over. any: both, the next ones and then the most "
                        "recent past ones; use it when the question doesn't say "
                        "which, such as 'do we ever have' or 'tell me about'. "
                        f"Without start and end it reaches only the {MAX_LIMIT} "
                        "nearest entries each way, often just a few weeks."
                    ),
                },
                "start": {
                    "type": "string",
                    "description": (
                        "First local date to include, YYYY-MM-DD. Use with end for "
                        "a particular day, weekend, week, month or year, in the "
                        "past or the future. The calendar goes back more than a "
                        "year: give dates to look further back than a few weeks."
                    ),
                },
                "end": {
                    "type": "string",
                    "description": "Last local date to include, YYYY-MM-DD.",
                },
                "kind": {
                    "type": "string",
                    "enum": list(KINDS),
                    "description": "Only this kind of calendar entry.",
                },
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": MAX_LIMIT,
                    "description": f"How many to return, 1-{MAX_LIMIT}; default {DEFAULT_LIMIT}.",
                },
            },
            "additionalProperties": False,
        },
    },
}


class EventsError(RuntimeError):
    """EventManager couldn't be reached or gave an unusable answer."""


class EventsRequestError(EventsError):
    """EventManager refused the query (HTTP 400); the message says why."""


class ToolArgumentError(ValueError):
    """The model's arguments to find_events are unusable; the message says why."""


@dataclass(frozen=True, slots=True)
class EventQuery:
    query: str | None = None
    direction: str = UPCOMING
    start: date | None = None
    end: date | None = None
    kind: str | None = None
    limit: int = DEFAULT_LIMIT

    @property
    def bounded(self) -> bool:
        """Between two dates, so EventManager uses the direction only to order."""
        return self.start is not None and self.end is not None

    def params(self) -> dict[str, str]:
        out = {"direction": self.direction, "limit": str(self.limit)}
        if self.query:
            out["q"] = self.query
        if self.start:
            out["start"] = self.start.isoformat()
        if self.end:
            out["end"] = self.end.isoformat()
        if self.kind:
            out["kind"] = self.kind
        return out

    def describe(self) -> str:
        """For the log: what was asked, never more."""
        return " ".join(f"{key}={value!r}" for key, value in self.params().items())


def is_about_the_past(question: str) -> bool:
    """Whether a question's words say it is about events already over."""
    return not PAST_WORDS.isdisjoint(_WORD.findall(question.lower()))


def _text_argument(arguments: dict[str, Any], name: str) -> str | None:
    value = arguments.get(name)
    if value is None:
        return None
    if not isinstance(value, str):
        raise ToolArgumentError(f"{name} must be a string")
    return value.strip() or None


def _date_argument(arguments: dict[str, Any], name: str) -> date | None:
    text = _text_argument(arguments, name)
    if text is None:
        return None
    try:
        return date.fromisoformat(text[:10]) if len(text) >= 10 else date.fromisoformat(text)
    except ValueError:
        raise ToolArgumentError(f"{name} must be a date as YYYY-MM-DD, not {text!r}") from None


def _limit_argument(arguments: dict[str, Any]) -> int:
    value = arguments.get("limit")
    if value is None:
        return DEFAULT_LIMIT
    if isinstance(value, str) and value.strip().isdigit():
        value = int(value.strip())
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    if not isinstance(value, int) or isinstance(value, bool):
        raise ToolArgumentError(f"limit must be a whole number from 1 to {MAX_LIMIT}")
    return max(1, min(MAX_LIMIT, value))


def _choice_argument(arguments: dict[str, Any], name: str, choices: tuple[str, ...]) -> str | None:
    text = _text_argument(arguments, name)
    if text is None:
        return None
    if text.lower() not in choices:
        raise ToolArgumentError(f"{name} must be one of {', '.join(choices)}, not {text!r}")
    return text.lower()


def parse_arguments(raw: str | dict[str, Any] | None) -> EventQuery:
    """find_events' arguments, as the model sent them (a JSON object, as text
    or already parsed), checked. Raises ToolArgumentError saying what to fix."""
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        arguments: Any = {}
    elif isinstance(raw, str):
        try:
            arguments = json.loads(raw)
        except ValueError:
            raise ToolArgumentError("the arguments must be a JSON object") from None
    else:
        arguments = raw
    if not isinstance(arguments, dict):
        raise ToolArgumentError("the arguments must be a JSON object")
    subject = _text_argument(arguments, "query")
    query = EventQuery(
        query=subject[:MAX_QUERY_CHARS].strip() if subject else None,
        direction=_choice_argument(arguments, "direction", DIRECTIONS) or UPCOMING,
        start=_date_argument(arguments, "start"),
        end=_date_argument(arguments, "end"),
        kind=_choice_argument(arguments, "kind", KINDS),
        limit=_limit_argument(arguments),
    )
    if query.start and query.end and query.start > query.end:
        raise ToolArgumentError("start must not be after end")
    return query


def _string(item: dict[str, Any], key: str) -> str:
    value = item.get(key)
    if isinstance(value, int | float) and not isinstance(value, bool):
        return str(value)
    return value.strip() if isinstance(value, str) else ""


def _local_time(text: str, tz: ZoneInfo) -> datetime | None:
    try:
        moment = datetime.fromisoformat(text)
    except ValueError:
        return None
    return moment.astimezone(tz) if moment.tzinfo else moment.replace(tzinfo=tz)


def when_text(item: dict[str, Any], tz: ZoneInfo) -> str:
    """When an occurrence is: EventManager's own words if it gave them,
    else worked out here from starts_at and ends_at."""
    given = _string(item, "when_text")
    if given:
        return given
    starts = _local_time(_string(item, "starts_at"), tz)
    if starts is None:
        return _string(item, "starts_at") or "unknown time"
    text = format_now(starts).split(" (", 1)[0]
    ends = _local_time(_string(item, "ends_at"), tz)
    if ends is not None and ends > starts:
        end_text = format_now(ends).split(" (", 1)[0]
        same_day = ends.date() == starts.date()
        # "Saturday, December 12, 2026, 2:00 PM PST" -> "4:00 PM PST" on the same day.
        text += f" to {end_text.split(', ', 3)[3] if same_day else end_text}"
    return text


def _rsvp_text(rsvp: Any) -> str:
    if not isinstance(rsvp, dict) or not rsvp.get("enabled"):
        return ""
    capacity, left = rsvp.get("capacity"), rsvp.get("spots_left")
    if isinstance(capacity, int) and isinstance(left, int):
        return f"open, {left} of {capacity} spots left" if left > 0 else "full"
    return "open"


def occurrence_chunk(item: dict[str, Any], tz: ZoneInfo, fetched_at: datetime) -> ContextChunk:
    """One occurrence from EventManager as a source the model can cite."""
    title = _string(item, "title") or "Untitled event"
    lines = [title]
    when = when_text(item, tz)
    relative = _string(item, "relative_text")
    if not relative:
        ended = _local_time(_string(item, "ends_at") or _string(item, "starts_at"), tz)
        if ended is not None and ended < fetched_at:
            relative = "already over"
    lines.append(f"When: {when}{f' ({relative})' if relative else ''}")
    status = _string(item, "status") or "scheduled"
    status_text = _string(item, "status_text")
    lines.append(f"Status: {status}{f': {status_text}' if status_text else ''}")
    kind = _string(item, "kind")
    if kind and kind != "event":
        lines.append(f"Kind: {kind}")
    for label, key in (
        ("Equipment", "resource"),
        ("Where", "location"),
        ("Open to", "open_to"),
        ("Repeats", "recurrence_text"),
    ):
        value = _string(item, key)
        if value:
            lines.append(f"{label}: {value}")
    hosts = item.get("hosts")
    if isinstance(hosts, list):
        names = [name.strip() for name in hosts if isinstance(name, str) and name.strip()]
        if names:
            lines.append(f"Hosts: {', '.join(names)}")
    rsvp = _rsvp_text(item.get("rsvp"))
    if rsvp:
        lines.append(f"RSVP: {rsvp}")
    description = _string(item, "description")
    if description:
        if len(description) > DESCRIPTION_CHARS:
            description = description[:DESCRIPTION_CHARS].rstrip() + "…"
        lines.extend(["", description])
    metadata: dict[str, Any] = {
        "source": SOURCE_NAME,
        "title": title,
        "url": _string(item, "url"),
        "updated_at": fetched_at.isoformat(timespec="minutes"),
        "starts_at": _string(item, "starts_at"),
        "status": status,
        "tier": "member",
        "authority": 4,
    }
    if item.get("id") is not None:
        metadata["doc_id"] = f"occurrence-{_string(item, 'id')}"
    return ContextChunk(collection=SOURCE_NAME, score=1.0, text="\n".join(lines), metadata=metadata)


@dataclass(frozen=True, slots=True)
class EventsPage:
    """One answer from EventManager. more: it had entries past the limit."""

    occurrences: list[dict[str, Any]]
    more: bool = False


@dataclass(frozen=True, slots=True)
class Edge:
    """Where a cut-off page ended: the local date of its furthest entry
    (the latest upcoming, the earliest past), and whether every entry it
    gave with a date was on that day."""

    day: date
    whole_page: bool = False


@dataclass(frozen=True, slots=True)
class Found:
    """Occurrences for one find_events call. cut_off: for each direction
    (upcoming, past) where EventManager had more than it returned, where
    that page ended, or None if no entry gave a usable date."""

    chunks: list[ContextChunk]
    cut_off: Mapping[str, Edge | None] = field(default_factory=dict)


def page_edge(items: list[dict[str, Any]], direction: str, tz: ZoneInfo) -> Edge | None:
    """Where the next page of `direction` starts from: the earliest start
    among past entries, else the latest."""
    days = [
        moment.date()
        for item in items
        if (moment := _local_time(_string(item, "starts_at"), tz)) is not None
    ]
    if not days:
        return None
    day = min(days) if direction == PAST else max(days)
    return Edge(day, whole_page=all(other == day for other in days))


def _same_day(query: EventQuery, direction: str, day: date) -> str:
    """How to see the rest of one day that filled a page: the same search
    on just that day, with the most entries a call can give, else
    narrowed."""
    kept = [f"direction {direction}", f"start {day.isoformat()}", f"end {day.isoformat()}"]
    if query.query:
        kept.append(f"query {query.query!r}")
    if query.kind:
        kept.append(f"kind {query.kind}")
    if query.limit < MAX_LIMIT:
        how = f"call {TOOL_NAME} again with {', '.join(kept)} and limit {MAX_LIMIT}"
    else:
        narrower = "words to the query" if query.query else "a query"
        how = (
            f"call {TOOL_NAME} again with {', '.join(kept)}, adding {narrower} "
            "or a kind to narrow it"
        )
    return (
        f"All of these are on {day.isoformat()}, which may have more: to see the "
        f"rest of that day, {how}."
    )


def _more_in(query: EventQuery, direction: str, edge: Edge | None) -> str:
    """How to get the entries one direction left out, keeping the query's
    subject and whichever date bound it had on the far side. A page is
    the entries nearest one end, so the next one starts at the edge day
    (its entries on that day may come back again), or past it if the
    whole page was that one day, else the same page would come back."""
    which = "later" if direction == UPCOMING else "older"
    where = "between those dates" if query.bounded else "on the calendar"
    if edge is None:
        later = "after the last upcoming" if direction == UPCOMING else "before the earliest past"
        return (
            f"There are {which} entries {where}. To see them, call {TOOL_NAME} again "
            f"with start and end dates {later} one here."
        )
    header = f"There are {which} entries {where} than {edge.day.isoformat()}. "
    if not edge.whole_page:
        near = edge.day
    else:
        near = edge.day + timedelta(days=1 if direction == UPCOMING else -1)
        far = query.end if direction == UPCOMING else query.start
        beyond = far is not None and (near > far if direction == UPCOMING else near < far)
        if beyond:
            # That day is the end of the range: the rest is on it.
            return _same_day(query, direction, edge.day)
    if direction == UPCOMING:
        bounds = [f"start {near.isoformat()}"] + (
            [f"end {query.end.isoformat()}"] if query.end else []
        )
    else:
        bounds = ([f"start {query.start.isoformat()}"] if query.start else []) + [
            f"end {near.isoformat()}"
        ]
    if query.query:
        bounds.append(f"the same query {query.query!r}")
    if query.kind:
        bounds.append(f"kind {query.kind}")
    day = edge.day.isoformat()
    before = _same_day(query, direction, edge.day) + " " if edge.whole_page else ""
    repeat = "" if edge.whole_page else f" (entries on {day} may repeat)"
    return (
        f"{header}{before}To see the rest, call {TOOL_NAME} again with direction "
        f"{direction} and {' and '.join(bounds)}{repeat}."
    )


def more_note(query: EventQuery, cut_off: Mapping[str, Edge | None]) -> str:
    """What to tell the model when EventManager had more entries than it
    returned, so it looks again instead of taking these as all there is."""
    if not cut_off:
        return ""
    notes = [
        _more_in(query, direction, cut_off[direction])
        for direction in (PAST, UPCOMING)
        if direction in cut_off
    ]
    notes.append("Don't tell the member the calendar stops where these do.")
    return "\n\n" + " ".join(notes)


@dataclass(slots=True)
class EventsService:
    """Client for EventManager's occurrence query API."""

    base_url: str
    token: str | None = None
    timeout_seconds: float = 3.0

    @property
    def calendar_url(self) -> str:
        return f"{self.base_url.rstrip('/')}/calendar"

    async def find(self, query: EventQuery) -> EventsPage:
        """The occurrences EventManager returns for `query`, in its order,
        and whether it had more than the limit.

        Raises EventsRequestError if it refuses the query, EventsError if it
        can't be reached or answers with something unusable.
        """
        headers = {"Authorization": f"Bearer {self.token}"} if self.token else {}
        url = f"{self.base_url.rstrip('/')}{OCCURRENCES_PATH}"
        params = query.params()
        try:
            async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
                response = await client.get(url, params=params, headers=headers)
        except httpx.HTTPError as exc:
            debug.add(
                "events",
                f"EventManager request failed: {type(exc).__name__}",
                {"url": url, "params": params, "error": str(exc)},
            )
            raise EventsError(f"{type(exc).__name__}: {exc}") from exc
        _trace_answer(url, params, response)
        if response.status_code == 400:
            raise EventsRequestError(_error_message(response))
        if response.status_code >= 300:
            raise EventsError(f"HTTP {response.status_code}")
        try:
            payload = response.json()
        except ValueError as exc:
            raise EventsError("the answer is not JSON") from exc
        occurrences = payload.get("occurrences") if isinstance(payload, dict) else None
        if not isinstance(occurrences, list):
            raise EventsError("the answer has no occurrences list")
        return EventsPage(
            occurrences=[item for item in occurrences if isinstance(item, dict)],
            more=payload.get("more") is True,
        )


def _trace_answer(url: str, params: dict[str, str], response: httpx.Response) -> None:
    """Put EventManager's answer in the debug trace, as it came."""
    if not debug.enabled():
        return
    try:
        body: Any = response.json()
    except ValueError:
        body = debug.preview(response.text, 4000)
    count = (
        len(body["occurrences"])
        if isinstance(body, dict) and isinstance(body.get("occurrences"), list)
        else None
    )
    title = f"EventManager answered HTTP {response.status_code}"
    if count is not None:
        title += f" with {count} occurrences" + (", and has more" if body.get("more") else "")
    debug.add("events", title, {"url": url, "params": params, "response": body})


def _error_message(response: httpx.Response) -> str:
    try:
        payload = response.json()
    except ValueError:
        return "the request was refused"
    error = payload.get("error") if isinstance(payload, dict) else None
    return error.strip() if isinstance(error, str) and error.strip() else "the request was refused"


@dataclass(slots=True)
class EventsTool:
    """find_events for the chat's tool loop (llm.ToolRunner), and the
    prefetch used when the model can't call tools."""

    service: EventsService
    tz: ZoneInfo
    prefetch_limit: int = DEFAULT_LIMIT

    @property
    def definitions(self) -> list[dict[str, Any]]:
        return [FIND_EVENTS_TOOL]

    @property
    def prompt_rules(self) -> str:
        """Nothing more: llm.ANSWERING_RULES cover the calendar."""
        return ""

    def status_text(self, name: str) -> str:
        return CHECKING if name == TOOL_NAME else "Looking that up…"

    async def _ask(self, query: EventQuery) -> Found:
        """One request to EventManager; query.direction is upcoming or past."""
        started = perf_counter()
        page = await self.service.find(query)
        logger.info(
            "Events query %s returned=%d more=%s ms=%.1f",
            query.describe(),
            len(page.occurrences),
            page.more,
            (perf_counter() - started) * 1000.0,
        )
        fetched_at = datetime.now(self.tz)
        chunks = [occurrence_chunk(item, self.tz, fetched_at) for item in page.occurrences]
        if not page.more:
            return Found(chunks)
        return Found(
            chunks, {query.direction: page_edge(page.occurrences, query.direction, self.tz)}
        )

    async def _chunks(self, query: EventQuery) -> Found:
        """The occurrences for `query`. Direction any: the upcoming ones,
        soonest first, then the past ones, most recent first, up to the
        limit of each."""
        if query.direction != ANY:
            return await self._ask(query)
        if query.bounded:
            # Between two dates the direction only sets the order.
            return await self._ask(replace(query, direction=UPCOMING))
        upcoming = await self._ask(replace(query, direction=UPCOMING))
        past = await self._ask(replace(query, direction=PAST))
        return Found(upcoming.chunks + past.chunks, {**upcoming.cut_off, **past.cut_off})

    async def _widened(self, query: EventQuery) -> tuple[Found, str, EventQuery]:
        """What to offer when nothing matched query.query: the same subject
        in the other direction, else the nearest entries for the model to
        pick from. With the note that says which, and the query that found
        them (what any more-entries note must continue from)."""
        subject = query.query
        if not query.bounded and query.direction != ANY:
            other = PAST if query.direction == UPCOMING else UPCOMING
            flipped = replace(query, direction=other)
            found = await self._ask(flipped)
            if found.chunks:
                which, missing = (
                    ("most recent past", "upcoming") if other == PAST else ("upcoming", "past")
                )
                return (
                    found,
                    f"Nothing {missing} on the calendar matched {subject!r}. These are "
                    f"the {which} entries that do: say there is nothing {missing}, then "
                    "give these if they help.\n\n",
                    flipped,
                )
        # The words may not match the title; let the model pick instead.
        everything = replace(query, query=None, limit=MAX_LIMIT)
        found = await self._chunks(everything)
        entries = (
            "entries between those dates"
            if query.bounded
            else f"nearest {WINDOW_WORDS[query.direction]} entries"
        )
        return (
            found,
            f"Nothing on the calendar matched {subject!r} by name. These are the "
            f"{entries}: use the ones that are about it, or say none are.\n\n",
            everything,
        )

    async def run(self, name: str, arguments: str, first_id: int) -> ToolOutcome:
        """Run one tool call. Never raises: problems become text the model
        reads, so it can fix its arguments or tell the member."""
        debug.add("tool", f"The model called {name}", {"arguments": arguments})
        outcome = await self._run(name, arguments, first_id)
        debug.add(
            "tool",
            f"{name} gave the model {len(outcome.chunks)} sources, numbered from {first_id}",
            {"text": outcome.text},
        )
        return outcome

    async def _run(self, name: str, arguments: str, first_id: int) -> ToolOutcome:
        if name != TOOL_NAME:
            return ToolOutcome(f"There is no tool named {name!r}; the only tool is {TOOL_NAME}.")
        try:
            query = parse_arguments(arguments)
        except ToolArgumentError as exc:
            return ToolOutcome(f"Invalid arguments: {exc}. Call {TOOL_NAME} again, fixed.")
        note = ""
        try:
            found = await self._chunks(query)
            if not found.chunks and query.query:
                found, note, query = await self._widened(query)
        except EventsRequestError as exc:
            return ToolOutcome(f"The calendar refused the query: {exc}. Fix it and try again.")
        except EventsError as exc:
            logger.warning("Events query failed: %s", exc)
            return ToolOutcome(
                "The events calendar could not be reached, so no event times are "
                f"available. Say so, and point the member to {self.service.calendar_url}"
            )
        if not found.chunks:
            return ToolOutcome(
                "No calendar entries matched. Say so; don't guess dates. The full "
                f"calendar is at {self.service.calendar_url}"
            )
        sources = "\n\n".join(
            format_source(number, chunk)
            for number, chunk in enumerate(found.chunks, start=first_id)
        )
        return ToolOutcome(note + sources + more_note(query, found.cut_off), found.chunks)

    async def prefetch(self, question: str = "") -> list[ContextChunk]:
        """The next few occurrences, for a model that doesn't call tools;
        the most recent past ones too if `question` is about the past.
        Empty if EventManager can't be reached."""
        direction = ANY if is_about_the_past(question) else UPCOMING
        try:
            found = await self._chunks(EventQuery(direction=direction, limit=self.prefetch_limit))
            return found.chunks
        except EventsError as exc:
            logger.warning("Prefetching events failed: %s", exc)
            return []
