"""The parts inventory in Part-DB, as the model's find_parts tool.

Part-DB (https://docs.part-db.de/) has a built-in MCP server at
{PARTDB_URL}/mcp: JSON-RPC over the "Streamable HTTP" transport, with an
API token. Only its read-only search_parts tool is called, and never with
anything but the search words; the model is not offered Part-DB's own
tools, some of which change the inventory. Each part found becomes a
numbered source, so the model cites it like any other.
"""

import asyncio
import json
import logging
import re
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime
from time import perf_counter

# Any: the tool's arguments and Part-DB's answers are untyped JSON.
from typing import Any
from zoneinfo import ZoneInfo

import httpx

from chat_hacksman import __version__, debug
from chat_hacksman.llm import ToolOutcome, format_source
from chat_hacksman.models import ContextChunk

logger = logging.getLogger(__name__)

TOOL_NAME = "find_parts"
SEARCH_TOOL = "search_parts"
MCP_PATH = "/mcp"
# The newest MCP version with sessions that Part-DB has had since 2.14.
PROTOCOL_VERSION = "2025-06-18"
SOURCE_NAME = "parts inventory"
CHECKING = "Checking the parts inventory…"

MAX_LIMIT = 25
DEFAULT_LIMIT = 10
MAX_QUERY_CHARS = 200
# Part-DB splits a search into at most five words.
MAX_WORDS = 5
# Longest description and comment kept per part.
TEXT_CHARS = 400
# Stock lots listed per part.
MAX_LOTS = 8
# Seconds for the goodbye that ends a session; it is only a courtesy.
CLOSE_TIMEOUT_SECONDS = 2.0
# Parts of an answer shown in a debug trace.
TRACED_PARTS = 20

FIND_PARTS_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": (
            "Search the space's parts inventory (Part-DB): electronic components, "
            "modules, connectors, hardware and other stocked parts, with how many "
            "there are and where each is kept. Use it for any question about "
            "whether the space has a part, how many, where it is, or which parts "
            "are on hand for a project. Each part comes back as a numbered source "
            "to cite."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": (
                        "One to three words that identify one kind of part: a part "
                        "number ('NE555'), a value and type ('10k resistor'), a type "
                        "('ESP32'), a package ('0603 capacitor') or a storage "
                        "location's name. Every word must match, so leave out words "
                        "like 'any', 'part' or 'spare'. Search for different parts "
                        "in separate calls."
                    ),
                },
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": MAX_LIMIT,
                    "description": f"How many to return, 1-{MAX_LIMIT}; default {DEFAULT_LIMIT}.",
                },
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
}

PROMPT_RULES = f"""\
Rules for the parts inventory:
- The space's stock of electronic components and other parts is in its \
Part-DB inventory, which is not among the sources below. Before answering \
whether the space has a part, how many there are, where it is kept, or which \
parts are on hand for a project, call {TOOL_NAME}, once for each kind of part. \
Don't say a part isn't there, or that you can't find it, without looking.
- Don't use it for books, tools, machines, rooms or events.
- The search matches parts of words, so check that a part really is what was \
asked for (110k is not 10k) and leave out those that aren't.
- For each part give its name, how many are in stock and its storage location, \
exactly as recorded, with its citation. Never guess a quantity, a location, or \
a specification the inventory doesn't give.
- Stock 0 means the part is listed but there are none left; unknown stock means \
nobody counted. Counts can be out of date, so suggest checking the location.
- If nothing matches, say the part isn't in the inventory, which doesn't prove \
the space has none. Offer a listed alternative only if it would really do, and \
say how it differs."""


class PartDbError(RuntimeError):
    """Part-DB couldn't be reached, refused, or gave an unusable answer."""


class ToolArgumentError(ValueError):
    """The model's arguments to find_parts are unusable; the message says why."""


@dataclass(frozen=True, slots=True)
class PartQuery:
    query: str
    limit: int = DEFAULT_LIMIT


def parse_arguments(raw: str) -> PartQuery:
    """find_parts' arguments (a JSON object, as text), checked. Raises
    ToolArgumentError saying what to fix."""
    try:
        arguments = json.loads(raw) if raw.strip() else {}
    except ValueError:
        raise ToolArgumentError("the arguments must be a JSON object") from None
    if not isinstance(arguments, dict):
        raise ToolArgumentError("the arguments must be a JSON object")
    query = arguments.get("query")
    if isinstance(query, int | float) and not isinstance(query, bool):
        query = str(query)  # A part number such as 7805.
    if not isinstance(query, str) or not query.strip():
        raise ToolArgumentError("query must say which part to look for")
    limit = arguments.get("limit")
    if isinstance(limit, str) and limit.strip().isdecimal():
        limit = int(limit.strip())
    if isinstance(limit, float) and limit.is_integer():
        limit = int(limit)
    if limit is None:
        limit = DEFAULT_LIMIT
    if not isinstance(limit, int) or isinstance(limit, bool):
        raise ToolArgumentError(f"limit must be a whole number from 1 to {MAX_LIMIT}")
    return PartQuery(query.strip()[:MAX_QUERY_CHARS].strip(), max(1, min(MAX_LIMIT, limit)))


# Plurals whose singular changes: what the two have in common. Not a rule
# for every "-ves": "val" for valves would find every "value".
IRREGULAR_STEMS = {"axes": "ax", "shelves": "shel", "knives": "kni"}


def stem(word: str) -> str:
    """A word without its English plural ending. Part-DB finds words
    inside longer ones, so the shorter form finds both."""
    lower = word.lower()
    if not word.isalpha() or len(word) <= 3 or not lower.endswith("s") or lower.endswith("ss"):
        return word
    if lower in IRREGULAR_STEMS:
        return IRREGULAR_STEMS[lower]
    if lower.endswith("ies") and len(word) > 5:
        return word[:-3]
    if lower.endswith(("ches", "shes", "xes", "ses", "zes")) and len(word) > 4:
        # lenses -> lens; fuses -> fus, which is in "fuse" too.
        return word[:-2]
    return word[:-1]


def search_words(query: str) -> list[str]:
    """The words to search for: without quotes and commas, singular, once each."""
    # Part-DB treats "+" as a space.
    words = re.split(r"[\s,;+\"“”]+", query)
    return list(dict.fromkeys(stem(word) for word in words if word))[:MAX_WORDS]


def _string(item: Any, key: str) -> str:
    value = item.get(key) if isinstance(item, dict) else None
    if isinstance(value, int | float) and not isinstance(value, bool):
        return _number(value)
    return value.strip() if isinstance(value, str) else ""


def _number(value: float) -> str:
    return str(int(value)) if float(value).is_integer() else f"{value:.6g}"


def _amount(item: dict[str, Any], key: str) -> float | None:
    value = item.get(key)
    if isinstance(value, int | float) and not isinstance(value, bool):
        return float(value)
    return None


def _name(item: dict[str, Any], key: str) -> str:
    """A linked category, footprint...: its full path, else its name."""
    linked = item.get(key)
    return _string(linked, "full_path") or _string(linked, "name")


def _cut(text: str) -> str:
    return text if len(text) <= TEXT_CHARS else text[:TEXT_CHARS].rstrip() + "…"


def _lots(part: dict[str, Any]) -> list[dict[str, Any]]:
    lots = part.get("partLots")
    return [lot for lot in lots if isinstance(lot, dict)] if isinstance(lots, list) else []


def stock_text(part: dict[str, Any]) -> str:
    """How many there are in all."""
    total = _amount(part, "total_instock")
    uncounted = any(lot.get("instock_unknown") is True for lot in _lots(part))
    unit = _string(part.get("partUnit"), "unit") or _string(part.get("partUnit"), "name")
    if total is None or (uncounted and total <= 0):
        return "unknown (not counted)"
    text = f"{_number(total)}{f' {unit}' if unit else ''}"
    if uncounted:
        return f"at least {text} (some not counted)"
    return text if total > 0 else f"{text} (none left)"


def _lot_text(lot: dict[str, Any]) -> str:
    amount = _amount(lot, "amount")
    uncounted = lot.get("instock_unknown") is True
    count = "uncounted" if uncounted or amount is None else _number(amount)
    text = f"{_name(lot, 'storage_location') or 'no location recorded'}: {count}"
    details = [_string(lot, "description")]
    expires = _string(lot, "expiration_date")
    if expires:
        details.append(f"expires {expires[:10]}")
    extra = ", ".join(detail for detail in details if detail)
    return f"{text} ({extra})" if extra else text


def part_chunk(part: dict[str, Any], base_url: str, fetched_at: datetime) -> ContextChunk:
    """One part from Part-DB as a source the model can cite."""
    title = _string(part, "name") or "Unnamed part"
    lines = [title]
    description = _string(part, "description")
    if description:
        lines.append(_cut(description))
    lines.append(f"In stock: {stock_text(part)}")
    lots = _lots(part)
    if lots:
        lines.append("Storage locations:")
        lines.extend(f"- {_lot_text(lot)}" for lot in lots[:MAX_LOTS])
        if len(lots) > MAX_LOTS:
            lines.append(f"- and {len(lots) - MAX_LOTS} more")
    else:
        lines.append("Storage locations: none recorded")
    for label, value in (
        ("Category", _name(part, "category")),
        ("Footprint", _name(part, "footprint")),
        ("Manufacturer", _name(part, "manufacturer")),
        ("Manufacturer part number", _string(part, "manufacturer_product_number")),
        ("Manufacturer page", _string(part, "manufacturer_product_url")),
        ("Internal part number", _string(part, "ipn")),
        ("Tags", _string(part, "tags")),
        ("Notes", _cut(_string(part, "comment"))),
    ):
        if value:
            lines.append(f"{label}: {value}")
    part_id = _string(part, "id")
    metadata: dict[str, Any] = {
        "source": SOURCE_NAME,
        "title": title,
        # Without a language, Part-DB redirects to the reader's own.
        "url": f"{base_url}/part/{part_id}/info" if part_id else "",
        "updated_at": fetched_at.isoformat(timespec="minutes"),
        "tier": "member",
        "authority": 4,
        "storage_locations": [
            name for lot in lots[:MAX_LOTS] if (name := _name(lot, "storage_location"))
        ],
    }
    if part_id:
        metadata["doc_id"] = f"part-{part_id}"
    return ContextChunk(collection=SOURCE_NAME, score=1.0, text="\n".join(lines), metadata=metadata)


def _in_stock(part: dict[str, Any]) -> bool:
    return (_amount(part, "total_instock") or 0) > 0 or any(
        lot.get("instock_unknown") is True for lot in _lots(part)
    )


def _whole_words(text: str, words: list[str]) -> int:
    """How many of the words start a word of text, so 10k doesn't count in 110k."""
    return sum(
        re.search(rf"(?<![a-z0-9.]){re.escape(word.lower())}", text.lower()) is not None
        for word in words
    )


def rank(
    parts: list[dict[str, Any]], words: list[str], matched: dict[str, int] | None = None
) -> list[dict[str, Any]]:
    """The parts, best first; Part-DB returns them in no useful order. By
    how many of the words found them (`matched`, by part id, when that
    differs), whether the words are whole there, whether they are in the
    name, then those in stock, then by name."""

    def key(part: dict[str, Any]) -> tuple[int, int, int, bool, str]:
        name = _string(part, "name")
        everything = " ".join(
            [
                name,
                *(_string(part, k) for k in ("description", "tags", "ipn", "comment")),
                _string(part, "manufacturer_product_number"),
                *(_name(part, k) for k in ("category", "footprint", "manufacturer")),
                *(_name(lot, "storage_location") for lot in _lots(part)),
            ]
        )
        return (
            -(matched or {}).get(_string(part, "id"), 0),
            -_whole_words(everything, words),
            -_whole_words(name, words),
            not _in_stock(part),
            name.lower(),
        )

    return sorted(parts, key=key)


def _message(response: httpx.Response, request_id: int) -> dict[str, Any]:
    """The JSON-RPC response to request_id, from a JSON body or a stream
    of server-sent events. Raises PartDbError if there is none."""
    texts = [response.text]
    if response.headers.get("content-type", "").lower().startswith("text/event-stream"):
        events = re.split(r"\r?\n\r?\n", response.text)
        texts = [
            "\n".join(
                line[5:].removeprefix(" ")
                for line in event.splitlines()
                if line.startswith("data:")
            )
            for event in events
        ]
    for text in texts:
        try:
            message = json.loads(text)
        except ValueError:
            continue
        if isinstance(message, dict) and message.get("id") == request_id:
            return message
    raise PartDbError("the answer is not an MCP response")


def _parts_in(result: Any) -> list[dict[str, Any]]:
    """The parts in a search_parts result: a JSON-LD collection, in
    structuredContent and again as text."""
    if not isinstance(result, dict):
        raise PartDbError("the answer has no result")
    content = result.get("content")
    texts = [
        item["text"]
        for item in (content if isinstance(content, list) else [])
        if isinstance(item, dict) and isinstance(item.get("text"), str)
    ]
    if result.get("isError") is True:
        raise PartDbError(f"{SEARCH_TOOL} failed: {' '.join(texts)[:300]}")
    payloads: list[Any] = [result.get("structuredContent")]
    for text in texts:
        try:
            payloads.append(json.loads(text))
        except ValueError:
            continue
    for payload in payloads:
        members = payload
        if isinstance(payload, dict):
            members = payload.get("hydra:member", payload.get("member"))
        if isinstance(members, list):
            return [part for part in members if isinstance(part, dict)]
    raise PartDbError("the answer has no list of parts")


@dataclass(slots=True)
class PartDbSession:
    """One MCP session with Part-DB."""

    client: httpx.AsyncClient
    url: str
    headers: dict[str, str]
    last_id: int = 0

    async def _post(self, body: dict[str, Any]) -> httpx.Response:
        try:
            response = await self.client.post(self.url, json=body, headers=self.headers)
        except httpx.HTTPError as exc:
            raise PartDbError(f"{type(exc).__name__}: {exc}") from exc
        if response.status_code >= 300:
            hint = {
                401: " (is PARTDB_API_TOKEN right?)",
                403: " (does the token's user have the MCP permission?)",
                503: " (is the MCP endpoint enabled in Part-DB?)",
            }.get(response.status_code, "")
            raise PartDbError(f"HTTP {response.status_code}{hint}")
        return response

    async def _request(self, method: str, params: dict[str, Any]) -> tuple[Any, httpx.Response]:
        self.last_id += 1
        response = await self._post(
            {"jsonrpc": "2.0", "id": self.last_id, "method": method, "params": params}
        )
        message = _message(response, self.last_id)
        error = message.get("error")
        if error is not None:
            raise PartDbError(f"{method} failed: {_string(error, 'message') or error}")
        return message.get("result"), response

    async def open(self) -> None:
        result, response = await self._request(
            "initialize",
            {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "chat-hacksman", "version": __version__},
            },
        )
        session_id = response.headers.get("mcp-session-id")
        if session_id:
            self.headers["Mcp-Session-Id"] = session_id
        self.headers["MCP-Protocol-Version"] = (
            _string(result, "protocolVersion") or PROTOCOL_VERSION
        )
        await self._post({"jsonrpc": "2.0", "method": "notifications/initialized"})

    async def close(self) -> None:
        """Tell Part-DB the session is over; if that fails it expires."""
        if "Mcp-Session-Id" not in self.headers:
            return
        try:
            async with asyncio.timeout(CLOSE_TIMEOUT_SECONDS):
                await self.client.delete(self.url, headers=self.headers)
        except (httpx.HTTPError, TimeoutError) as exc:
            logger.debug("Ending the Part-DB session failed: %s", type(exc).__name__)

    async def search(self, words: list[str]) -> list[dict[str, Any]]:
        """Every part in which each word appears in some field."""
        arguments = {
            "keyword": " ".join(words),
            # Each word on its own, not the whole text as one string.
            "extensive": True,
            # Fields Part-DB doesn't search unless asked.
            "manufacturer": True,
            "footprint": True,
        }
        started = perf_counter()
        result, _ = await self._request("tools/call", {"name": SEARCH_TOOL, "arguments": arguments})
        parts = _parts_in(result)
        logger.info(
            "Part-DB search %r returned=%d ms=%.1f",
            arguments["keyword"],
            len(parts),
            (perf_counter() - started) * 1000.0,
        )
        debug.add(
            "parts",
            f"Part-DB answered with {len(parts)} parts"
            + (f" (the first {TRACED_PARTS} are shown)" if len(parts) > TRACED_PARTS else ""),
            {"url": self.url, "arguments": arguments, "parts": parts[:TRACED_PARTS]},
        )
        return parts


@dataclass(frozen=True, slots=True)
class FoundParts:
    """Parts for one search, best first. partial: none had every word, so
    these have only some of them."""

    parts: list[dict[str, Any]]
    partial: bool = False


@dataclass(slots=True)
class PartDbService:
    """Client for the search in Part-DB's MCP server."""

    base_url: str
    token: str | None = field(default=None, repr=False)
    # For a whole lookup, however many requests it takes.
    timeout_seconds: float = 10.0

    @asynccontextmanager
    async def _session(self) -> AsyncIterator[PartDbSession]:
        """An open session, with the lookup's time limit on opening and
        using it. Closing it is outside the limit, so a slow goodbye can't
        throw away an answer that came in time."""
        headers = {"Accept": "application/json, text/event-stream"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
            session = PartDbSession(client, f"{self.base_url}{MCP_PATH}", headers)
            try:
                async with asyncio.timeout(self.timeout_seconds):
                    await session.open()
                    yield session
            finally:
                await session.close()

    async def find(self, words: list[str]) -> FoundParts:
        """The parts with every word, else those with some of them. Raises
        PartDbError if Part-DB can't be asked."""
        try:
            async with self._session() as session:
                parts = await session.search(words)
                if parts or len(words) < 2:
                    return FoundParts(rank(parts, words))
                found: dict[str, dict[str, Any]] = {}
                matched: dict[str, int] = {}
                for word in words:
                    if len(word) < 2:
                        continue  # One letter is in nearly every part.
                    for part in await session.search([word]):
                        part_id = _string(part, "id")
                        found[part_id] = part
                        matched[part_id] = matched.get(part_id, 0) + 1
                return FoundParts(rank(list(found.values()), words, matched), partial=True)
        except TimeoutError as exc:
            raise PartDbError(f"no answer in {self.timeout_seconds:g} seconds") from exc


@dataclass(slots=True)
class PartsTool:
    """find_parts for the chat's tool loop (llm.ToolRunner)."""

    service: PartDbService
    tz: ZoneInfo

    @property
    def definitions(self) -> list[dict[str, Any]]:
        return [FIND_PARTS_TOOL]

    @property
    def prompt_rules(self) -> str:
        return PROMPT_RULES

    def status_text(self, name: str) -> str:
        return CHECKING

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
            words = search_words(query.query)
            if not words:
                raise ToolArgumentError("query must say which part to look for")
        except ToolArgumentError as exc:
            return ToolOutcome(f"Invalid arguments: {exc}. Call {TOOL_NAME} again, fixed.")
        try:
            found = await self.service.find(words)
        except PartDbError as exc:
            logger.warning("Part-DB search failed: %s", exc)
            debug.add("parts", "The Part-DB search failed", {"error": str(exc)})
            return ToolOutcome(
                "The parts inventory could not be reached, so whether the space has "
                "this part is not known. Say so, and point the member to "
                f"{self.service.base_url}"
            )
        if not found.parts:
            return ToolOutcome(
                f"No part in the inventory matches {query.query!r}. If the part has "
                "another common name or number, search for that; otherwise say it "
                "isn't in the inventory."
            )
        fetched_at = datetime.now(self.tz)
        shown = found.parts[: query.limit]
        chunks = [part_chunk(part, self.service.base_url, fetched_at) for part in shown]
        notes = []
        if found.partial:
            notes.append(
                f"No part matches all of {query.query!r}. These match only some of the "
                "words: use one only if it really is what was asked for, else say it "
                "isn't in the inventory."
            )
        if len(found.parts) > len(shown):
            notes.append(
                f"{len(found.parts)} parts matched; these are the first {len(shown)}. "
                "Say there are more, or search again with a more specific query."
            )
        sources = [
            format_source(number, chunk) for number, chunk in enumerate(chunks, start=first_id)
        ]
        return ToolOutcome("\n\n".join([*notes, *sources]), chunks)

    async def prefetch(self, question: str = "") -> list[ContextChunk]:
        """Nothing: a whole question is no use as an inventory search, so
        parts need a model that can call tools."""
        return []
