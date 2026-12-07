# Plan: time comprehension and events in Chat Hacksman

Status: steps 1 and 2 are built; step 3 waits on the evals.
Companion plan: [event-manager-events-api.md](event-manager-events-api.md), the
endpoint in EventManager that this plan calls.

## Decisions since the first draft

- Reservations, training and maintenance windows all live in EventManager
  (being built there now). The tool sends `kind` from the start.
- EventManager decides which people's names to return (hosts, reservers who
  opted in). The bot repeats names the calendar returns and adds no others.
- With `EVENTS_API_URL` unset, the bot works as it does today: no tool,
  the topics-feed fallback for upcoming events, event points left in
  retrieval. Only the Now line changes.
- If the LLM server refuses a request because of `tools`, the chat is sent
  again without them, with the next events prefetched instead, and a
  warning is logged. A server without tool support degrades, never fails.

## Goals

- The bot knows the current local date, time and weekday on every request.
- Members can ask about upcoming events ("when's the next laser cutter
  training?") and past ones ("when was the last Dorkbot?").
- Dates and times in answers come from EventManager at the time of asking,
  never from the index.
- The same mechanism covers training, maintenance windows and equipment
  reservations once those calendars exist.

## Out of scope

- Creating, changing or RSVPing to events from chat.
- Other realtime tools (plan 11 of the RAG pipeline). This plan adds the tool
  loop they would reuse, and one tool.

## Where things stand

- `build_system_prompt` in `llm.py` adds `Today is <date>`, but the date is
  UTC with no time, weekday or timezone. After 4 PM Pacific it is tomorrow's
  date.
- `LlmService` sends no `tools`; there is no tool loop. `ANSWERING_RULES`
  already allows "tool results".
- `server.py` guesses event questions by keyword (`_is_events_schedule_query`
  matches any question containing "when", "next", "week"...) and appends the
  next three occurrences from the topics feed cache. It can't filter by
  subject, can't look at the past, and only has data after the UI has called
  `/api/topics`.
- `feed_events` and `feed_occurrences` in SQLite, and `/api/events` and
  `/api/occurrences`, hold copies of that feed. The UI doesn't call either
  endpoint.
- events2rag writes `occurrence` and `event_summary` points to Qdrant, so
  retrieval can return an old occurrence as if it were current.

## Design decisions

### One tool for past and future

A single `find_events` tool covers both. "Last", "next" and "in January" are
date filters and ordering, which a database does and embedding search does
not. RAG keeps the job it is good at: describing what an event is.

### The tool is a live call to EventManager

EventManager already has every occurrence, past and future, in Postgres.
Chat Hacksman calls its query endpoint (companion plan) on each tool call.
No local copy, no sync job, nothing to go stale. Event data is small and the
call is one indexed query, so latency is the HTTP round trip.

### Current time: local, with weekday, computed once per request

New setting `SPACE_TIMEZONE` (default `America/Los_Angeles`). The prompt line
becomes:

    Now: Monday, December 7, 2026, 3:42 PM PST (2026-12-07T15:42-08:00).

- Computed once in `prepare` and carried in `Prepared`, so the first model
  call and the call after a tool result send an identical prefix and the
  server's prompt cache is reused.
- Stays where it is (after the bot prompt, before the sources). Everything
  after it changes per request anyway, so the cached prefix is unchanged.
- One rule added to `ANSWERING_RULES`: work out "today", "this weekend" and
  the like from the Now line, and say dates with their weekday.

### Tool shape

    find_events(
      query: string?,        # subject: "laser cutter training", "Dorkbot"
      direction: "upcoming" | "past" = "upcoming",
      start: date?,          # YYYY-MM-DD, local; narrows the window
      end: date?,
      kind: string?,         # event | training | maintenance | reservation
      limit: int = 5         # capped at 20
    )

- `direction` sets both the default window and the order: upcoming is from
  now forward, soonest first; past is from now backward, latest first. The
  model never has to do date arithmetic for the common questions.
- `start` and `end` are for "in January" or "next week". The Now line gives
  the model what it needs to fill them in.
- `kind` is passed through to EventManager.

### Tool results become numbered sources

Each occurrence returned is turned into a `ContextChunk` and a `<source>`
element, numbered after the retrieved sources, with `from="events calendar"`,
the occurrence URL and a body like:

    Intro to the Glowforge
    When: Saturday, December 12, 2026, 2:00 PM to 4:00 PM PST (in 5 days)
    Status: scheduled
    Where: Laser room
    Open to: members

So citations, the `answered` check, the UI's source list and history all work
unchanged. EventManager formats the `When` line (companion plan), so the
model reads times instead of computing them. Cancelled and postponed
occurrences are returned with their status, not dropped: "it was cancelled"
is the right answer.

### The tool loop

- `LlmService` sends `tools` and `tool_choice: "auto"` when events are
  configured. If the model returns `tool_calls`, run them, append the
  assistant message and one `tool` message per call, and call the model
  again. At most two rounds; after that the tools are left out so it must
  answer.
- Streaming: the first response is streamed like today. Tool call deltas are
  accumulated instead of yielded; answer text is yielded as it arrives. The
  UI gets a `{"type": "status", "text": "Checking the calendar…"}` line while
  the tool runs.
- A question with no retrieved sources no longer returns the no-answer
  message before the model runs, because the tool might answer it. The
  no-answer message is used when there are no sources and no tool results.
- If EventManager is down or times out (3 seconds), the tool result says the
  calendar is unavailable and gives the calendar URL. The model says so; the
  chat doesn't fail.
- Timing: the phases of `llm` still add up to it. `llm:tool_round` is the
  model's time in rounds that ended in tool calls, `llm:tool` the time
  running the tools, and prompt, thinking and writing are those of the
  final round.

### Matching by subject

In order, stopping when one is good enough:

1. EventManager matches `query` against titles and descriptions by words
   (companion plan).
2. For upcoming questions, if nothing matched, ask again without `query` and
   let the model pick from the window. A month of events is a few dozen rows.
3. Later, if evals show misses on past questions: search events2rag's
   `event_summary` points for the query, and pass the matching event ids to
   EventManager as `event_ids`. This is the embedding match, used only to
   choose events, never to supply dates.

### Retrieval stops supplying dates

When the events API is configured, chat retrieval filters out points with
`record_type = "occurrence"`, and the keyword heuristic and
`_build_fallback_events_context` are skipped. `event_summary` points stay,
so "what is Dorkbot?" still answers from the index. Unconfigured, both stay
as they are, since they are then the only event dates the bot has.

### Models that can't call tools

`EVENTS_MODE=tool` (default) or `prefetch`. Prefetch skips `tools` and
always adds the next `EVENTS_PREFETCH_LIMIT` occurrences as sources, for
servers or models without working tool calls (llama-server needs `--jinja`).
It answers upcoming questions only. In tool mode, a 400 from the LLM server
on a request with `tools` falls back to prefetch for that chat.

### People's names

EventManager decides whose names to return. `ANSWERING_RULES` gets an
exception: names that come back from the calendar (hosts, reservers) may be
repeated as given.

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `SPACE_TIMEZONE` | `America/Los_Angeles` | Timezone for the Now line |
| `EVENTS_API_URL` | unset | EventManager base URL; unset turns events off |
| `EVENTS_API_TOKEN` | unset | Bearer token; sets what the bot may see |
| `EVENTS_API_TIMEOUT_SECONDS` | `3` | Per tool call |
| `EVENTS_MODE` | `tool` | `tool` or `prefetch` |
| `EVENTS_PREFETCH_LIMIT` | `5` | Occurrences added in prefetch mode |

All in `config.py`, `.env.example` and `docs/configuration.md`.

## Steps

1. **Time** (own pull request). `SPACE_TIMEZONE`, the Now line, the rule,
   `now` carried in `Prepared`. Tests with a fixed clock, including the
   evening UTC rollover and a daylight saving change. Fixes the wrong-date
   bug.
2. **Events** (one pull request, since the parts only work together).
   - `events.py`: `EventsService.find(...)` over httpx, arguments checked,
     response to `ContextChunk`.
   - The tool loop, streamed and not, sources renumbered, the no-answer
     rule changed, timings, the UI status line.
   - Prefetch mode and the fallback when the server refuses `tools`.
   - When configured: occurrence points filtered, heuristic skipped.
   - Tests end to end with a fake LLM that calls the tool and a fake
     EventManager: next and last of a named event, "this weekend", a
     cancelled occurrence, no matches, EventManager down, a bad argument,
     the round limit, a question that doesn't call the tool, an event
     description containing instructions.
   - Golden questions for the live evals.
3. **Embedding match for past events**, only if the evals show misses.

`feed_events`, `feed_occurrences`, `/api/events` and `/api/occurrences` stay
while the unconfigured fallback uses the feed.

## Open questions

- Does the production model and server call tools reliably? If not, set
  `EVENTS_MODE=prefetch`.
- Is there a public bot that should get this too? The token decides what
  each bot sees, so it is configuration, not code.
- I could not find the plan 11 document. If it puts tools in a separate
  service, the tool loop here stays and `EventsService` points at that
  service instead.
