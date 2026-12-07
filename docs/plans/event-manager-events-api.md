# Plan: event query API in EventManager

Status: proposed. Written against EventManager v0.34.4. This file is meant to
be copied to `EventManager/docs/EVENT_QUERY_API_PLAN.md`.

Decided since the first draft: reservations, training and maintenance live
in EventManager and are being built there now, so `kind` belongs in the
first version of this endpoint. EventManager alone decides which people's
names a response carries; Chat Hacksman repeats what it is given.
Caller: Chat Hacksman's `find_events` tool; see
[time-and-events.md](time-and-events.md).

## Goals

- One read-only JSON endpoint that answers "which occurrences match this
  subject in this time window", past or future.
- Answers ready for a language model: local times already written out with
  weekdays, status in words, one flat record per occurrence.
- The caller's token decides what it may see. The caller can't ask for more.
- Room for training, maintenance and reservations without a new endpoint.

## Out of scope

- Writes of any kind.
- An MCP server. The model's tool definition lives in the chat app, which
  calls this endpoint over HTTP. MCP can wrap it later if another client
  wants it.
- Embedding search inside EventManager. The caller can narrow by
  `event_ids` it found elsewhere.

## Why not `/events.json`

It returns every occurrence that has not ended and nothing that has, takes
no filters, and masks by "public or not" with no member level. It stays as
it is for the signs and events2rag.

## Endpoint

    GET /api/v1/occurrences
    Authorization: Bearer <token>

| Parameter | Default | Meaning |
|---|---|---|
| `direction` | `upcoming` | `upcoming`: not yet ended, soonest first. `past`: ended, latest first |
| `start` | none | Local date `YYYY-MM-DD`; occurrences on or after it |
| `end` | none | Local date; occurrences on or before it |
| `q` | none | Subject words, matched against title and description |
| `kind` | none | `event`, `training`, `maintenance`, `reservation` |
| `resource` | none | Equipment slug, such as `laser-cutter` |
| `event_ids` | none | Comma-separated event ids; only these events |
| `limit` | `5` | 1 to 20 |

- Dates are read in the app timezone (`TZ`, `America/Los_Angeles`).
- With `start` and `end` both given, `direction` only sets the order.
- A bad parameter is a 400 with `{"error": "..."}` saying which one, so the
  model can correct itself.

### Response

    {
      "now": "2026-12-07T15:42:00-08:00",
      "timezone": "America/Los_Angeles",
      "count": 1,
      "more": false,
      "occurrences": [
        {
          "id": 4211,
          "event_id": 37,
          "title": "Intro to the Glowforge",
          "kind": "training",
          "resource": "laser-cutter",
          "starts_at": "2026-12-12T14:00:00-08:00",
          "ends_at": "2026-12-12T16:00:00-08:00",
          "when_text": "Saturday, December 12, 2026, 2:00 PM to 4:00 PM PST",
          "relative_text": "in 5 days",
          "status": "scheduled",
          "status_text": null,
          "location": "Laser room",
          "open_to": "members",
          "hosts": ["Sam"],
          "recurrence_text": "Second Saturday of every month",
          "rsvp": {"enabled": true, "capacity": 6, "spots_left": 2},
          "description": "Safety, focus, materials...",
          "url": "https://events.example.org/occurrences/intro-glowforge-2026-12-12"
        }
      ]
    }

- `status` is `scheduled`, `in_progress`, `cancelled`, `postponed` or
  `relocated`. `status_text` carries the reason, new date or new place.
  Cancelled and postponed occurrences are returned, not hidden.
- `description` is plain text (`HtmlToPlainText`), the occurrence's custom
  description if it has one, cut to 500 characters.
- `more` is true when the limit cut the list.
- No banner or image fields.

## Design decisions

### Tokens carry the audience

Two environment variables, each optional: `QUERY_API_TOKEN_PUBLIC` and
`QUERY_API_TOKEN_MEMBERS`. Neither set: the endpoint is 404. The check
copies `MetricsController#require_token`: header only, never a query
parameter, compared in constant time.

| Token | Sees in full | Sees masked | Never sees |
|---|---|---|---|
| public | `visibility: public` | members and private: "Private event", times only | drafts, deleted |
| members | public and members | private: "Private event", times only | drafts, deleted |

Masked rows keep their times because "the space is booked then" is useful
and already public in `/events.json`. Masked rows never match `q`.

### Subject matching

`q` is split into words. An occurrence matches when every word appears in
the event title, the event description or the occurrence's custom
description (`ILIKE`, using the existing trigram indexes). Results with all
words in the title sort first within the same start time only; time order
is otherwise kept, because the caller asked for "next" or "last".

No match is an empty list, not an error. The caller decides whether to
retry without `q`.

### Text for the model

`when_text` and `relative_text` are built here, in the app timezone, so
every caller gets the same wording and no model has to work out a weekday.
`recurrence_text` reuses the schedule description the event page shows.

### Past occurrences

`EventOccurrence.past` exists and rows are soft-deleted, so history should
be there. Before building: confirm that nothing prunes old occurrences and
how far back production data goes. If occurrences were only ever generated
ahead (`max_occurrences`) and kept, no change is needed.

### Kinds and resources

Events have no category in v0.34.4. The reservations work adds one; this
endpoint needs:

- A kind per event: `event` (default), `training`, `maintenance`,
  `reservation`. `kind` filters on it and the response carries it.
- The equipment an event is about, so "laser cutter" is one thing whatever
  the title says. `resource` filters on its slug, and `q` also matches its
  name.
- If the endpoint ships before kinds exist, it returns `kind: "event"` and
  `resource: null`, and ignores both filters, so the response shape never
  changes.

### People's names

`hosts` (and the reserver of a reservation) carry only the names
EventManager is willing to show the caller: a reserver who did not opt in
is left out. Chat Hacksman repeats names as given and adds no others.

## Steps

1. **Endpoint.** `Api::V1::OccurrencesController`,
   `OccurrenceQuery` (parameters to a relation) and
   `OccurrenceQuerySerializer`. Route under `namespace :api`. Skips Devise
   and CSRF like the metrics endpoint.
2. **Specs.** Request specs for: each direction and its order, date bounds
   at midnight local time and across a daylight saving change, `q` with one
   and several words, both tokens against all three visibilities, drafts and
   deleted rows, cancelled and postponed rows, limit and `more`, bad
   parameters, no token, wrong token, tokens unset.
3. **Operations.** Tokens in `docs/OPERATIONS.md` and the compose files;
   a `Rack::Attack` throttle if the app already uses it; a request counter
   in `PrometheusMetrics`.
4. **Deploy and give Chat Hacksman its token** (`EVENTS_API_URL`,
   `EVENTS_API_TOKEN`).
5. **Kinds and resources** in the filters and response, as the
   reservations work lands.

## Open questions

- Should the members token see RSVP counts, or only whether RSVPs are open?
- Is 500 characters of description enough for the long prose event entries?
