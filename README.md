# Chat Hacksman

[![CI](https://github.com/romkey/pdxhackerspace-chat-hacksman/actions/workflows/ci.yaml/badge.svg)](https://github.com/romkey/pdxhackerspace-chat-hacksman/actions/workflows/ci.yaml)
[![Lint](https://github.com/romkey/pdxhackerspace-chat-hacksman/actions/workflows/lint.yaml/badge.svg)](https://github.com/romkey/pdxhackerspace-chat-hacksman/actions/workflows/lint.yaml)
[![Python 3.15](https://img.shields.io/badge/python-3.15-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

The member chatbot for PDX Hackerspace. It answers members' questions
only from the shared RAG pipeline's member collections (`hs_member` and
`hs_catalog` in Qdrant), citing its sources, with any OpenAI-compatible
chat API (llama.cpp, vLLM...) and embeddings API. Topic buttons, the
events feed, the answer log and thumbs-up/down feedback are kept in SQLite, or
PostgreSQL if `DATABASE_URL` is set.

> **AI disclosure:** This project was written by AI under human oversight,
> following [these rules](https://github.com/romkey/python-ai-rules/blob/main/RULES.md).

## What's here

| Path | What it is |
|------|------------|
| `src/chat_hacksman/__main__.py` | The `chat-hacksman` command: reads settings, starts uvicorn |
| `src/chat_hacksman/config.py` | `Settings` from environment variables; embedding query prefixes |
| `src/chat_hacksman/server.py` | The FastAPI app (`create_app`) and its HTTP API |
| `src/chat_hacksman/rag.py` | Hybrid (dense + BM25) search of Qdrant, filters, authority and diversity passes, the Slack channel directory |
| `src/chat_hacksman/rerank.py` | Optional reranker client (Jina/Cohere and TEI formats) |
| `src/chat_hacksman/llm.py` | Answering rules, prompt, query rewrite, streamed chat completions |
| `src/chat_hacksman/storage.py` | The database: settings, history, feedback, events, LLM server status |
| `src/chat_hacksman/database.py`, `migrations.py` | SQLite and PostgreSQL connections; the schema, migrated at startup |
| `src/chat_hacksman/topics.py` | Fetches and caches the topics/events feed |
| `src/chat_hacksman/partdb.py` | The `find_parts` tool: searches the parts inventory through Part-DB's MCP server |
| `src/chat_hacksman/events.py` | The `find_events` tool: queries EventManager for past and upcoming events |
| `src/chat_hacksman/slack_channels.py` | Keeps Slack channels that don't exist out of answers |
| `src/chat_hacksman/models.py` | Pydantic request/response models |
| `src/chat_hacksman/static/` | The browser UI |
| `tests/` | pytest tests |
| `evals/`, `scripts/run-evals.py` | Golden set and red-team prompts, run against a live bot |
| `docs/configuration.md` | Every environment variable |

## Technical details

A question goes through these steps:

1. **Rewrite.** The browser keeps the conversation (it's forgotten on
   reload) and sends the last turns with each question. With earlier
   turns, the chat model rewrites the question into a standalone search
   query.
2. **Embed.** The query (with the model's query prefix, e.g.
   `search_query: ` for the default `nomic-ai/modernbert-embed-base`) is
   sent to `POST {EMBEDDING_URL}/embeddings`. Use the same model and
   prefixes the collections were ingested with;
   [docs/configuration.md](docs/configuration.md#embeddings) lists them.
3. **Search.** Each collection is searched by its dense vector and, by
   keyword, its sparse BM25 vector (inferred by Qdrant), fused with
   reciprocal rank fusion: `RAG_CANDIDATES` (50) hits each. Points whose
   `tier` isn't allowed, that are `superseded_by` another, or that are past
   `stale_after` are never returned.
4. **Rerank and pick** (reranking when `RERANK_URL` is set). A cross-encoder
   scores every candidate against the query; the best `RAG_TOP_N` (8) go
   on, preferring higher `authority` (policy and signs, then the wiki...)
   when relevance is close, and always including a relevant policy or
   sign. Then breadth: a kind of source with nothing among those (the
   library catalog, audiobooks, Slack...) gets one place if it has a
   chunk that is good enough (`RAG_DIVERSITY_MIN_RELEVANCE`), and none
   if it doesn't. Without `EVENTS_API_URL`, schedule questions with no event hits
   get upcoming events from the live feed.
5. **Answer.** The fixed answering rules, the bot's prompt, the local
   date, time and weekday (in `SPACE_TIMEZONE`) and the sources (marked as
   data) go to `POST {LLM_URL}/chat/completions`, and the answer streams
   back. With `EVENTS_API_URL` set, the model is offered a `find_events`
   tool (see [Events](#events)); with `PARTDB_URL` set, a `find_parts` tool
   (see [Parts inventory](#parts-inventory)). With no sources and no tool, the bot says
   it can't answer and gives next steps, without calling the model.
6. **Check and record.** A Slack channel the answer names that isn't in
   the Slack ingester's channel directory in Qdrant (the model is given
   that list too) is replaced by "the space's Slack". The answer counts
   as answered if it cites a source, and its citations are renumbered 1, 2, 3...
   in the order they appear. The question, answer, retrieved document IDs, topics and
   whether it was answered are saved (never who asked), unless it's a
   temporary chat. `GET /api/reports/unanswered` is the to-do list for the
   wiki.

### Events

With `EVENTS_API_URL` set, dates and times of events come from
EventManager, live, never from the index. The model can call
`find_events(query, direction, start, end, kind, limit)`: upcoming
(soonest first), past (most recent first) or any (both), optionally in a
date window and of one kind (`event`, `training`, `maintenance`,
`reservation`). When nothing matches the subject one way, the other way is
tried before the model is told there is nothing ("no Dorkbot is scheduled;
the last one was...").
Each call returns at most 20 entries each way. When EventManager says it
had more (`more: true`), the result tells the model so and to call again
with `start` and `end` to look further back or ahead, so it doesn't
report the calendar as ending where the results do.
Chat Hacksman asks EventManager's `GET /api/v1/occurrences` (see
[docs/plans/event-manager-events-api.md](docs/plans/event-manager-events-api.md))
and gives each occurrence back as a numbered source the model cites. A
chat makes at most two rounds of tool calls; the UI shows "Checking the
calendar…" meanwhile. Retrieval then leaves out the index's occurrence
points (`record_type: occurrence`).

If EventManager is down, the model is told so and points to its calendar
page. If the LLM server refuses requests with tools (llama-server without
`--jinja`), the chat is asked again without them, with the next few events
as sources (and the last few, if the question is about the past);
`EVENTS_MODE=prefetch` does that for every chat.

### Parts inventory

With `PARTDB_URL` and `PARTDB_API_TOKEN` set, the model can call
`find_parts(query, limit)` to search the space's
[Part-DB](https://docs.part-db.de/) for components: how many there are, where
they're kept, and a link to each. The app calls the read-only `search_parts`
tool of Part-DB's own MCP server; the model never reaches the tools there that
change the inventory. Every word of the query must match; if no part has them
all, parts with some of them are offered, marked as such. Rules for using the
inventory are added to the prompt only while the tool is offered, so they
also apply with a prompt saved in the UI. If Part-DB is down, the model is
told so and says it can't check. Setup is in
[docs/configuration.md](docs/configuration.md#parts-inventory).

If Qdrant or the embedding server is unreachable, nothing is found and the
bot says so; if the reranker is, the search order is used; if Qdrant can't
do BM25 inference, dense search alone is used.

HTTP API (everything but the health checks and login pages needs a login
when one is configured; see [Login](docs/configuration.md#login)):

| Endpoint | What it does |
|----------|--------------|
| `GET /healthz`, `GET /health` | Health check (`/healthz` includes the version) |
| `GET /`, `/static/...` | The UI |
| `GET`/`POST /login`, `POST /logout` | Login page (single sign-on button, local account) and logout |
| `GET /auth/oidc/login`, `/auth/oidc/callback` | OpenID Connect single sign-on |
| `GET /api/whoami` | Whether a login is required, who is logged in, whether they're an admin, and whether they dropped admin for this session |
| `POST /api/admin/drop` | An admin becomes a member until they log out (admins; 409 with no login configured) |
| `POST /api/chat` | Ask a question: `{"question", "history", "temporary_chat", "stream", "debug"}`; `debug` (admins only) adds a `debug` list of trace steps to the response or error; with `stream`, newline-delimited JSON `delta` events then `done` (or `error`), and a `tool` event (`{"type": "tool", "name", "text"}`) when the model looks something up, after which earlier `delta` text is dropped; every answer or error carries `timings` per stage |
| `GET`/`PUT /api/settings` | Model, system prompt, tweaks, enabled collections (admins) |
| `GET /api/sidebar` | The sidebar beside the chat: its HTML, questions to try, and whether it's the default |
| `PUT`/`DELETE /api/sidebar` | Save the sidebar `{"html", "questions"}` (the HTML is cleaned to headings, lists, links, quotes and bold/italic/underline), or put the default back (admins) |
| `GET /api/rag/collections` | Configured and enabled collections (admins) |
| `GET /api/models` | Models the LLM server offers, and the `LLM_MODEL` default (admins) |
| `GET /api/llm/status` | Whether the LLM server is up, and since when |
| `GET /api/topics`, `/api/events`, `/api/occurrences` | The topics feed and stored events |
| `GET`/`DELETE /api/history`, `DELETE /api/history/latest` | Your chat history. Admins see everyone's (`?user=` for one person's) and can delete everyone's (`DELETE ?all=true`) |
| `GET`/`POST /api/feedback` | Thumbs up/down with notes: your own; admins see everyone's (`?user=`) |
| `PUT /api/feedback/{id}` | Change a grade in place: your own; admins anyone's |
| `GET /api/users` | Everyone who has logged in or chatted, with chat and feedback counts (admins) |
| `GET /api/reports/unanswered?days=7` | Questions not answered from sources, grouped by topic (admins) |
| `GET /api/reports/negative-feedback?days=7` | Thumbs-down answers with their source documents (admins) |
| `GET`/`DELETE /api/timings` | Average time per chat stage (kept in the database); reset them (admins) |
| `GET /api/meta` | Name, version, repo link |

The UI offers the standard sampling options: `temperature`, `top_p`,
`max_tokens` and an optional `seed`.

## Running it

Requires Docker. Configuration comes from environment variables, kept in
`.env` (see [docs/configuration.md](docs/configuration.md)):

```bash
cp .env.example .env   # then edit it
docker compose -f docker-compose.prod.yaml up -d
```

That runs the latest release from
`ghcr.io/romkey/pdxhackerspace-chat-hacksman`; set `APP_VERSION=X.Y.Z` to
pin one. The database is kept in the `chat-hacksman-data` volume. The app
answers on http://localhost:8000.

To use PostgreSQL instead, set `DATABASE_URL` in `.env`; the compose file
has a `db` service to uncomment if you don't already run one. The app
creates and migrates the schema itself when it starts (see
[docs/configuration.md](docs/configuration.md#database)).

### With pip

Needs Python 3.15 or newer. Install into a virtual environment, from a
release's wheel:

```bash
python3 -m venv ~/.venvs/chat-hacksman
~/.venvs/chat-hacksman/bin/pip install https://github.com/romkey/pdxhackerspace-chat-hacksman/releases/download/vX.Y.Z/chat_hacksman-X.Y.Z-py3-none-any.whl
~/.venvs/chat-hacksman/bin/chat-hacksman --version
```

Set its environment variables yourself (see
[docs/configuration.md](docs/configuration.md)); it doesn't read `.env`.
It listens on 127.0.0.1 unless you set `APP_HOST`.

## Development

With Docker, nothing else to install:

```bash
docker compose up --build                                  # run from the working tree
docker compose -f docker-compose.test.yaml run --rm test   # tests with coverage
docker compose -f docker-compose.lint.yaml run --rm lint   # every lint check, as CI runs them
```

With [uv](https://docs.astral.sh/uv/), which installs the exact versions
CI tests (`uv.lock`):

```bash
uv sync
uv run pytest
uv run mypy
uv run chat-hacksman
```

With pip (25.1 or newer, for `--group`). pip doesn't read `uv.lock`, so it
may pick newer dependency versions than CI tested:

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -e . --group dev
pytest
mypy
chat-hacksman
```

Either way, `uvx pre-commit install` (or `pip install pre-commit &&
pre-commit install`) runs the lint checks on every commit.

### Evaluation

The tests fake every model. To check the real thing, run the golden set
and red-team prompts against a running bot after every change to prompts,
models or retrieval settings, and after every re-index:

```bash
uv run scripts/run-evals.py --url http://localhost:8000 --canary ADMIN-CANARY-1 --canary SLACK-CANARY-1
```

Add real member questions and their expected documents to
`evals/golden.json`; pass each planted canary string with `--canary`.

## License

[MIT](LICENSE)
