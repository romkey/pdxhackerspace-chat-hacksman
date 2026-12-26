# Chat Hacksman overview

**What:** the PDX Hackerspace member chatbot: answers only from the shared
RAG pipeline's member collections in Qdrant (`hs_member`, `hs_catalog`), with citations.
It follows plans 00 (shared architecture) and 21 (chatbots) of the RAG pipeline.
**Runs as:** HTTP service (FastAPI + uvicorn) on port 8000; `chat-hacksman`.
**Talks to:** an OpenAI-compatible chat API (`LLM_URL`), an OpenAI-compatible embeddings
API, an optional reranker, Qdrant, the topics/events JSON feed, SQLite (local file) or
PostgreSQL (`DATABASE_URL`), optionally
an OpenID Connect provider (Authentik), optionally EventManager, Part-DB (its MCP server) and Sentry.

## Files

- `src/chat_hacksman/__main__.py`: command line, logging, Sentry, uvicorn.
- `src/chat_hacksman/config.py`: `Settings` from environment variables; query prefixes.
- `src/chat_hacksman/auth.py`: login: the local account check, `OidcClient` (OpenID
  Connect code flow with PKCE), the login page.
- `src/chat_hacksman/server.py`: `create_app(settings)`; every HTTP endpoint; the login
  middleware and routes; the answer
  pipeline (`prepare`: rewrite and retrieve; `finish`: check and renumber citations, and log).
- `src/chat_hacksman/rag.py`: `RagService`: embed, hybrid dense + BM25 search with RRF,
  tier/stale/superseded filter, rerank; `select_chunks`: the authority pass, then the
  diversity pass (a place for each kind of source with something good);
  `slack_channels`: the channels that exist, from the Slack ingester's directory points.
- `src/chat_hacksman/slack_channels.py`: the channel list for the prompt, and
  `remove_unknown`: a channel an answer names that doesn't exist becomes "the space's Slack".
- `src/chat_hacksman/rerank.py`: `Reranker`: rerank API client (Jina/Cohere or TEI format).
- `src/chat_hacksman/llm.py`: `ANSWERING_RULES`; `build_system_prompt` (Now line, sources
  as `<source>` data); `LlmService`: query rewrite, chat completions, streaming, the tool
  loop (`ToolRunner`).
- `src/chat_hacksman/citations.py`: `citations`, `renumber_citations` (1, 2, 3... as the
  answer cites them), by the same rules as `static/markdown.js`.
- `docs/plans/`: plans for work in progress (time and events, EventManager's API).
- `src/chat_hacksman/timing.py`: `StageTimer`: one chat's milliseconds per stage. The
  running per-stage tally (`/api/timings`) and each saved chat's timings are in the database.
- `src/chat_hacksman/database.py`: `SqliteDatabase`, `PostgresDatabase` (psycopg 3):
  connections that run the same SQL (`?` placeholders) and return rows as dicts.
- `src/chat_hacksman/migrations.py`: the schema and its versions for each database;
  `migrate`, run by `Storage` at startup.
- `src/chat_hacksman/storage.py`: `Storage`: the queries, written once for both.
- `src/chat_hacksman/topics.py`: `TopicsService`: fetch and cache the feed.
- `src/chat_hacksman/events.py`: `EventsTool`: the `find_events` tool over EventManager's
  query API (`EventsService`), upcoming, past or both; occurrences become numbered sources, and the model is told
  when EventManager had more than it returned.
- `src/chat_hacksman/partdb.py`: `PartsTool`: the `find_parts` tool over Part-DB's MCP
  server (`PartDbService`, a small MCP client on httpx; only `search_parts` is called).
  `PROMPT_RULES` go in the prompt while the tool is offered (`ToolRunner.prompt_rules`).
- `src/chat_hacksman/tools.py`: `ToolSet`: several `ToolRunner`s offered as one.
- `src/chat_hacksman/models.py`: pydantic models for the API.
- `src/chat_hacksman/sidebar.py`: the sidebar beside the chat: its default text and
  questions, and `clean_html` (an nh3 allowlist) for what admins save.
- `src/chat_hacksman/static/`: browser UI (plain HTML and JS).
  `markdown.js` renders answers safely (DOM nodes, no HTML strings); its tests
  (`tests/test_markdown.py`) run it under Node.
- `evals/`, `scripts/run-evals.py`: golden set and red-team prompts against a live bot.
- `tests/`: pytest; `conftest.py` has `make_client` (app with a temp DB) and
  `mock_http` (fakes every httpx call).
- `Dockerfile`: `dev` and `production` stages.
- `docker-compose.yaml` (dev), `.test`, `.lint`, `.prod`.

## Conventions

- All configuration from environment variables; see docs/configuration.md.
- Nothing reads the environment except `Settings.from_env()`, called in `main()`.
- SQL in `storage.py` runs on SQLite and PostgreSQL: `?` placeholders, no `%`,
  `RETURNING id` for new rows, `CASE` instead of either one's own functions. Tests
  that take `make_client` or `database` run on both (PostgreSQL when
  `TEST_DATABASE_URL` is set, as in CI and docker-compose.test.yaml).
- Tests make no real network calls; fake httpx with `mock_http`.
- Tier is enforced by what the bot can read (its collections and Qdrant key) and the
  `tier` filter, never by the prompt alone.
- Login: one local account and/or OIDC single sign-on (Authentik); sessions in the database.
  Chats and feedback are saved with the username. Members see their own; admins
  (the local account, `OIDC_ADMIN_GROUP` members) see everyone's and the users list
  and own the settings. Enforced in the endpoints (`viewer`/`admin` dependencies in
  `server.py`); the UI only hides what the server would refuse.
  An admin can drop admin for one session (`login_sessions.admin_dropped`);
  `Viewer.is_admin` is then False until they log in again.
- The sidebar (`GET /api/sidebar`, everyone) is HTML that admins edit in the
  settings panel's rich text editor (contenteditable and the browser's editing
  commands, no library). The server cleans it before saving, so the page puts
  it in with innerHTML; nothing else from the server goes in that way.
- Debug traces (admins only, a checkbox in the settings panel): `debug.py` keeps
  one chat's trace in a context variable that the RAG pipeline, the events client
  and tool, and a log handler add to; it comes back as `debug` with the answer.
- Event dates come from EventManager (the tool) when `EVENTS_API_URL` is set, never
  the index. Everything works without it.
- A Slack channel is named only if Qdrant has it (the directory or a source's
  `channel_name`); this is checked in code after the model answers, not left to the prompt.
- Not done yet: member-manager login, other realtime tools (plan 11),
  entity routing filters.
- Rules: https://github.com/romkey/python-ai-rules/blob/main/RULES.md
