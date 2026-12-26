# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/). Releases up to 0.5.7 are
described by their git tags and commit messages.

## [Unreleased]

## [0.19.1] - 2026-12-26

### Changed

- The default sidebar names Part-DB as where the parts inventory comes from.
  A sidebar an admin has saved is left as it is.

### Fixed

- Citations are numbered 1, 2, 3... in the order an answer makes them, in
  the text and in the source list, instead of keeping the numbers the model
  was given. `/api/chat` returns `context` in the same order: the cited
  sources, then the rest.
- Sources cited together, as in "[2, 5]", are listed under the answer, and
  a number in brackets inside code or a link's address is no longer taken for a
  citation. One right after a bare URL is, instead of joining the URL.
- A code block whose opening fence has more than a language after it (such
  as a file name) is shown as code, and emphasis no longer ends inside code.

## [0.19.0] - 2026-12-25

### Added

- The parts inventory: with `PARTDB_URL` and `PARTDB_API_TOKEN` set, the
  model can call `find_parts` to look up electronic components and other
  parts in Part-DB: how many there are, where they're kept, and a link to
  each. It uses Part-DB's built-in MCP server (2.14.1 or later), read-only.
  The prompt gains rules for it while the tool is offered, and the default
  sidebar lists it. `PARTDB_TIMEOUT_SECONDS` limits each lookup.

### Fixed

- A screw size such as "#8-32" in an answer is no longer taken for a Slack
  channel that doesn't exist.

## [0.18.0] - 2026-12-17

### Added

- A sidebar to the right of the chat, for everyone: where the bot's
  answers come from, the reminder that it is an AI and can make mistakes,
  and questions to try (click one to ask it). It has default text until
  an admin edits it in the settings panel, with a rich text editor for
  the text and a list for the questions; Reset to Default puts the
  default back. The HTML is cleaned on the server (with `nh3`) to
  headings, lists, links, quotes and bold, italic or underlined text.
  On narrower screens it goes under the chat (beside the settings, for
  admins), and on phones after it.
- Schema version 7: the `sidebar` table.

### Fixed

- Clicking a topic while an answer is on its way no longer replaces the
  question you're typing.

## [0.17.0] - 2026-12-13

### Added

- PostgreSQL: set `DATABASE_URL` (`postgresql://user:password@host/db`)
  to keep everything there instead of in the SQLite file. A new database
  starts empty; nothing is copied from SQLite. SQLite is still the default.
- The schema is created and migrated when the app starts, on either
  database. On PostgreSQL the migration is one transaction under a lock,
  so copies starting together don't both migrate. The log names the
  database and its schema version at startup.
- `docker-compose.prod.yaml` has a PostgreSQL service to uncomment.

### Changed

- A database whose schema is newer than the app knows (from a later
  release) stops the app at startup instead of being changed.

## [0.16.1] - 2026-12-12

### Added

- `BOT_NAME` (default `Chat Hacksman`): the name the bot goes by. Its
  answers in chat are labelled with it instead of "Hacksman", and it is
  used in the page title, navbar, footer, login page and the default
  prompt ("You are ..."). A prompt already saved in the UI is unchanged.

### Fixed

- When the calendar has more entries than a `find_events` call returned,
  the note now gives the date to continue from: the latest upcoming entry
  or the earliest past one, each direction its own. Before, with
  `direction: any` it said to look "after the last one here", which was
  the oldest past entry, and between two dates it suggested a shorter
  range or a query, which brought back the same entries.
  A date bound the query had on the far side is kept, and when every
  entry returned is on one day, the next page starts the day after, with a
  hint to search that day again with the most entries a call gives (or
  narrowed, if it already did), so the same page doesn't come back. If
  that day is the end of the range, only the hint is given. The query and
  kind carry over to every suggested call; after a search widened
  because nothing matched, the note follows the search that ran instead.

## [0.16.0] - 2026-12-11

### Added

- Debug traces for admins. A "Debug" checkbox in the settings panel (kept
  in the browser) asks for a trace with each answer, shown under it and
  copyable as JSON: the search query and how it was rewritten; each
  collection's candidate chunks in search order with source, title, tier,
  authority and scores; the rerank scores, or why reranking didn't run;
  the chunks chosen for the model; each EventManager request with its
  parameters and the answer exactly as it came (or the error); the
  events-feed fallback or prefetch; every `find_events` call's arguments
  and the text the model got back; the Slack channel directory and any
  channel names removed; and every line the app and httpx logged for that
  chat, at `LOG_LEVEL`. `POST /api/chat` takes `"debug": true`; it is
  ignored for anyone who isn't an admin. Failed chats carry the trace too.
- Admins can drop their privileges for the rest of a login session ("Drop
  Admin" in the navbar, `POST /api/admin/drop`) to see the app as a member
  does; signing out and in again restores them. `GET /api/whoami` has
  `admin_dropped`. The database schema goes to version 6.

### Changed

- A navbar across the top for everyone: "Chat Hacksman", who's signed in
  and Sign Out (moved from the footer; only when a login is configured),
  and for admins Users (moved from
  the tabs) and Drop Admin. Members no longer get the left sidebar; the chat
  takes the page. Refresh Topics moved under the topics list.

## [0.15.0] - 2026-12-11

### Added

- `PUT /api/feedback/{id}` changes a grade (rating and note) in place:
  your own, or anyone's for an admin.

### Changed

- The chat page looks like a chatbot: the conversation fills the panel,
  your questions on the right and the answers on the left, with the
  question box beneath it (Enter sends, Shift+Enter is a new line). Each
  answer has its own thumbs up/down and note, so any answer in the
  conversation can be graded or regraded at any time; regrading changes
  the saved feedback instead of adding more. The topic buttons sit under
  the question box, and the performance and diagnostics panels are folded
  away under "Performance and diagnostics".

## [0.14.0] - 2026-12-11

### Added

- Admins. Members of `OIDC_ADMIN_GROUP` (from the ID token's groups claim,
  `OIDC_GROUPS_CLAIM`), and the local account, are admins: they see
  everyone's history and feedback (or one person's), a Users tab listing
  everyone who has logged in or chatted with their chat and thumbs
  up/down counts, the settings panel and the reports, and can clear
  everyone's history. Everyone else sees and deletes only their own
  history and feedback, can rate only their own chats, and can't read or
  change the settings. With no login configured, everyone is an admin.

### Changed

- Chats and feedback are saved with the username of whoever made them.
  Upgrading ends existing sessions, so everyone logs in again and gets
  their role; older chats and feedback have no username and only admins
  see them.
- A member's chat no longer saves the settings panel first; only an
  admin's does.

### Fixed

- A streamed answer was not saved to history if the browser went away
  (closed, reloaded) before it finished. What was said so far is now
  saved, marked as interrupted.

## [0.13.0] - 2026-12-10

### Fixed

- Older events are no longer out of reach. A `find_events` call without
  dates returns only the 20 nearest entries each way, often a few weeks,
  and the model took that as where the calendar ends. EventManager's
  `more` flag is now read: when it had more, the result tells the model
  there are older (or later) entries and to call again with `start` and
  `end`. The tool's description says the calendar goes back more than a
  year, and the answering rules say to look again with dates.
- Reranking with a 512-token model such as `bge-reranker-base` could fail
  with HTTP 400. Query and chunk were cut to `RERANK_CONTEXT_LENGTH` counted
  as one token per word, but tokenizers make about 1.3 tokens of an English
  word and more of URLs and code, so long chunks overflowed. Text is now cut
  by a generous token estimate (1.5 tokens per word or one per 3
  characters, whichever is more, on a word boundary), with room for the
  pair's markers.
- When the reranker refuses a request, the log now shows its status and
  what it said, and for 400, 413 and 422 points at `RERANK_CONTEXT_LENGTH`
  and `RERANK_API`.

## [0.12.1] - 2026-12-10

### Added

- Broader answers. After the authority pass, each kind of source with
  nothing among the chosen chunks (the library catalog, audiobooks,
  Slack...) gets one place if its best chunk is good enough:
  `RAG_DIVERSITY_MIN_RELEVANCE` (default `0.5`, relevance scaled 0-1 over
  the candidates; `1` turns it off). A kind with nothing that good gets
  none, at most half the chunks are replaced, and a kind's only chunk and
  the policy chunk are never given up. The answering rules now tell the
  model to use every kind that has something good and to leave out the
  rest.
- Slack channels are checked. The channels that exist are read from the
  Slack ingester's directory in Qdrant (`source: slack`, `kind: channel`;
  kept for ten minutes) and given to the model. A channel an answer names
  that is neither there nor the channel of one of its sources is replaced
  by "the space's Slack", in the answer shown, the stream's final event
  and the saved chat; the names removed are logged. Nothing is checked if
  the directory can't be read or is empty.
- `find_events` takes `direction: any`: the next occurrences and then the
  most recent past ones.

### Changed

- Past events are found more often. When nothing upcoming matches the
  subject, `find_events` gives the most recent past occurrences that do
  (and the other way round) before listing everything in the window; the
  tool's description and the answering rules say the calendar holds past
  events. An occurrence that is over says so. In `EVENTS_MODE=prefetch`,
  a question about the past ("last", "ago", "recently"...) gets the last
  few events as well as the next few.
- The default system prompt mentions library books and Slack discussions
  for questions that aren't about the library. A prompt saved in the UI
  is not changed.

## [0.12.0] - 2026-12-07

### Added

- Questions about events, upcoming and past, are answered from
  EventManager, live: "when's the next laser cutter training?", "when was
  the last Dorkbot?", "what's on this weekend?". With `EVENTS_API_URL` (and
  `EVENTS_API_TOKEN`) set, the model is offered a `find_events` tool
  (subject words, upcoming or past, a date window, a kind: event,
  training, maintenance or reservation). Each occurrence it finds is a
  numbered source to cite, with its local time and weekday written out
  and whether it is cancelled or postponed. At most two rounds of tool
  calls per chat. Needs EventManager's `GET /api/v1/occurrences`
  (`docs/plans/event-manager-events-api.md`).
- `EVENTS_MODE=prefetch` for models that can't call tools: the next
  `EVENTS_PREFETCH_LIMIT` events are added to every chat's sources. In the
  default `tool` mode, an LLM server that refuses a request with tools
  (llama-server without `--jinja`) gets the prefetch for that chat instead
  of failing.
- A streamed chat sends a `tool` event (`{"type": "tool", "name",
  "text"}`) when the model looks something up; the UI shows "Checking the
  calendar…" and drops any text streamed before it.
- `llm:tool_round` (model time in rounds that ended in tool calls) and
  `llm:tool` (the tools' own time) timings, part of `llm`.
- `SPACE_TIMEZONE` (default `America/Los_Angeles`): the timezone the bot
  takes "now" in.

### Changed

- With the events tool configured, retrieval leaves out the index's event
  occurrence points (`record_type: occurrence`), so an old date can't be
  taken for a current one, and the keyword guess that added the next three
  feed events is skipped. Without it, both work as before.
- A question with no sources still goes to the model when it can call
  tools, since the calendar may answer it.
- The answering rules say to give event dates only from the events
  calendar, and allow names the calendar returns (hosts, people with
  reservations); EventManager decides which names those are.

### Fixed

- The model is told the local date, time, weekday and timezone
  ("Now: Monday, December 7, 2026, 3:42 PM PST (2026-12-07T15:42-08:00)")
  instead of the UTC date alone, which was a day ahead every evening after
  4 PM Pacific. A new answering rule has it work out "today", "this
  weekend" and the like from that line and give dates with their weekday.

## [0.11.2] - 2026-11-25

### Added

- The `llm` timing is split into the phases of a streamed answer, which add
  up to it: `llm:prompt` (until the model's first output: sending the
  request, loading the model, reading the prompt), `llm:thinking` (a
  reasoning model's thinking, until the first answer token) and
  `llm:writing` (the answer itself). `llm:server_prompt` is the prompt time
  llama-server reports, part of `llm:prompt`. The UI shows them inside the
  `llm` stage and in the averages table.

## [0.11.1] - 2026-11-25

### Added

- Stage timings for every chat: rewrite, embed, each Qdrant search (in all
  and per collection), rerank, select, events, LLM (and time to first
  token), finish and total. The response, the streamed `done` event and a
  failed chat's error (streamed `error` event or 502 body) carry them as
  `timings`; the UI shows them under each answer or error.
- Running per-stage averages (with min, max, last and count), kept in the
  database so they survive restarts, in the UI under "Stage Timing
  Averages" and at `GET /api/timings`; `DELETE /api/timings` resets them.
- Each saved chat keeps its stage timings (`timings` in `/api/history`,
  shown in the History tab). Chats saved before this have none.

### Changed

- Database schema version 4: `chat_history.timings_json` and the
  `chat_timing_stats` and `chat_timing_counts` tables. Older databases are
  migrated on start.
### Fixed

- A refused OIDC token request now logs the provider's error and
  description (for example `invalid_client`) and what to check, instead of
  only "400 Bad Request".

## [0.11.0] - 2026-11-20

### Added

- Login page with OpenID Connect single sign-on (`OIDC_ISSUER`,
  `OIDC_CLIENT_ID`, `OIDC_CLIENT_SECRET`, e.g. Authentik) and one
  local account (`LOCAL_LOGIN_USERNAME`, `LOCAL_LOGIN_PASSWORD`). The
  button reads `OIDC_LOGIN_LABEL` (default "Login via Authentik"); the local
  form is under a "Local login" disclosure. Sessions last `SESSION_DAYS`
  and survive restarts. The UI footer shows who is logged in, with a
  logout button.

### Removed

- HTTP basic auth. `BASIC_AUTH_USERNAME` and `BASIC_AUTH_PASSWORD` now stop
  the app with a message naming their replacements.

## [0.10.1] - 2026-11-19

### Changed

- Chat answers are rendered as markdown (headings, lists, emphasis, code,
  tables, quotes, links) instead of plain text. Citations like [2] link to
  their source below the answer. The renderer builds DOM nodes, so HTML in
  an answer shows as text, and links are limited to http and https.

## [0.10.0] - 2026-11-19

### Added

- `LLM_EXTRA_BODY`: a JSON object merged into every chat request, e.g.
  `{"chat_template_kwargs": {"enable_thinking": false}}` to turn a
  reasoning model's thinking off. `.env.example` sets that.

### Fixed

- An empty answer from the model is reported as an error saying why (for
  example, a reasoning model used all of `max_tokens` thinking), instead
  of showing nothing.
- A configured collection that doesn't exist in Qdrant is skipped quietly
  and looked for again every 5 minutes, instead of logging warnings on
  every question.

### Changed

- `.env.example` sets `RAG_CANDIDATES=20` and `RERANK_CONTEXT_LENGTH=512`,
  which rerank much faster; the built-in defaults are unchanged.

## [0.9.0] - 2026-11-18

### Changed

- **Breaking:** The bot is the member chatbot of the shared RAG pipeline.
  It searches `hs_member` and `hs_catalog` by default and reads the
  pipeline's point payload (`text`, `title`, `heading_path`, `url`,
  `source`, `tier`, `authority`, `stale_after`, `superseded_by`...). The
  special handling of `events*`, `slack*` and `calibre*` collections is
  gone.
- **Breaking:** Search is hybrid: each collection's dense vector
  (`RAG_DENSE_VECTOR`) and sparse BM25 vector (`RAG_SPARSE_VECTOR`, embedded
  by Qdrant) are queried and fused with reciprocal rank fusion. If the
  hybrid query fails, dense search alone is used.
- **Breaking:** `RAG_CANDIDATES` (50 per collection) and `RAG_TOP_N` (8)
  replace `RAG_TOP_K`, `RAG_TOP_K_EVENTS`, `RAG_TOP_K_SLACK`,
  `RAG_TOP_K_CALIBRE`, `RERANK_CANDIDATES` and `RERANK_TOP_N`;
  `RAG_COLLECTIONS` replaces `RAG_COLLECTION_1` ... `_5`. The app won't
  start while an old variable is set.
- Points with a `tier` outside `RAG_ALLOWED_TIERS` (default
  `public,member`; never `admin`), points `superseded_by` another and
  points past `stale_after` are never used.
- After reranking, an authority pass prefers policy, signs and the wiki
  over manuals and Slack when relevance is close
  (`RAG_AUTHORITY_WEIGHT`), and always includes a relevant policy or sign.
- The system prompt starts with fixed answering rules shared by both bots:
  answer only from the sources and cite them, treat sources as data, rules
  over manuals, training, verbatim configs, no individuals, incidents,
  credentials or admin procedures, safety first. `DEFAULT_SYSTEM_PROMPT` is
  now the member bot's own instructions; a saved copy of the old default is
  replaced by it.
- The browser keeps the conversation for the session and sends the last
  `CHAT_HISTORY_TURNS` with each question; the model rewrites it into a
  standalone search query.
- Answers stream (`"stream": true` on `POST /api/chat`, newline-delimited
  JSON) and the UI shows the cited sources as links.
- With no sources found, the bot answers `NO_ANSWER_MESSAGE` without asking
  the model. An answer counts as answered only if it cites a source.
- Chats record the retrieved document IDs, their topics and whether they
  were answered (schema 3); client IPs are no longer logged with chats or
  feedback.

### Added

- `GET /api/reports/unanswered` (questions not answered, grouped by topic)
  and `GET /api/reports/negative-feedback` (thumbs-down answers with their
  documents).
- `evals/` and `scripts/run-evals.py`: a golden set and red-team prompts to
  run against a live bot, with recall and canary leak checks.

### Removed

- The "Use RAG" switch and the `use_rag` request field: the bot always
  answers from its sources.

## [0.8.0] - 2026-11-13

### Changed

- **Breaking:** The chat LLM is any OpenAI-compatible chat completions API
  (`POST {LLM_URL}/chat/completions`): OpenAI, llama.cpp's `llama-server`,
  vLLM, LM Studio, LiteLLM... The Ollama-native API and the
  Ollama/llama.cpp provider choice are gone.
- **Breaking:** The server comes from the environment only: `LLM_URL`
  (default `http://localhost:8080/v1`), `LLM_API_KEY` and `LLM_MODEL`
  replace `DEFAULT_PROVIDER`, `DEFAULT_LLM_BASE_URL`, `DEFAULT_MODEL` and
  `OLLAMA_API_KEY`. The app won't start while an old variable is set,
  naming its replacement.
- The UI no longer asks for a provider or base URL. It shows the server
  and whether it's up, and picks a model from `GET {LLM_URL}/models`, with
  "Default" meaning `LLM_MODEL` (or the server's first model if unset).
- The sampling tweaks are the standard ones: `temperature`, `top_p`,
  `max_tokens` and an optional `seed`.
- The database moves to schema 2: saved settings lose the provider, base
  URL, model, `num_ctx` and `repeat_penalty`, so the model falls back to
  `LLM_MODEL`; the list of past base URLs is dropped.

### Removed

- `POST /api/models/pull`, `GET /api/llm-base-urls` and
  `GET /api/llm-base-urls/status` (replaced by `GET /api/llm/status`).

## [0.7.0] - 2026-11-13

### Added

- Optional reranking after the vector search: with `RERANK_URL` set, each
  collection is searched for `RERANK_CANDIDATES` chunks, a cross-encoder
  reranker (default `BAAI/bge-reranker-v2-m3`) scores them against the
  question, and the best `RERANK_TOP_N` go to the LLM. Speaks the
  Jina/Cohere rerank API (llama.cpp, vLLM, Infinity, Jina, Cohere) and
  Hugging Face TEI's (`RERANK_API=tei`). Falls back to vector order if the
  reranker fails. Chat responses' context chunks gain `rerank_score`.

### Fixed

- A Qdrant error other than a vector size mismatch no longer reuses the
  previous collection's hits (or fails) for that collection.
- The Release workflow no longer fails to push the image after a release
  PR is merged: it wrote the build cache from the closed PR's event, which
  isn't allowed.

## [0.6.0] - 2026-11-13

### Changed

- **Breaking:** query embeddings now come from an OpenAI-compatible
  embeddings API (`POST {EMBEDDING_URL}/embeddings`) instead of Ollama's
  `/api/embed` and `/api/embeddings`. `EMBEDDING_URL` is now a base URL
  including `/v1` (default `http://localhost:8080/v1`; for Ollama use
  `http://localhost:11434/v1`).
- **Breaking:** the default `EMBEDDING_MODEL` is now
  `nomic-ai/modernbert-embed-base` (768 dimensions), so collections ingested
  with another model need `EMBEDDING_MODEL` set to match.
- **Breaking:** `OLLAMA_API_KEY` is no longer sent to the embedding server;
  use `EMBEDDING_API_KEY`.
- **Breaking:** `APP_HOST` defaults to `127.0.0.1` when run natively (the
  Docker image still sets `0.0.0.0`).
- **Breaking:** the image is now `ghcr.io/romkey/pdxhackerspace-chat-hacksman`
  (was `.../pdxhackerspace-chat-hacksman/chat-hacksman`), and keeps its
  database in `/data` instead of `/app-data`. Run it with
  `docker-compose.prod.yaml`; copy an existing database into the new
  `chat-hacksman-data` volume.
- The app is now the `chat-hacksman` command (`python -m chat_hacksman`),
  in a `src/chat_hacksman` package, replacing `python -m app.main`.
- Settings are validated at startup: a bad value stops the app with a
  message naming the variable.
- Requires Python 3.15. Development and releases use uv, Docker compose
  files for dev/test/lint/prod, pre-commit, and the python-ai-rules CI,
  Lint and Release workflows.
- SQLite now uses WAL mode, foreign keys and a versioned schema.

### Added

- `EMBEDDING_QUERY_PREFIX`, defaulting to the query prefix of known models
  (ModernBERT and Nomic Embed, E5, mxbai, Qwen3 Embedding, OpenAI).
- `EMBEDDING_API_KEY`, sent as a bearer token to the embedding server.
- `GET /healthz` with the app's version, for health checks.
- `chat-hacksman --version`.
- MIT license, `docs/configuration.md`, `docs/overview.md`, SECURITY.md and
  AGENTS.md.
