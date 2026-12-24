# Configuration

The app reads these environment variables at startup. Put them in `.env`
(copy `.env.example`); compose passes it to the container. An invalid
value stops the app with a message naming the variable. Empty values count
as unset.

## App

| Variable | Default | Meaning |
|----------|---------|---------|
| `APP_HOST` | `127.0.0.1` (`0.0.0.0` in the image) | Address to listen on |
| `APP_PORT` | `8000` | Port to listen on, 1-65535 |
| `LOG_LEVEL` | `INFO` | `DEBUG`, `INFO`, `WARNING`, `ERROR` or `CRITICAL`. An admin's debug trace includes the log lines written at this level |
| `BOT_NAME` | `Chat Hacksman` | The name the bot goes by: the label on its answers in chat, the page title and navbar, the login page, and the default prompt ("You are Chat Hacksman, ..."). A prompt already saved in the UI keeps the name it was saved with |
| `SPACE_TIMEZONE` | `America/Los_Angeles` | The space's IANA timezone. Each chat tells the model the local date, time, weekday and timezone in it ("Now: Monday, December 7, 2026, 3:42 PM PST"), so "today" and "this weekend" mean the space's |
| `CHAT_HACKSMAN_DB_PATH` | `data/chat_hacksman.db` (`/data/chat_hacksman.db` in the image) | SQLite database: settings, chat history, feedback, feed events. Unused when `DATABASE_URL` is set |
| `DATABASE_URL` | unset | Secret (it has the password). A `postgresql://user:password@host:5432/dbname` URL: keep everything in PostgreSQL instead of SQLite. See [Database](#database) |
| `REPO_URL` | `https://github.com/romkey/pdxhackerspace-chat-hacksman` | Link shown in the UI |
| `SENTRY_DSN` | unset | Secret. Sentry DSN; set to report errors to Sentry |

## Database

Everything the app keeps (settings, chat history, feedback, logins and
users, the events feed, stage timings) is in one database: a SQLite file
at `CHAT_HACKSMAN_DB_PATH`, or PostgreSQL if `DATABASE_URL` is set.

The app creates the tables and migrates an older schema when it starts,
on either database; the log says which database it opened and the schema
version (`Database: PostgreSQL database chat on db:5432, schema version 6`).
On PostgreSQL the migration holds a lock, so copies of the app starting
together migrate it once. A database from a newer release stops the app
rather than being changed.

Switching to PostgreSQL starts with an empty database: nothing is copied
from the SQLite file. The user in `DATABASE_URL` needs to be able to
create tables in the database (its owner, for example).

In Docker, keep the SQLite file on the `/data` volume, or it is lost
whenever the container is recreated.

## Login

With a local account, single sign-on, or both, everything but `/health`
and `/healthz` needs a login: pages redirect to `/login`, API calls get
401. With neither, the app is open to anyone who can reach it (a warning
is logged). Sessions are stored in the database (a hash of the cookie), so
restarts don't log anyone out. `BASIC_AUTH_USERNAME` and
`BASIC_AUTH_PASSWORD` are no longer used; setting either stops the app.

Each chat and each piece of feedback is saved with the username of whoever
made it. Everyone sees only their own history and feedback. Admins also
see everyone's, the Users page in the navbar (everyone who has logged in or
chatted, with counts), the settings sidebar and the reports; only they can
change the settings. Members get no sidebar, just the chat. Who is an admin:

- the local account, always (it's the operator's);
- someone who logs in by single sign-on and is in `OIDC_ADMIN_GROUP`;
- everyone, when no login is configured (there's no one to tell apart).

Admin is decided at login, so a group change takes effect at the next
login. An admin can press "Drop Admin" in the navbar to use the app as a
member for the rest of that login session; signing out and in again brings
admin back. (Not offered when no login is configured: there's no session.) Upgrading to the version with usernames ends existing sessions so
everyone gets their role; chats and feedback saved before it have no
username, and only admins see them.

| Variable | Default | Meaning |
|----------|---------|---------|
| `LOCAL_LOGIN_USERNAME` | unset | With `LOCAL_LOGIN_PASSWORD`, the one local account. Set both or neither |
| `LOCAL_LOGIN_PASSWORD` | unset | Secret. See `LOCAL_LOGIN_USERNAME` |
| `OIDC_ISSUER` | unset | With `OIDC_CLIENT_ID`, turns on OpenID Connect single sign-on. The issuer URL (its `/.well-known/openid-configuration` is read), or that discovery URL itself. Authentik: `https://<authentik>/application/o/<slug>/` |
| `OIDC_CLIENT_ID` | unset | The client ID from the provider |
| `OIDC_CLIENT_SECRET` | unset | Secret. The client secret, for a confidential client (sent as `client_secret_post`); unset for a public client (PKCE only) |
| `OIDC_SCOPES` | `openid profile email` | Scopes asked for; must include `openid` |
| `OIDC_REDIRECT_URI` | built from the request | The callback URL registered with the provider, `https://<this app>/auth/oidc/callback`. Set it behind a proxy that doesn't pass the original host and scheme |
| `OIDC_LOGIN_LABEL` | `Login via Authentik` | The single sign-on button's text. With both logins on, the local one is under a "Local login" disclosure below it |
| `OIDC_ADMIN_GROUP` | unset | Members of this group are admins. Unset: nobody who logs in by single sign-on is (a warning is logged). Authentik puts group names in the ID token's `groups` claim with the `profile` scope |
| `OIDC_GROUPS_CLAIM` | `groups` | The ID token claim that lists the user's groups (a list of names, or one name) |
| `SESSION_DAYS` | `30` | Days a login lasts |

## Topics feed

| Variable | Default | Meaning |
|----------|---------|---------|
| `RAG_TOPICS_URL` | `https://members.pdxhackerspace.org/rag.json` | JSON feed of topic buttons; its `events` and `occurrences` are stored too |
| `TOPICS_CACHE_TTL_SECONDS` | `300` | How long to cache the feed |

## Events

The `find_events` tool, answering past and upcoming event questions from
[EventManager](plans/event-manager-events-api.md). Unset, the bot gets
upcoming events from the topics feed as before.

| Variable | Default | Meaning |
|----------|---------|---------|
| `EVENTS_API_URL` | unset | EventManager's base URL, e.g. `https://events.example.org`; the tool queries `{EVENTS_API_URL}/api/v1/occurrences`, and points members to `{EVENTS_API_URL}/calendar` when it's down. Set, the index's occurrence points (`record_type: occurrence`) are left out of retrieval |
| `EVENTS_API_TOKEN` | unset | Secret. Bearer token for the query API; EventManager decides from it what the bot may see |
| `EVENTS_API_TIMEOUT_SECONDS` | `3` | Per query, at least 0.1 |
| `EVENTS_MODE` | `tool` | `tool`: the model calls `find_events` when it needs to. `prefetch`: no tool; the next `EVENTS_PREFETCH_LIMIT` events are added to every chat's sources, for models or servers that can't call tools (the most recent past ones too when the question's words are about the past, such as "last" or "ago"). In `tool` mode, a server that refuses a request with tools gets the prefetch for that chat |
| `EVENTS_PREFETCH_LIMIT` | `5` | Events prefetched, 1-20 |

## Parts inventory

The `find_parts` tool, answering questions about electronic components and
other parts from [Part-DB](https://docs.part-db.de/), through its built-in
MCP server at `{PARTDB_URL}/mcp`. Unset, there is no such tool.

In Part-DB (2.14.1 or later):

1. Turn the MCP server on: System settings > AI > Enable MCP endpoint, or
   `MCP_ENABLED=1` in its environment. Leave MCP editing off; the bot only
   searches.
2. Create an API token with the Read-Only scope, for a user with the "Use MCP
   tools" permission who can read parts. Members see whatever parts that
   user can see.
3. If the log says HTTP 403 with a good token, check `TRUSTED_HOSTS` in
   Part-DB includes the host name in `PARTDB_URL`.

The model must be able to call tools. `EVENTS_MODE=prefetch` has no
equivalent for parts: `find_parts` is still offered in that mode, and if the
LLM server refuses tools, answers come without the inventory.

| Variable | Default | Meaning |
|----------|---------|---------|
| `PARTDB_URL` | unset | Part-DB's base URL, e.g. `https://parts.example.org`. Answers link to `{PARTDB_URL}/part/<id>/info`, so use the address members open |
| `PARTDB_API_TOKEN` | unset | Secret. Part-DB API token; required with `PARTDB_URL` |
| `PARTDB_TIMEOUT_SECONDS` | `10` | For a whole lookup (several requests), at least 0.1 |

## Qdrant (retrieval)

The collections and payload come from the shared RAG pipeline: each point
has `text`, `title`, `heading_path`, `url`, `source`, `tier`, `authority`
(5 policy/sign ... 1 Slack fact), optional `stale_after` and
`superseded_by`, and a dense and a sparse (BM25) vector. Each collection is
searched both ways and the results fused with reciprocal rank fusion. The
sparse query's text is embedded by Qdrant itself (server-side BM25
inference, `qdrant/bm25`); check that the running Qdrant supports it and
that the ingester's vector names match. If the hybrid query fails, dense
search alone is used. A configured collection that doesn't exist yet (such
as `hs_catalog` before its ingester has run) is skipped, and looked for
again every 5 minutes.

| Variable | Default | Meaning |
|----------|---------|---------|
| `QDRANT_URL` | `http://localhost:6333` | Qdrant server |
| `QDRANT_API_KEY` | unset | Secret. Qdrant API key; use one that can read only the member bot's collections |
| `RAG_COLLECTIONS` | `hs_member,hs_catalog` | Comma-separated collections to search. Never `hs_public` alone for the member bot; never the member collections for the public bot |
| `RAG_CANDIDATES` | `50` | Hits per collection from the fused search, for the reranker to choose from. Every hit is reranked, so on a slow reranker fewer (e.g. `20`) answer much faster |
| `RAG_TOP_N` | `8` | Chunks given to the model |
| `RAG_DENSE_VECTOR` | `dense` | Name of the dense vector; `none` for an unnamed vector |
| `RAG_SPARSE_VECTOR` | `sparse` | Name of the sparse (BM25) vector; `none` for dense-only search |
| `RAG_SPARSE_MODEL` | `qdrant/bm25` | Model Qdrant uses to embed the sparse query; must match the ingester's |
| `RAG_MIN_SCORE` | `0.5` | Lowest similarity to keep, in dense-only search only (fused scores are rank-based) |
| `RAG_ALLOWED_TIERS` | `public,member` | Points with any other `tier` are never used, whatever collection they are in. `admin` is refused |
| `RAG_AUTHORITY_WEIGHT` | `0.1` | How much authority lifts a chunk: relevance is scaled 0-1 over the candidates and a chunk gets up to this much more for authority 5. `0` is relevance alone. A policy or sign chunk with scaled relevance of at least 0.5 is always included |
| `RAG_DIVERSITY_MIN_RELEVANCE` | `0.5` | Breadth of sources. A kind of source (the payload's `source`: the library catalog, audiobooks, Slack...) with no chunk among the chosen ones gets one place, taken from a kind that has several, if its best chunk's scaled relevance is at least this. A kind with nothing that good gets none. At most half the chunks are replaced. `1` turns it off |

## Conversation and answers

| Variable | Default | Meaning |
|----------|---------|---------|
| `CHAT_HISTORY_TURNS` | `6` | Earlier messages of the conversation used to rewrite the question into a search query and sent to the model. `0` treats every question alone |
| `NO_ANSWER_MESSAGE` | a pointer to the wiki, Slack and the open house | The answer when nothing relevant is found; the model isn't asked |

## Embeddings

Queries are embedded with an OpenAI-compatible embeddings API
(`POST {EMBEDDING_URL}/embeddings`, [API reference](https://platform.openai.com/docs/api-reference/embeddings/create)),
such as OpenAI, Hugging Face TEI, Infinity, vLLM or llama.cpp's
`llama-server`. It must be the model the collections were ingested with. If the server is unreachable, RAG is skipped.

| Variable | Default | Meaning |
|----------|---------|---------|
| `EMBEDDING_URL` | `http://localhost:8080/v1` | Base URL including `/v1`, e.g. `https://api.openai.com/v1` |
| `EMBEDDING_API_KEY` | unset | Secret. Sent as `Authorization: Bearer ...` |
| `EMBEDDING_MODEL` | `nomic-ai/modernbert-embed-base` | Model name the server knows |
| `EMBEDDING_QUERY_PREFIX` | the model's own (below) | Put in front of every query. `none` for no prefix; `\n` is a newline; a space is added if it doesn't end in whitespace |
| `EMBEDDING_CONTEXT_LENGTH` | `8192` | Tokens the model accepts; longer queries are cut (the prefix is kept whole) |
| `EMBEDDING_TIMEOUT_SECONDS` | `30` | Timeout for each embedding request |

With `EMBEDDING_QUERY_PREFIX` unset, these models get their prefix by name
(case ignored, with or without the `org/` part); others get none. The
ingester must embed documents with the matching document prefix.

| Model | Query prefix | Document prefix | Dimensions | Context |
|-------|--------------|-----------------|------------|---------|
| `nomic-ai/modernbert-embed-base` (default) | `search_query: ` | `search_document: ` | 768 (Matryoshka 256) | 8192 |
| `nomic-ai/nomic-embed-text-v1.5` | `search_query: ` | `search_document: ` | 768 | 8192 |
| `intfloat/e5-large-v2`, `intfloat/multilingual-e5-large` | `query: ` | `passage: ` | 1024 | 512 |
| `mixedbread-ai/mxbai-embed-large-v1` | `Represent this sentence for searching relevant passages: ` | none | 1024 | 512 |
| `Qwen/Qwen3-Embedding-0.6B` | `Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:` | none | 1024 | 32768 |
| OpenAI `text-embedding-3-small` / `-large` | none | none | 1536 / 3072 | 8191 |

## Reranking

An optional second pass after the search. The `RAG_CANDIDATES` hits from
every collection are sent with the query to a cross-encoder reranker,
which scores how well each chunk (with its title and heading) answers it;
the authority pass then picks the best `RAG_TOP_N` for the model, from
whichever collections they come from. Reranking is off unless `RERANK_URL`
is set, and if the reranker fails the search order is used.
`RERANK_MIN_SCORE` drops weak chunks; if none are left, the bot gives the
no-answer message.

| Variable | Default | Meaning |
|----------|---------|---------|
| `RERANK_URL` | unset (off) | Base URL; requests go to `{RERANK_URL}/rerank` |
| `RERANK_API` | `jina` | `jina`: Jina/Cohere format (`documents` in, `results[].relevance_score` out), spoken by Jina, Cohere, llama.cpp, vLLM and Infinity. `tei`: Hugging Face text-embeddings-inference format (`texts` in, `[{index, score}]` out) |
| `RERANK_API_KEY` | unset | Secret. Sent as `Authorization: Bearer ...` |
| `RERANK_MODEL` | `BAAI/bge-reranker-v2-m3` | Model name (not sent with `tei`, which serves one model) |
| `RERANK_MIN_SCORE` | unset | Drop chunks scored below this. The scale depends on the server and model (TEI returns 0-1; llama.cpp can return raw scores, about -11 to 4 for `bge-reranker-v2-m3`), so check a few `rerank_score` values in chat responses first |
| `RERANK_CONTEXT_LENGTH` | `8192` | Tokens per question + chunk pair; the question gets at most a quarter, chunks are cut to fit the rest. Tokens are estimated generously (1.5 per word or one per 3 characters), so a chunk can be cut a little shorter than it needs to be. The pipeline's chunks are 300-500 tokens, so `512` loses little and reranks much faster. If the log shows the reranker refusing with 400 or 413, this is probably larger than the model's context |
| `RERANK_TIMEOUT_SECONDS` | `30` | Timeout for each rerank request |

Where to get one (any of these serve the default model):

| Server | Start it | Settings |
|--------|----------|----------|
| llama.cpp | `llama-server -m <reranker>.gguf --reranking --port 8012` | `RERANK_URL=http://localhost:8012/v1` |
| vLLM | `vllm serve BAAI/bge-reranker-v2-m3` | `RERANK_URL=http://localhost:8000/v1` |
| [Hugging Face TEI](https://huggingface.github.io/text-embeddings-inference/) | `docker run -p 8080:80 ghcr.io/huggingface/text-embeddings-inference:cpu-1.9 --model-id BAAI/bge-reranker-v2-m3` (`cpu-arm64-1.9` on ARM) | `RERANK_URL=http://localhost:8080`, `RERANK_API=tei` |
| Infinity | its `/rerank` endpoint | `RERANK_URL=<base URL>` |
| Jina AI | hosted | `RERANK_URL=https://api.jina.ai/v1`, `RERANK_API_KEY` |
| Cohere | hosted | `RERANK_URL=https://api.cohere.com/v2`, `RERANK_API_KEY` |

Reranker models:

| Model | Languages | Context | License | Notes |
|-------|-----------|---------|---------|-------|
| `BAAI/bge-reranker-v2-m3` (default) | multilingual | 8192 | Apache-2.0 | |
| `Alibaba-NLP/gte-reranker-modernbert-base` | English | 8192 | Apache-2.0 | Smaller and faster |
| `BAAI/bge-reranker-base`, `-large` | English, Chinese | 512 | MIT | Set `RERANK_CONTEXT_LENGTH=512` |
| `mixedbread-ai/mxbai-rerank-base-v1` | English | 512 | Apache-2.0 | Set `RERANK_CONTEXT_LENGTH=512` |
| `jinaai/jina-reranker-v2-base-multilingual` | multilingual | 1024 | CC-BY-NC-4.0 | Non-commercial use only |

## Chat LLM

Answers come from an OpenAI-compatible chat completions API
(`POST {LLM_URL}/chat/completions`, [API reference](https://platform.openai.com/docs/api-reference/chat/create)),
such as OpenAI, llama.cpp's `llama-server`, vLLM, LM Studio or LiteLLM.
The server is set only here; the UI can pick a model from the ones it lists
at `GET {LLM_URL}/models`, or leave it on the default.

| Variable | Default | Meaning |
|----------|---------|---------|
| `LLM_URL` | `http://localhost:8080/v1` | Base URL including `/v1`, e.g. `https://api.openai.com/v1` |
| `LLM_API_KEY` | unset | Secret. Sent as `Authorization: Bearer ...` (chat, model list, status check) |
| `LLM_MODEL` | unset | Model used unless one is picked in the UI. Unset: the first model the server lists, which suits `llama-server` (it serves one) |
| `DEFAULT_SYSTEM_PROMPT` | the member bot's instructions (entering and leaving, "where is", the library), introducing it by `BOT_NAME` | The bot's own prompt until one is saved in the UI. It always follows the fixed answering rules in `llm.ANSWERING_RULES`, which can't be changed |
| `LLM_TIMEOUT_SECONDS` | `180` | Timeout for each chat request |
| `LLM_RETRY_ATTEMPTS` | `2` | Attempts per chat request when the connection fails or times out |
| `LLM_RETRY_BACKOFF_SECONDS` | `0.5` | Wait before retrying; the nth retry waits n times this |
| `LLM_EXTRA_BODY` | unset | A JSON object merged into every chat request body (answers and the query rewrite), for server-specific options. It can't set `model`, `messages` or `stream`, and the bot's own fields (`temperature`, `top_p`, `max_tokens`, `seed`) win. See [Reasoning models](#reasoning-models) |

### Reasoning models

A reasoning ("thinking") model writes its reasoning before the answer, and
the reasoning counts against `max_tokens` (512 by default in the UI). It
can use them all and answer nothing; the bot then reports why instead of
showing an empty answer. Turn reasoning off for this bot: its answers come
from the sources, so it gains little from it.

| Model / server | `LLM_EXTRA_BODY` | Or on the server |
|----------------|------------------|------------------|
| Qwen3 and other chat templates with `enable_thinking`, on llama.cpp or vLLM | `{"chat_template_kwargs": {"enable_thinking": false}}` | llama.cpp: `--reasoning-budget 0`; vLLM: `--default-chat-template-kwargs '{"enable_thinking": false}'` |
| gpt-oss, OpenAI reasoning models | `{"reasoning_effort": "low"}` (can't be fully off) | |

A server ignores fields it doesn't understand, but a router in between
(LiteLLM, llama-swap) may reject or drop them; both can also set these per
model themselves.

`DEFAULT_PROVIDER`, `DEFAULT_LLM_BASE_URL`, `DEFAULT_MODEL` and
`OLLAMA_API_KEY` were replaced by the variables above in 0.8.0;
`RAG_COLLECTION_1` ... `_5` (use `RAG_COLLECTIONS`), `RAG_TOP_K`,
`RAG_TOP_K_EVENTS`, `RAG_TOP_K_SLACK`, `RAG_TOP_K_CALIBRE` (use
`RAG_CANDIDATES` and `RAG_TOP_N`), `RERANK_CANDIDATES` and `RERANK_TOP_N`
in 0.9.0. The app won't start while any of them is set, so a stale `.env`
can't silently change what it does.

## Docker (not read by the app)

| Variable | Meaning |
|----------|---------|
| `APP_VERSION` | Image tag `docker-compose.prod.yaml` runs; default `latest` |

## Publishing (not read by the app)

| Variable | Meaning |
|----------|---------|
| `UV_PUBLISH_TOKEN` | PyPI API token, only for publishing by hand with `uv publish`. Releases from GitHub don't need it. |
