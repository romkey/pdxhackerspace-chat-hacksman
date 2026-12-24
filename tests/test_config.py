from pathlib import Path

import pytest

from chat_hacksman.config import ConfigError, Settings, known_query_prefix, parse_prefix


def test_defaults() -> None:
    settings = Settings.from_env({})
    assert settings == Settings()
    assert settings.db_path == Path("data/chat_hacksman.db")
    assert settings.embedding_url == "http://localhost:8080/v1"
    assert settings.embedding_model == "nomic-ai/modernbert-embed-base"
    assert settings.embedding_query_prefix == "search_query: "
    assert settings.embedding_api_key is None
    assert not settings.login_required
    assert settings.oidc_login_label == "Login via Authentik"


def test_bot_name_defaults_and_names_the_bot_in_the_prompt() -> None:
    default = Settings.from_env({})
    assert default.bot_name == "Chat Hacksman"
    assert default.default_system_prompt.startswith("You are Chat Hacksman, ")

    named = Settings.from_env({"BOT_NAME": "  Hackerspace Helper "})
    assert named.bot_name == "Hackerspace Helper"
    assert named.default_system_prompt.startswith("You are Hackerspace Helper, ")


def test_saved_prompt_wins_over_bot_name() -> None:
    settings = Settings.from_env({"BOT_NAME": "Helper", "DEFAULT_SYSTEM_PROMPT": "Be brief."})
    assert settings.bot_name == "Helper"
    assert settings.default_system_prompt == "Be brief."


def test_collections_default_to_the_member_bots() -> None:
    assert Settings.from_env({}).rag_collections == ("hs_member", "hs_catalog")
    assert Settings.from_env({"RAG_COLLECTIONS": " a, b ,a,"}).rag_collections == ("a", "b")


def test_reads_retrieval_settings() -> None:
    env = {
        "RAG_CANDIDATES": "30",
        "RAG_TOP_N": "5",
        "RAG_DENSE_VECTOR": "none",
        "RAG_SPARSE_VECTOR": "bm25",
        "RAG_SPARSE_MODEL": "Qdrant/bm25",
        "RAG_ALLOWED_TIERS": "member",
        "RAG_AUTHORITY_WEIGHT": "0.2",
        "RAG_DIVERSITY_MIN_RELEVANCE": "0.7",
        "CHAT_HISTORY_TURNS": "0",
        "NO_ANSWER_MESSAGE": "Ask in #general.",
    }
    settings = Settings.from_env(env)
    assert (settings.rag_candidates, settings.rag_top_n) == (30, 5)
    assert (settings.rag_dense_vector, settings.rag_sparse_vector) == ("", "bm25")
    assert settings.rag_sparse_model == "Qdrant/bm25"
    assert settings.rag_allowed_tiers == ("member",)
    assert settings.rag_authority_weight == 0.2
    assert settings.rag_diversity_min_relevance == 0.7
    assert settings.chat_history_turns == 0
    assert settings.no_answer_message == "Ask in #general."
    defaults = Settings.from_env({})
    assert (defaults.rag_dense_vector, defaults.rag_sparse_vector) == ("dense", "sparse")
    assert defaults.rag_allowed_tiers == ("public", "member")


def test_admin_tier_is_never_allowed() -> None:
    with pytest.raises(ConfigError, match="never include admin"):
        Settings.from_env({"RAG_ALLOWED_TIERS": "member,Admin"})


def test_reads_secrets_and_optional_values() -> None:
    env = {
        "LOCAL_LOGIN_USERNAME": "demo",
        "LOCAL_LOGIN_PASSWORD": "dummy-password",
        "LLM_API_KEY": "dummy-llm-key",
        "EMBEDDING_API_KEY": "dummy-embedding-key",
        "QDRANT_API_KEY": "",
        "SENTRY_DSN": "https://public@example.ingest.sentry.io/1",
    }
    settings = Settings.from_env(env)
    assert settings.local_login_enabled
    assert settings.login_required
    assert not settings.oidc_enabled
    assert settings.llm_api_key == "dummy-llm-key"
    assert settings.embedding_api_key == "dummy-embedding-key"
    assert settings.qdrant_api_key is None
    assert settings.sentry_dsn == "https://public@example.ingest.sentry.io/1"


def test_reads_oidc_settings() -> None:
    env = {
        "OIDC_ISSUER": "https://auth.example.org/application/o/chat/",
        "OIDC_CLIENT_ID": "dummy-client",
        "OIDC_CLIENT_SECRET": "dummy-secret",
        "OIDC_LOGIN_LABEL": "Log in with the member account",
        "OIDC_REDIRECT_URI": "https://chat.example.org/auth/oidc/callback",
        "SESSION_DAYS": "7",
    }
    settings = Settings.from_env(env)
    assert settings.oidc_enabled
    assert settings.login_required
    assert not settings.local_login_enabled
    assert settings.oidc_issuer == "https://auth.example.org/application/o/chat"
    assert settings.oidc_client_secret == "dummy-secret"  # noqa: S105
    assert settings.oidc_scopes == "openid profile email"
    assert settings.oidc_login_label == "Log in with the member account"
    assert settings.oidc_redirect_uri == "https://chat.example.org/auth/oidc/callback"
    assert settings.session_days == 7


@pytest.mark.parametrize(
    ("env", "message"),
    [
        ({"LOCAL_LOGIN_USERNAME": "demo"}, "LOCAL_LOGIN_PASSWORD"),
        ({"LOCAL_LOGIN_PASSWORD": "dummy"}, "LOCAL_LOGIN_USERNAME"),
        ({"OIDC_ISSUER": "https://auth.example.org"}, "OIDC_CLIENT_ID"),
        ({"OIDC_CLIENT_ID": "dummy"}, "OIDC_ISSUER"),
        ({"OIDC_ISSUER": "auth.example.org", "OIDC_CLIENT_ID": "x"}, "http:// or https://"),
        ({"SESSION_DAYS": "0"}, "SESSION_DAYS"),
    ],
)
def test_rejects_half_configured_login(env: dict[str, str], message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        Settings.from_env(env)


def test_reads_numbers() -> None:
    env = {
        "APP_PORT": "9000",
        "RAG_MIN_SCORE": "0.25",
        "EMBEDDING_CONTEXT_LENGTH": "2048",
        "LLM_TIMEOUT_SECONDS": "60",
    }
    settings = Settings.from_env(env)
    assert settings.port == 9000
    assert settings.rag_min_score == 0.25
    assert settings.embedding_context_length == 2048
    assert settings.llm_timeout_seconds == 60.0


def test_strips_trailing_slash_from_urls() -> None:
    assert Settings.from_env({"EMBEDDING_URL": "https://api.openai.com/v1/"}).embedding_url == (
        "https://api.openai.com/v1"
    )


@pytest.mark.parametrize(
    ("name", "value", "message"),
    [
        ("APP_PORT", "eighty", "APP_PORT must be a whole number"),
        ("APP_PORT", "0", "APP_PORT must be at least 1"),
        ("APP_PORT", "65536", "APP_PORT must be 1-65535"),
        ("RAG_TOP_N", "0", "RAG_TOP_N must be at least 1"),
        ("RAG_CANDIDATES", "0", "RAG_CANDIDATES must be at least 1"),
        ("RAG_MIN_SCORE", "high", "RAG_MIN_SCORE must be a number"),
        ("LLM_TIMEOUT_SECONDS", "-1", "LLM_TIMEOUT_SECONDS must be at least"),
        ("LOG_LEVEL", "loud", "LOG_LEVEL"),
        ("LLM_URL", "localhost:8080", "LLM_URL must be an http"),
        ("EMBEDDING_URL", "localhost:8080", "EMBEDDING_URL must be an http"),
        ("LLM_EXTRA_BODY", "{nope", "LLM_EXTRA_BODY must be a JSON object"),
        ("LLM_EXTRA_BODY", "[1, 2]", "LLM_EXTRA_BODY must be a JSON object"),
        ("LLM_EXTRA_BODY", '{"model": "x", "stream": true}', "can't set model, stream"),
    ],
)
def test_rejects_bad_values(name: str, value: str, message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        Settings.from_env({name: value})


@pytest.mark.parametrize(
    ("model", "prefix"),
    [
        ("nomic-ai/modernbert-embed-base", "search_query: "),
        ("modernbert-embed-base", "search_query: "),
        ("nomic-embed-text-v1.5", "search_query: "),
        ("nomic-ai/nomic-embed-text-v1.5:latest", "search_query: "),
        ("intfloat/e5-large-v2", "query: "),
        ("intfloat/multilingual-e5-large", "query: "),
        (
            "mixedbread-ai/mxbai-embed-large-v1",
            "Represent this sentence for searching relevant passages: ",
        ),
        (
            "Qwen/Qwen3-Embedding-0.6B",
            "Instruct: Given a web search query, retrieve relevant passages that answer the query"
            "\nQuery:",
        ),
        ("text-embedding-3-small", ""),
        ("text-embedding-3-large", ""),
        ("some/unknown-model", ""),
    ],
)
def test_known_query_prefix(model: str, prefix: str) -> None:
    assert known_query_prefix(model) == prefix


def test_query_prefix_follows_model_unless_set() -> None:
    assert Settings.from_env(
        {"EMBEDDING_MODEL": "intfloat/e5-large-v2"}
    ).embedding_query_prefix == ("query: ")
    env = {"EMBEDDING_MODEL": "intfloat/e5-large-v2", "EMBEDDING_QUERY_PREFIX": "none"}
    assert Settings.from_env(env).embedding_query_prefix == ""
    env = {"EMBEDDING_MODEL": "intfloat/e5-large-v2", "EMBEDDING_QUERY_PREFIX": ""}
    assert Settings.from_env(env).embedding_query_prefix == "query: "


@pytest.mark.parametrize(
    ("value", "prefix"),
    [
        ("none", ""),
        ("NONE", ""),
        ("search_query: ", "search_query: "),
        ("search_query:", "search_query: "),
        ("Instruct: find\\nQuery:", "Instruct: find\nQuery: "),
        ("Line\\n", "Line\n"),
    ],
)
def test_parse_prefix(value: str, prefix: str) -> None:
    assert parse_prefix(value) == prefix


def test_reranking_is_off_by_default() -> None:
    settings = Settings.from_env({})
    assert settings.rerank_url is None
    assert settings.rerank_api == "jina"
    assert settings.rerank_model == "BAAI/bge-reranker-v2-m3"
    assert settings.rerank_min_score is None


def test_reads_rerank_settings() -> None:
    env = {
        "RERANK_URL": "http://tei.local:8080/",
        "RERANK_API": "TEI",
        "RERANK_API_KEY": "dummy-rerank-key",
        "RERANK_MODEL": "Alibaba-NLP/gte-reranker-modernbert-base",
        "RERANK_MIN_SCORE": "0.1",
        "RERANK_CONTEXT_LENGTH": "512",
        "RERANK_TIMEOUT_SECONDS": "10",
    }
    settings = Settings.from_env(env)
    assert settings.rerank_url == "http://tei.local:8080"
    assert settings.rerank_api == "tei"
    assert settings.rerank_api_key == "dummy-rerank-key"
    assert settings.rerank_model == "Alibaba-NLP/gte-reranker-modernbert-base"
    assert settings.rerank_min_score == 0.1
    assert settings.rerank_context_length == 512
    assert settings.rerank_timeout_seconds == 10.0


@pytest.mark.parametrize(
    ("name", "value", "message"),
    [
        ("RERANK_API", "cohere", "RERANK_API must be one of jina, tei"),
        ("RERANK_URL", "tei.local", "RERANK_URL must be an http"),
        ("RERANK_MIN_SCORE", "low", "RERANK_MIN_SCORE must be a number"),
    ],
)
def test_rejects_bad_rerank_values(name: str, value: str, message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        Settings.from_env({name: value})


def test_llm_settings() -> None:
    defaults = Settings.from_env({})
    assert (defaults.llm_url, defaults.llm_api_key, defaults.llm_model) == (
        "http://localhost:8080/v1",
        None,
        "",
    )
    settings = Settings.from_env(
        {"LLM_URL": "https://api.openai.com/v1/", "LLM_MODEL": " gpt-4o-mini "}
    )
    assert settings.llm_url == "https://api.openai.com/v1"
    assert settings.llm_model == "gpt-4o-mini"


def test_llm_extra_body() -> None:
    assert Settings.from_env({}).llm_extra_body == {}
    assert Settings.from_env({"LLM_EXTRA_BODY": "  "}).llm_extra_body == {}
    settings = Settings.from_env(
        {"LLM_EXTRA_BODY": '{"chat_template_kwargs": {"enable_thinking": false}}'}
    )
    assert settings.llm_extra_body == {"chat_template_kwargs": {"enable_thinking": False}}


@pytest.mark.parametrize(
    ("name", "replacement"),
    [
        ("DEFAULT_PROVIDER", "LLM_URL"),
        ("DEFAULT_LLM_BASE_URL", "LLM_URL"),
        ("DEFAULT_MODEL", "LLM_MODEL"),
        ("OLLAMA_API_KEY", "LLM_API_KEY"),
        ("RAG_COLLECTION_1", "RAG_COLLECTIONS"),
        ("RAG_TOP_K_SLACK", "RAG_CANDIDATES and RAG_TOP_N"),
        ("RERANK_CANDIDATES", "RAG_CANDIDATES"),
        ("RERANK_TOP_N", "RAG_TOP_N"),
    ],
)
def test_rejects_removed_variables(name: str, replacement: str) -> None:
    with pytest.raises(ConfigError, match=f"{name} is no longer used; set {replacement}"):
        Settings.from_env({name: "x"})
    # Empty counts as unset, as everywhere else.
    Settings.from_env({name: ""})


def test_space_timezone_defaults_to_pacific() -> None:
    settings = Settings.from_env({})
    assert settings.space_timezone == "America/Los_Angeles"
    assert settings.tz.key == "America/Los_Angeles"


def test_space_timezone_is_read() -> None:
    assert Settings.from_env({"SPACE_TIMEZONE": " Europe/Berlin "}).tz.key == "Europe/Berlin"


@pytest.mark.parametrize("value", ["Mars/Olympus_Mons", "../../etc/passwd", "PST8PDT/x"])
def test_space_timezone_must_be_a_real_zone(value: str) -> None:
    with pytest.raises(ConfigError, match="SPACE_TIMEZONE"):
        Settings.from_env({"SPACE_TIMEZONE": value})


def test_events_are_off_by_default() -> None:
    settings = Settings.from_env({})
    assert not settings.events_enabled
    assert settings.events_api_url is None
    assert settings.events_mode == "tool"
    assert settings.events_prefetch_limit == 5
    assert settings.events_api_timeout_seconds == 3.0


def test_events_settings_are_read() -> None:
    settings = Settings.from_env(
        {
            "EVENTS_API_URL": "https://events.example/",
            "EVENTS_API_TOKEN": "x",
            "EVENTS_API_TIMEOUT_SECONDS": "1.5",
            "EVENTS_MODE": " Prefetch ",
            "EVENTS_PREFETCH_LIMIT": "20",
        }
    )
    assert settings.events_enabled
    assert settings.events_api_url == "https://events.example"
    assert settings.events_api_token == "x"  # noqa: S105 - a test value
    assert settings.events_api_timeout_seconds == 1.5
    assert settings.events_mode == "prefetch"
    assert settings.events_prefetch_limit == 20


@pytest.mark.parametrize(
    ("env", "message"),
    [
        ({"EVENTS_API_URL": "events.example"}, "EVENTS_API_URL must be an http"),
        ({"EVENTS_MODE": "magic"}, "EVENTS_MODE must be one of tool, prefetch"),
        ({"EVENTS_PREFETCH_LIMIT": "0"}, "EVENTS_PREFETCH_LIMIT must be at least 1"),
        ({"EVENTS_PREFETCH_LIMIT": "21"}, "EVENTS_PREFETCH_LIMIT must be at most 20"),
        ({"EVENTS_API_TIMEOUT_SECONDS": "0"}, "EVENTS_API_TIMEOUT_SECONDS must be at least"),
    ],
)
def test_bad_events_settings(env: dict[str, str], message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        Settings.from_env(env)


def test_partdb_is_off_by_default() -> None:
    settings = Settings.from_env({})
    assert settings.partdb_url is None
    assert settings.partdb_timeout_seconds == 10.0


@pytest.mark.parametrize("url", ["https://parts.example/", "https://parts.example/mcp"])
def test_partdb_settings_are_read(url: str) -> None:
    settings = Settings.from_env(
        {"PARTDB_URL": url, "PARTDB_API_TOKEN": "tcp_x", "PARTDB_TIMEOUT_SECONDS": "4"}
    )
    assert settings.partdb_url == "https://parts.example"
    assert settings.partdb_api_token == "tcp_x"  # noqa: S105 - a test value
    assert "tcp_x" not in repr(settings)
    assert settings.partdb_timeout_seconds == 4.0


@pytest.mark.parametrize(
    ("env", "message"),
    [
        ({"PARTDB_URL": "parts.example"}, "PARTDB_URL must be an http"),
        ({"PARTDB_URL": "https://parts.example"}, "PARTDB_URL needs PARTDB_API_TOKEN"),
        ({"PARTDB_TIMEOUT_SECONDS": "0"}, "PARTDB_TIMEOUT_SECONDS must be at least"),
    ],
)
def test_bad_partdb_settings(env: dict[str, str], message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        Settings.from_env(env)
