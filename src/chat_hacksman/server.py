"""The FastAPI app: chat, settings, history, feedback, topics and model endpoints.

create_app() builds it from Settings; nothing here reads the environment.
"""

import asyncio
import hashlib
import json
import logging
import re
import socket
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from time import perf_counter

# Any: feed payloads and chat metrics are untyped JSON.
from typing import Annotated, Any
from urllib.parse import parse_qs, urlencode, urlparse

import httpx
from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import (
    HTMLResponse,
    JSONResponse,
    RedirectResponse,
    Response,
    StreamingResponse,
)
from fastapi.staticfiles import StaticFiles

from chat_hacksman import __version__, debug
from chat_hacksman.auth import (
    SESSION_COOKIE,
    OidcClient,
    OidcError,
    Viewer,
    hash_token,
    local_login_valid,
    login_page,
    new_session_token,
    safe_next,
)
from chat_hacksman.citations import renumber_citations
from chat_hacksman.config import Settings
from chat_hacksman.database import open_database
from chat_hacksman.events import EventsService, EventsTool
from chat_hacksman.llm import (
    LlmError,
    LlmResult,
    LlmService,
    StreamState,
    ToolActivity,
    ToolRunner,
)
from chat_hacksman.models import (
    AppSettings,
    ChatRequest,
    ChatResponse,
    ChatTurn,
    ContextChunk,
    EventRecord,
    FeedbackCreateRequest,
    FeedbackRecord,
    FeedbackUpdateRequest,
    HistoryRecord,
    LlmStatusResponse,
    MetaResponse,
    ModelsResponse,
    NegativeFeedbackItem,
    NegativeFeedbackReport,
    OccurrenceRecord,
    RagCollectionsResponse,
    SettingsUpdate,
    SidebarContent,
    SidebarUpdate,
    TimingStatsResponse,
    UnansweredGroup,
    UnansweredQuestion,
    UnansweredReport,
    UserSummary,
    WhoAmIResponse,
)
from chat_hacksman.partdb import PartDbService, PartsTool
from chat_hacksman.rag import RagService
from chat_hacksman.rerank import Reranker
from chat_hacksman.sidebar import DEFAULT_QUESTIONS, clean_html, clean_questions, default_html
from chat_hacksman.slack_channels import (
    channels_in_sources,
    prompt_note,
    remove_unknown,
    storage_labels,
)
from chat_hacksman.storage import Storage
from chat_hacksman.timing import EVENTS, FINISH, LLM, REWRITE, TTFT, StageTimer
from chat_hacksman.tools import ToolSet
from chat_hacksman.topics import TopicsFetchError, TopicsService

logger = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).parent / "static"
# Reachable without logging in.
PUBLIC_PATHS = frozenset(
    {"/health", "/healthz", "/login", "/logout", "/auth/oidc/login", "/auth/oidc/callback"}
)
# Added to a streamed answer saved after the browser went away.
INTERRUPTED_NOTE = "\n\n_(The browser disconnected before the answer finished.)_"


@dataclass(slots=True)
class Services:
    """What the endpoints use, built once per app."""

    settings: Settings
    storage: Storage
    topics: TopicsService
    rag: RagService
    llm: LlmService
    # The find_events tool, if EVENTS_API_URL is set.
    events: EventsTool | None = None
    # The find_parts tool, if PARTDB_URL is set.
    parts: PartsTool | None = None


def build_services(settings: Settings) -> Services:
    default_settings = AppSettings(
        system_prompt=settings.default_system_prompt,
        enabled_rag_collections=list(settings.rag_collections),
    )
    storage = Storage(
        open_database(db_path=settings.db_path, database_url=settings.database_url),
        default_settings=default_settings,
    )
    events = (
        EventsTool(
            service=EventsService(
                base_url=settings.events_api_url,
                token=settings.events_api_token,
                timeout_seconds=settings.events_api_timeout_seconds,
            ),
            tz=settings.tz,
            prefetch_limit=settings.events_prefetch_limit,
        )
        if settings.events_api_url
        else None
    )
    parts = (
        PartsTool(
            service=PartDbService(
                base_url=settings.partdb_url,
                token=settings.partdb_api_token,
                timeout_seconds=settings.partdb_timeout_seconds,
            ),
            tz=settings.tz,
        )
        if settings.partdb_url
        else None
    )
    return Services(
        settings=settings,
        storage=storage,
        topics=TopicsService(settings.topics_url, settings.topics_cache_ttl_seconds),
        rag=RagService(
            qdrant_url=settings.qdrant_url,
            qdrant_api_key=settings.qdrant_api_key,
            collections=list(settings.rag_collections),
            embedding_url=settings.embedding_url,
            embedding_model=settings.embedding_model,
            embedding_context_length=settings.embedding_context_length,
            candidates=settings.rag_candidates,
            top_n=settings.rag_top_n,
            min_score=settings.rag_min_score,
            dense_vector=settings.rag_dense_vector,
            sparse_vector=settings.rag_sparse_vector,
            sparse_model=settings.rag_sparse_model,
            allowed_tiers=settings.rag_allowed_tiers,
            authority_weight=settings.rag_authority_weight,
            diversity_min_relevance=settings.rag_diversity_min_relevance,
            embedding_timeout_seconds=settings.embedding_timeout_seconds,
            embedding_api_key=settings.embedding_api_key,
            embedding_query_prefix=settings.embedding_query_prefix,
            reranker=build_reranker(settings),
            rerank_min_score=settings.rerank_min_score,
            # With the events tool, dates come from EventManager, never the index.
            excluded_record_types=("occurrence",) if events else (),
        ),
        llm=LlmService(
            base_url=settings.llm_url,
            api_key=settings.llm_api_key,
            default_model=settings.llm_model,
            request_timeout_seconds=settings.llm_timeout_seconds,
            retry_attempts=settings.llm_retry_attempts,
            retry_backoff_seconds=settings.llm_retry_backoff_seconds,
            extra_body=settings.llm_extra_body,
        ),
        events=events,
        parts=parts,
    )


def build_reranker(settings: Settings) -> Reranker | None:
    """The reranker, if RERANK_URL is set; reranking is off otherwise."""
    if settings.rerank_url is None:
        return None
    return Reranker(
        url=settings.rerank_url,
        model=settings.rerank_model,
        api=settings.rerank_api,
        api_key=settings.rerank_api_key,
        timeout_seconds=settings.rerank_timeout_seconds,
        context_length=settings.rerank_context_length,
    )


def _is_https(request: Request) -> bool:
    forwarded = request.headers.get("x-forwarded-proto", "").split(",", 1)[0].strip().lower()
    return request.url.scheme == "https" or forwarded == "https"


def _external_url(request: Request, url: str) -> str:
    """url as the browser sees it: https when a TLS proxy says so."""
    if _is_https(request) and url.startswith("http://"):
        return "https://" + url.removeprefix("http://")
    return url


def asset_version() -> str:
    """A hash of the UI's scripts, so a changed script is never served from cache."""
    digest = hashlib.sha256()
    for path in sorted(STATIC_DIR.glob("*.js")):
        digest.update(path.read_bytes())
    return digest.hexdigest()[:12]


def _index_html() -> str:
    page = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
    return re.sub(r'(\.js)\?v=[^"]*"', rf'\1?v={asset_version()}"', page)


def _client_ip_from_request(request: Request) -> str:
    forwarded_for = request.headers.get("x-forwarded-for", "")
    if forwarded_for:
        first_ip = forwarded_for.split(",", 1)[0].strip()
        if first_ip:
            return first_ip
    real_ip = request.headers.get("x-real-ip", "").strip()
    if real_ip:
        return real_ip
    cf_ip = request.headers.get("cf-connecting-ip", "").strip()
    if cf_ip:
        return cf_ip
    if request.client and request.client.host:
        return request.client.host
    return "unknown"


def _resolve_host_ip(base_url: str) -> str:
    hostname = urlparse(base_url).hostname or ""
    if not hostname:
        return "unknown"
    try:
        return socket.gethostbyname(hostname)
    except OSError:
        return "unknown"


def _bearer_headers(api_key: str | None) -> dict[str, str]:
    return {"Authorization": f"Bearer {api_key}"} if api_key else {}


async def _check_llm_availability(base_url: str, api_key: str | None) -> bool:
    """Whether the server answers GET {base_url}/models at all (any status)."""
    url = base_url.rstrip("/") + "/models"
    try:
        async with httpx.AsyncClient(timeout=3.0, follow_redirects=True) as client:
            await client.get(url, headers=_bearer_headers(api_key))
    except httpx.HTTPError:
        return False
    return True


def _is_events_schedule_query(question: str) -> bool:
    tokens = set(question.strip().lower().split())
    schedule_words = {
        "event",
        "events",
        "upcoming",
        "next",
        "schedule",
        "when",
        "today",
        "tomorrow",
        "week",
        "month",
    }
    return bool(tokens & schedule_words)


def _build_fallback_events_context(services: Services, limit: int = 3) -> list[ContextChunk]:
    now_unix = int(datetime.now(tz=UTC).timestamp())
    cached_occurrences = services.topics.get_cached_occurrences()
    # Feed payloads are arbitrary JSON objects.
    selected_payloads: list[dict[str, Any]] = []
    for item in cached_occurrences:
        occurs_at_unix_raw = item.get("occurs_at_unix")
        if not isinstance(occurs_at_unix_raw, int):
            continue
        if occurs_at_unix_raw < now_unix:
            continue
        title = item.get("title") if isinstance(item.get("title"), str) else item.get("slug")
        if not isinstance(title, str) or not title.strip():
            event_obj = item.get("event")
            if isinstance(event_obj, dict):
                event_title = event_obj.get("title")
                if isinstance(event_title, str) and event_title.strip():
                    title = event_title
        if not isinstance(title, str) or not title.strip():
            title = "event"
        occurs_at = item.get("occurs_at")
        if not isinstance(occurs_at, str) or not occurs_at.strip():
            occurs_at = item.get("start_time")
        if not isinstance(occurs_at, str) or not occurs_at.strip():
            occurs_at = "unknown time"
        selected_payloads.append(
            {
                "occurs_at_unix": occurs_at_unix_raw,
                "title": title.strip(),
                "occurs_at": occurs_at.strip(),
                "open_to": item.get("open_to"),
                "duration": item.get("duration"),
            }
        )

    selected_payloads.sort(key=lambda row: int(row["occurs_at_unix"]))
    selected_payloads = selected_payloads[:limit]

    if not selected_payloads:
        rows = services.storage.get_occurrences(limit=200)
        upcoming = [row for row in rows if row.occurs_at_unix >= now_unix]
        selected = sorted(upcoming, key=lambda row: row.occurs_at_unix)[:limit]
        for row in selected:
            row_title = row.slug
            event_obj = row.payload.get("event")
            if isinstance(event_obj, dict):
                maybe_title = event_obj.get("title")
                if isinstance(maybe_title, str) and maybe_title.strip():
                    row_title = maybe_title.strip()
            selected_payloads.append(
                {
                    "title": row_title,
                    "occurs_at": row.occurs_at,
                    "open_to": row.open_to,
                    "duration": row.duration,
                }
            )

    out: list[ContextChunk] = []
    for payload in selected_payloads:
        title = str(payload["title"])
        text = f"{title} at {payload['occurs_at']}"
        open_to = payload.get("open_to")
        if isinstance(open_to, str) and open_to.strip():
            text += f" (open_to={open_to})"
        out.append(
            ContextChunk(
                collection="events feed",
                score=1.0,
                text=text,
                metadata={
                    "source": "event",
                    "title": title,
                    "tier": "member",
                    "authority": 3,
                    "updated_at": datetime.now(tz=UTC).isoformat(timespec="minutes"),
                    "start_time": payload["occurs_at"],
                    "duration": payload.get("duration"),
                },
            )
        )
    return out


@dataclass(slots=True)
class Prepared:
    """A question made ready to answer: what was searched and found."""

    search_query: str
    history: list[ChatTurn]
    context: list[ContextChunk]
    rewrite_latency_ms: float
    rag_latency_ms: float
    # The space's local time when the chat arrived: one Now line per chat.
    now: datetime
    # Tools the model may call while answering.
    tools: ToolRunner | None = None
    timer: StageTimer = field(default_factory=StageTimer)
    # The Slack channels that exist; None if that isn't known.
    slack_channels: frozenset[str] | None = None
    # The debug trace, when an admin asked for one.
    trace: debug.DebugTrace | None = None


def _doc_ids(context: list[ContextChunk]) -> list[str]:
    ids = (
        f"{chunk.metadata.get('source', chunk.collection)}:{chunk.metadata['doc_id']}"
        for chunk in context
        if isinstance(chunk.metadata.get("doc_id"), str | int)
    )
    return list(dict.fromkeys(ids))


def _topics(context: list[ContextChunk]) -> list[str]:
    topics: dict[str, None] = {}
    for chunk in context:
        values = chunk.metadata.get("topics")
        if isinstance(values, list):
            topics.update((str(value), None) for value in values if str(value).strip())
    return list(topics)


def create_app(settings: Settings, services: Services | None = None) -> FastAPI:
    """The app, with its routes bound to these settings and services."""
    svc = services or build_services(settings)
    config = svc.settings
    storage = svc.storage
    logger.info(
        "Configured Qdrant collections: %s",
        ",".join(config.rag_collections) if config.rag_collections else "(none)",
    )
    logger.info(
        "Chat LLM at %s, default model=%s",
        config.llm_url,
        config.llm_model or "(the server's first)",
    )
    if config.rerank_url:
        logger.info(
            "Reranking with model=%s at %s (api=%s)",
            config.rerank_model,
            config.rerank_url,
            config.rerank_api,
        )
    else:
        logger.info("Reranking is off; set RERANK_URL to turn it on")
    oidc = (
        OidcClient(
            issuer=config.oidc_issuer,
            client_id=config.oidc_client_id,
            client_secret=config.oidc_client_secret,
            scopes=config.oidc_scopes,
        )
        if config.oidc_issuer and config.oidc_client_id
        else None
    )
    if not config.login_required:
        logger.warning(
            "No login is configured, so anyone who can reach the app can use it, as an "
            "admin; set LOCAL_LOGIN_USERNAME and LOCAL_LOGIN_PASSWORD, or OIDC_ISSUER and "
            "OIDC_CLIENT_ID"
        )
    if oidc is not None and not config.oidc_admin_group:
        logger.warning(
            "OIDC_ADMIN_GROUP is unset, so nobody who logs in by single sign-on is an admin"
        )

    debug.install_log_handler()
    app = FastAPI(title="Chat Hacksman", version=__version__)
    app.state.services = svc
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    def available_collections(enabled: list[str]) -> list[str]:
        allowed = set(config.rag_collections)
        return [collection for collection in enabled if collection in allowed]

    def current_viewer(request: Request) -> Viewer | None:
        """Who is logged in; with no login configured, an anonymous admin."""
        if not config.login_required:
            return Viewer(username=None, is_admin=True)
        token = request.cookies.get(SESSION_COOKIE)
        return storage.get_login_session(hash_token(token)) if token else None

    def viewer(request: Request) -> Viewer:
        """A dependency: who is making this request (the middleware has
        already turned away anyone not logged in)."""
        found = current_viewer(request)
        if found is None:
            raise HTTPException(status_code=401, detail="Not logged in")
        return found

    def admin(request: Request) -> Viewer:
        """A dependency for admin-only endpoints."""
        found = viewer(request)
        if not found.is_admin:
            raise HTTPException(status_code=403, detail="Admins only")
        return found

    def own_rows(who: Viewer, user: str | None = None) -> str | None:
        """Whose rows to read or delete: an admin's choice (None is
        everyone's), and always a non-admin's own."""
        if who.is_admin:
            return user
        if user is not None and user != who.username:
            raise HTTPException(status_code=403, detail="Admins only")
        return who.username

    def render_login(
        next_path: str, error: str | None = None, status_code: int = 200, local_open: bool = False
    ) -> HTMLResponse:
        page = login_page(
            oidc_label=config.oidc_login_label if oidc else None,
            local_enabled=config.local_login_enabled,
            next_path=next_path,
            error=error,
            local_open=local_open,
            app_name=config.bot_name,
        )
        return HTMLResponse(page, status_code=status_code)

    def logged_in(request: Request, username: str, next_path: str, is_admin: bool) -> Response:
        """A redirect to next_path that sets a new session cookie."""
        token = new_session_token()
        max_age = config.session_days * 86400
        storage.create_login_session(
            hash_token(token),
            username,
            datetime.now(UTC) + timedelta(seconds=max_age),
            is_admin=is_admin,
        )
        response = RedirectResponse(next_path, status_code=303)
        response.set_cookie(
            SESSION_COOKIE,
            token,
            max_age=max_age,
            httponly=True,
            samesite="lax",
            secure=_is_https(request),
        )
        return response

    @app.middleware("http")
    async def require_login(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        if not config.login_required:
            return await call_next(request)
        if request.url.path in PUBLIC_PATHS or request.method == "OPTIONS":
            return await call_next(request)
        if current_viewer(request) is not None:
            return await call_next(request)
        if request.url.path.startswith("/api/"):
            return JSONResponse({"detail": "Not logged in"}, status_code=401)
        next_path = request.url.path + (f"?{request.url.query}" if request.url.query else "")
        return RedirectResponse("/login?" + urlencode({"next": next_path}), status_code=303)

    @app.get("/login", response_model=None)
    async def get_login(request: Request, next: str | None = None) -> Response:
        next_path = safe_next(next)
        if not config.login_required or current_viewer(request) is not None:
            return RedirectResponse(next_path, status_code=303)
        return render_login(next_path)

    @app.post("/login", response_model=None)
    async def post_login(request: Request) -> Response:
        form = parse_qs((await request.body()).decode("utf-8", errors="replace"))
        next_path = safe_next(form.get("next", ["/"])[0])
        username = form.get("username", [""])[0]
        password = form.get("password", [""])[0]
        if not config.local_login_enabled:
            return render_login(next_path, "Local login is turned off.", 403)
        if not local_login_valid(
            config.local_login_username, config.local_login_password, username, password
        ):
            logger.warning("Failed local login client_ip=%s", _client_ip_from_request(request))
            return render_login(next_path, "Wrong username or password.", 401, local_open=True)
        logger.info("Local login succeeded")
        # The one local account is the operator's: always an admin.
        return logged_in(request, username, next_path, is_admin=True)

    @app.get("/auth/oidc/login", response_model=None)
    async def oidc_login(request: Request, next: str | None = None) -> Response:
        next_path = safe_next(next)
        if oidc is None:
            return render_login(next_path, "Single sign-on is turned off.", 404)
        redirect_uri = config.oidc_redirect_uri or _external_url(
            request, str(request.url_for("oidc_callback"))
        )
        try:
            url = await oidc.authorization_url(redirect_uri, next_path)
        except OidcError as exc:
            logger.warning("OIDC login failed to start: %s", exc)
            return render_login(next_path, "Single sign-on is unavailable right now.", 502)
        return RedirectResponse(url, status_code=303)

    @app.get("/auth/oidc/callback", response_model=None)
    async def oidc_callback(
        request: Request,
        state: str = "",
        code: str = "",
        error: str | None = None,
        error_description: str | None = None,
    ) -> Response:
        if oidc is None:
            return render_login("/", "Single sign-on is turned off.", 404)
        if error:
            logger.warning("OIDC provider refused the login: %s %s", error, error_description)
            return render_login("/", "The single sign-on provider refused the login.", 401)
        try:
            user = await oidc.finish(state, code, config.oidc_groups_claim)
        except OidcError as exc:
            logger.warning("OIDC login failed: %s", exc)
            # The reason goes to the log only, not to the browser.
            return render_login("/", "Single sign-on failed; try again.", 401)
        is_admin = config.oidc_admin_group is not None and config.oidc_admin_group in user.groups
        logger.info("OIDC login succeeded admin=%s", is_admin)
        return logged_in(request, user.username, user.next_path, is_admin)

    @app.post("/logout", response_model=None)
    async def logout(request: Request) -> Response:
        token = request.cookies.get(SESSION_COOKIE)
        if token:
            storage.delete_login_session(hash_token(token))
        response = RedirectResponse("/login" if config.login_required else "/", status_code=303)
        response.delete_cookie(SESSION_COOKIE, httponly=True, samesite="lax")
        return response

    @app.get("/api/whoami", response_model=WhoAmIResponse)
    async def whoami(who: Annotated[Viewer, Depends(viewer)]) -> WhoAmIResponse:
        return WhoAmIResponse(
            login_required=config.login_required,
            username=who.username,
            is_admin=who.is_admin,
            admin_dropped=who.admin_dropped,
        )

    @app.post("/api/admin/drop", response_model=WhoAmIResponse)
    async def drop_admin(
        request: Request, who: Annotated[Viewer, Depends(admin)]
    ) -> WhoAmIResponse:
        """Turns this session into a member's, to see the app as members do;
        logging out and in again brings the admin role back."""
        token = request.cookies.get(SESSION_COOKIE)
        if not config.login_required or not token:
            raise HTTPException(status_code=409, detail="No login session to drop admin from")
        storage.drop_admin(hash_token(token))
        logger.info("An admin dropped their privileges for this session")
        return WhoAmIResponse(
            login_required=True, username=who.username, is_admin=False, admin_dropped=True
        )

    index_html = _index_html()

    @app.get("/")
    async def root() -> HTMLResponse:
        return HTMLResponse(index_html)

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok", "version": __version__}

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/api/meta", response_model=MetaResponse)
    async def get_meta() -> MetaResponse:
        return MetaResponse(app_name=config.bot_name, version=__version__, repo_url=config.repo_url)

    # The settings, model list, collections, timing reset and reports are
    # admins' only; the chat itself uses the saved settings for everyone.
    @app.get("/api/settings", response_model=AppSettings, dependencies=[Depends(admin)])
    async def get_settings() -> AppSettings:
        settings = storage.get_settings()
        if not settings.enabled_rag_collections and config.rag_collections:
            # Backward-compatible default for older stored settings payloads.
            settings.enabled_rag_collections = list(config.rag_collections)
            storage.save_settings(settings)
        return settings

    @app.put("/api/settings", response_model=AppSettings, dependencies=[Depends(admin)])
    async def put_settings(update: SettingsUpdate) -> AppSettings:
        settings = AppSettings.model_validate(update.model_dump())
        settings.enabled_rag_collections = available_collections(settings.enabled_rag_collections)
        storage.save_settings(settings)
        logger.info(
            "Saved settings model=%s enabled_rag_collections=%s",
            settings.model or "(default)",
            ",".join(settings.enabled_rag_collections) or "(none)",
        )
        return settings

    def current_sidebar() -> SidebarContent:
        saved = storage.get_sidebar()
        if saved is None:
            return SidebarContent(
                html=default_html(config.bot_name, parts_inventory=svc.parts is not None),
                questions=list(DEFAULT_QUESTIONS),
                is_default=True,
            )
        html, questions, updated_at, updated_by = saved
        return SidebarContent(
            html=html,
            questions=questions,
            is_default=False,
            updated_at=updated_at,
            updated_by=updated_by,
        )

    # Everyone reads the sidebar; admins edit it.
    @app.get("/api/sidebar", response_model=SidebarContent)
    async def get_sidebar() -> SidebarContent:
        return current_sidebar()

    @app.put("/api/sidebar", response_model=SidebarContent)
    async def put_sidebar(
        update: SidebarUpdate, who: Annotated[Viewer, Depends(admin)]
    ) -> SidebarContent:
        storage.save_sidebar(
            clean_html(update.html), clean_questions(update.questions), username=who.username
        )
        logger.info("Saved the sidebar")
        return current_sidebar()

    @app.delete("/api/sidebar", response_model=SidebarContent, dependencies=[Depends(admin)])
    async def delete_sidebar() -> SidebarContent:
        """Back to the default text and questions."""
        storage.reset_sidebar()
        logger.info("Reset the sidebar to its defaults")
        return current_sidebar()

    @app.get("/api/llm/status", response_model=LlmStatusResponse)
    async def get_llm_status() -> LlmStatusResponse:
        url = config.llm_url
        available = await _check_llm_availability(url, config.llm_api_key)
        now = datetime.now(UTC)
        previous = storage.get_llm_status(url)
        last_changed_at = now
        if previous is not None:
            previous_available, previous_changed_at, _previous_checked_at = previous
            if previous_available == available:
                last_changed_at = previous_changed_at
            else:
                logger.info(
                    "LLM availability changed url=%s ip=%s available=%s previous=%s",
                    url,
                    _resolve_host_ip(url),
                    available,
                    previous_available,
                )
        storage.upsert_llm_status(
            url=url, is_available=available, last_changed_at=last_changed_at, last_checked_at=now
        )
        return LlmStatusResponse(
            url=url, available=available, last_changed_at=last_changed_at, last_checked_at=now
        )

    @app.get(
        "/api/rag/collections", response_model=RagCollectionsResponse, dependencies=[Depends(admin)]
    )
    async def get_rag_collections() -> RagCollectionsResponse:
        settings = storage.get_settings()
        return RagCollectionsResponse(
            available_collections=list(config.rag_collections),
            enabled_collections=available_collections(settings.enabled_rag_collections),
        )

    @app.get("/api/models", response_model=ModelsResponse, dependencies=[Depends(admin)])
    async def get_models() -> ModelsResponse:
        try:
            models = await svc.llm.list_models()
        except LlmError as exc:
            logger.warning("Failed to list models url=%s error=%s", config.llm_url, exc)
            return ModelsResponse(default_model=config.llm_model, models=[], error=str(exc))
        return ModelsResponse(
            default_model=config.llm_model, models=sorted(models, key=str.casefold)
        )

    @app.get("/api/topics")
    async def get_topics() -> dict[str, list[str]]:
        try:
            topics = await svc.topics.get_topics()
        except TopicsFetchError as exc:
            logger.warning("Topics feed request failed: %s", exc)
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        events = svc.topics.get_cached_events()
        occurrences = svc.topics.get_cached_occurrences()
        if events:
            logger.info("Stored events from feed count=%d", storage.upsert_events(events))
        if occurrences:
            logger.info(
                "Stored occurrences from feed count=%d", storage.upsert_occurrences(occurrences)
            )
        return topics

    @app.get("/api/events")
    async def get_events(limit: int = Query(default=200, ge=1, le=1000)) -> list[EventRecord]:
        return storage.get_events(limit=limit)

    @app.get("/api/occurrences")
    async def get_occurrences(
        limit: int = Query(default=500, ge=1, le=5000),
    ) -> list[OccurrenceRecord]:
        return storage.get_occurrences(limit=limit)

    @app.get("/api/history")
    async def get_history(
        who: Annotated[Viewer, Depends(viewer)],
        limit: int = Query(default=50, ge=1, le=500),
        user: str | None = None,
    ) -> list[HistoryRecord]:
        """Your own chats; an admin sees everyone's, or one user's."""
        return storage.get_history(limit=limit, username=own_rows(who, user))

    @app.get("/api/feedback")
    async def get_feedback(
        who: Annotated[Viewer, Depends(viewer)],
        limit: int = Query(default=50, ge=1, le=500),
        user: str | None = None,
    ) -> list[FeedbackRecord]:
        """Your own feedback; an admin sees everyone's, or one user's."""
        return storage.get_feedback(limit=limit, username=own_rows(who, user))

    @app.post("/api/feedback")
    async def post_feedback(
        request: FeedbackCreateRequest, who: Annotated[Viewer, Depends(viewer)]
    ) -> dict[str, int]:
        if request.history_id is not None:
            exists, owner = storage.history_owner(request.history_id)
            # Someone else's chat is treated as missing, so ids can't be probed.
            if not exists or (not who.is_admin and owner != who.username):
                raise HTTPException(status_code=404, detail="No such chat")
        feedback_id = storage.append_feedback(request, username=who.username)
        logger.info(
            "Recorded feedback id=%s rating=%s history_id=%s",
            feedback_id,
            request.rating,
            request.history_id,
        )
        return {"id": feedback_id}

    @app.put("/api/feedback/{feedback_id}")
    async def put_feedback(
        feedback_id: int,
        request: FeedbackUpdateRequest,
        who: Annotated[Viewer, Depends(viewer)],
    ) -> dict[str, int]:
        """Changes your own grade of an answer; an admin can change anyone's."""
        exists, owner = storage.feedback_owner(feedback_id)
        # Someone else's feedback is treated as missing, so ids can't be probed.
        if not exists or (not who.is_admin and owner != who.username):
            raise HTTPException(status_code=404, detail="No such feedback")
        storage.update_feedback(feedback_id, rating=request.rating, text=request.text)
        logger.info("Updated feedback id=%s rating=%s", feedback_id, request.rating)
        return {"id": feedback_id}

    @app.delete("/api/history")
    async def delete_history(
        who: Annotated[Viewer, Depends(viewer)],
        everyone: bool = Query(default=False, alias="all"),
    ) -> dict[str, int]:
        """Deletes your own chats; an admin with all=true deletes everyone's.
        With no login, your own are the chats saved without a username."""
        if everyone and not who.is_admin:
            raise HTTPException(status_code=403, detail="Admins only")
        deleted_rows = storage.clear_history(username=who.username, everyone=everyone)
        logger.info("Cleared chat history all=%s rows=%d", everyone, deleted_rows)
        return {"deleted_rows": deleted_rows}

    @app.delete("/api/history/latest")
    async def delete_latest_history(who: Annotated[Viewer, Depends(viewer)]) -> dict[str, int]:
        """Deletes your own newest chat."""
        deleted_rows = storage.delete_latest_history(username=who.username)
        logger.info("Deleted most recent history row count=%d", deleted_rows)
        return {"deleted_rows": deleted_rows}

    @app.get("/api/users", response_model=list[UserSummary], dependencies=[Depends(admin)])
    async def get_users() -> list[UserSummary]:
        """Everyone who has logged in or chatted, with their counts."""
        return storage.list_users()

    @app.get("/api/timings", response_model=TimingStatsResponse)
    async def get_timings() -> TimingStatsResponse:
        """Average time per chat stage since the tally began (or was reset)."""
        return storage.get_timing_stats()

    @app.delete("/api/timings", response_model=TimingStatsResponse, dependencies=[Depends(admin)])
    async def delete_timings() -> TimingStatsResponse:
        """Start the tally again; saved chats keep their own timings."""
        storage.reset_timing_stats()
        logger.info("Reset chat timing averages")
        return storage.get_timing_stats()

    def record_timings(timer: StageTimer, error: bool = False) -> dict[str, float]:
        """This chat's timings, after adding them to the running tally."""
        report = timer.report()
        storage.record_timings(report, error=error)
        logger.info(
            "Chat timings%s %s",
            " (failed)" if error else "",
            " ".join(f"{name}={ms:.0f}ms" for name, ms in report.items()),
        )
        return report

    def failure(
        timer: StageTimer, detail: str, trace: debug.DebugTrace | None = None
    ) -> dict[str, Any]:
        """The body of a failed chat: why, how long it took and, if an
        admin asked, the debug trace."""
        timings = record_timings(timer, error=True)
        body: dict[str, Any] = {
            "detail": detail,
            "timings": timings,
            "timing_stats": storage.get_timing_stats().model_dump(mode="json"),
        }
        if trace is not None:
            body["debug"] = [entry.model_dump(mode="json") for entry in trace.result()]
        return body

    @app.get(
        "/api/reports/unanswered", response_model=UnansweredReport, dependencies=[Depends(admin)]
    )
    async def get_unanswered_report(days: int = Query(default=7, ge=1, le=365)) -> UnansweredReport:
        """Questions not answered from sources, grouped by the first topic of
        what was found: the to-do list for the wiki."""
        since = datetime.now(UTC) - timedelta(days=days)
        rows = storage.get_unanswered(since=since)
        groups: dict[str, list[UnansweredQuestion]] = {}
        for history_id, created_at, question, topics in rows:
            groups.setdefault(topics[0] if topics else "unclassified", []).append(
                UnansweredQuestion(history_id=history_id, created_at=created_at, question=question)
            )
        ordered = sorted(groups.items(), key=lambda item: (-len(item[1]), item[0]))
        return UnansweredReport(
            since=since,
            total=len(rows),
            groups=[UnansweredGroup(topic=topic, questions=items) for topic, items in ordered],
        )

    @app.get(
        "/api/reports/negative-feedback",
        response_model=NegativeFeedbackReport,
        dependencies=[Depends(admin)],
    )
    async def get_negative_feedback_report(
        days: int = Query(default=7, ge=1, le=365),
    ) -> NegativeFeedbackReport:
        """Thumbs-down answers, with the documents they were answered from."""
        since = datetime.now(UTC) - timedelta(days=days)
        return NegativeFeedbackReport(
            since=since,
            items=[
                NegativeFeedbackItem(
                    feedback_id=feedback_id,
                    created_at=created_at,
                    note=note,
                    question=question,
                    answer=answer,
                    doc_ids=doc_ids,
                )
                for feedback_id, created_at, note, question, answer, doc_ids in (
                    storage.get_negative_feedback(since=since)
                )
            ],
        )

    async def prepare(request: ChatRequest, settings: AppSettings) -> Prepared:
        """Steps 1-4: rewrite the question with the conversation, then
        search, rerank and pick the sources."""
        timer = StageTimer()
        now = datetime.now(config.tz)
        turns = config.chat_history_turns
        history = request.history[-turns:] if turns > 0 else []
        with timer.stage(REWRITE):
            search_query = await svc.llm.rewrite_query(
                settings=settings, question=request.question, history=history
            )
        rewrite_latency_ms = timer.stages[REWRITE]
        debug.add(
            "rewrite",
            "Search query"
            + (" (rewritten with the conversation)" if search_query != request.question else ""),
            {
                "question": request.question,
                "search_query": search_query,
                "history_turns": len(history),
            },
        )
        rag_started = perf_counter()
        enabled = available_collections(settings.enabled_rag_collections)
        context = await svc.rag.retrieve(search_query, enabled_collections=enabled, timer=timer)
        runners: list[ToolRunner] = []
        if svc.events is None:
            # Live facts come from the events feed, not the index.
            if _is_events_schedule_query(search_query) and not any(
                chunk.metadata.get("source") == "event" for chunk in context
            ):
                with timer.stage(EVENTS):
                    fallback = _build_fallback_events_context(svc, limit=3)
                context.extend(fallback)
                debug.add(
                    "events",
                    f"EventManager isn't configured; added {len(fallback)} entries from the "
                    "cached events feed (cancellations are not checked there)",
                    [debug.chunk_summary(chunk) for chunk in fallback],
                )
        elif config.events_mode == "prefetch":
            with timer.stage(EVENTS):
                prefetched = await svc.events.prefetch(search_query)
            context.extend(prefetched)
            debug.add(
                "events",
                f"EVENTS_MODE=prefetch: added {len(prefetched)} occurrences to the sources",
                [debug.chunk_summary(chunk) for chunk in prefetched],
            )
        else:
            runners.append(svc.events)
            debug.add("events", "The model may call find_events while answering")
        if svc.parts is not None:
            runners.append(svc.parts)
            debug.add("parts", "The model may call find_parts while answering")
        # The directory is read from Qdrant; never fail a chat over it.
        slack_channels = svc.rag.slack_channels() if enabled else None
        debug.add(
            "slack",
            "Slack channel directory"
            + (" unavailable: channel names aren't checked" if slack_channels is None else ""),
            sorted(slack_channels) if slack_channels is not None else None,
        )
        debug.add(
            "context",
            f"{len(context)} sources go to the model before any tool call",
            [
                {"number": number, **debug.chunk_summary(chunk)}
                for number, chunk in enumerate(context, start=1)
            ],
        )
        logger.info(
            "Chat request history_turns=%d rewritten=%s sources=%d",
            len(history),
            search_query != request.question,
            len(context),
        )
        return Prepared(
            search_query=search_query,
            history=history,
            context=context,
            rewrite_latency_ms=rewrite_latency_ms,
            rag_latency_ms=(perf_counter() - rag_started) * 1000.0,
            now=now,
            tools=ToolSet(tuple(runners)) if runners else None,
            timer=timer,
            slack_channels=slack_channels,
            trace=debug.current(),
        )

    def finish(
        request: ChatRequest,
        settings: AppSettings,
        prepared: Prepared,
        answer: str,
        llm_result: LlmResult | None,
        username: str | None,
    ) -> ChatResponse:
        """Step 6 and the log: check and renumber citations, then record the chat and its
        timings. The timings stop before the database writes, so a saved
        chat holds the same timings as the response."""
        timer = prepared.timer
        if prepared.slack_channels is not None:
            # The sources' own channels exist too, whatever the directory says.
            known = (
                prepared.slack_channels
                | channels_in_sources(prepared.context)
                | storage_labels(prepared.context)
            )
            answer, unknown = remove_unknown(answer, known)
            if unknown:
                debug.add("slack", "Removed channel names that don't exist", sorted(unknown))
                logger.warning(
                    "Answer named Slack channels that don't exist; removed: %s",
                    ", ".join(f"#{name}" for name in unknown),
                )
        # From here on the sources are in the order the answer cites them.
        answer, context, cited = renumber_citations(answer, prepared.context)
        if llm_result is not None:
            if llm_result.first_token_ms is not None:
                timer.add(TTFT, llm_result.first_token_ms)
            for phase, ms in llm_result.phases.items():
                timer.add(f"{LLM}:{phase}", ms)
        with timer.stage(FINISH):
            response = _response(request, prepared, answer, context, cited, llm_result)
        response.timings = record_timings(timer)
        response.timing_stats = storage.get_timing_stats()
        if prepared.trace is not None:
            response.debug = prepared.trace.result()
        if not request.temporary_chat:
            response.history_id = (
                storage.append_history(
                    provider="openai",
                    model=llm_result.model if llm_result is not None else "",
                    system_prompt=settings.system_prompt,
                    question=request.question,
                    answer=answer,
                    rag_collections=[chunk.collection for chunk in context],
                    rag_hits=len(context),
                    config_snapshot={**settings.model_dump(), "last_metrics": response.metrics},
                    doc_ids=_doc_ids(context),
                    topics=_topics(context),
                    answered=response.answered,
                    timings=response.timings,
                    username=username,
                )
                or None
            )
        return response

    def _response(
        request: ChatRequest,
        prepared: Prepared,
        answer: str,
        context: list[ContextChunk],
        cited: list[int],
        llm_result: LlmResult | None,
    ) -> ChatResponse:
        answered = bool(context) and bool(cited)
        metrics: dict[str, Any] = {
            "total_latency_ms": round(prepared.timer.elapsed_ms(), 2),
            "rewrite_latency_ms": round(prepared.rewrite_latency_ms, 2),
            "rag_latency_ms": round(prepared.rag_latency_ms, 2),
            "context_chunks_used": len(context),
            "temporary_chat": request.temporary_chat,
            "history_saved": not request.temporary_chat,
            "answered": answered,
        }
        if llm_result is not None:
            metrics.update(
                {
                    "llm_latency_ms": round(llm_result.llm_latency_ms, 2),
                    "first_token_ms": (
                        round(llm_result.first_token_ms, 2)
                        if llm_result.first_token_ms is not None
                        else None
                    ),
                    "prompt_tokens": llm_result.input_tokens,
                    "completion_tokens": llm_result.output_tokens,
                    "total_tokens": llm_result.total_tokens,
                    "tokens_per_second": (
                        round(llm_result.tokens_per_second, 2)
                        if llm_result.tokens_per_second is not None
                        else None
                    ),
                    "model": llm_result.model,
                    "provider_metrics": llm_result.provider_metrics,
                }
            )
        logger.info("Chat answered=%s sources=%d cited=%d", answered, len(context), len(cited))
        return ChatResponse(
            answer=answer,
            search_query=prepared.search_query,
            context=context,
            citations=cited,
            answered=answered,
            metrics=metrics,
        )

    async def stream_chat(
        request: ChatRequest, settings: AppSettings, prepared: Prepared, username: str | None
    ) -> AsyncIterator[bytes]:
        """The streamed answer, with the chat's debug trace active while it runs."""
        with debug.tracing(prepared.trace):
            async for chunk in stream_answer(request, settings, prepared, username):
                yield chunk

    async def stream_answer(
        request: ChatRequest, settings: AppSettings, prepared: Prepared, username: str | None
    ) -> AsyncIterator[bytes]:
        def line(event: dict[str, Any]) -> bytes:
            return (json.dumps(event) + "\n").encode()

        state = StreamState()
        try:
            with prepared.timer.stage(LLM):
                async for piece in svc.llm.chat_stream(
                    settings=settings,
                    question=request.question,
                    context=prepared.context,
                    history=prepared.history,
                    state=state,
                    now=prepared.now,
                    tools=prepared.tools,
                    notes=prompt_note(prepared.slack_channels),
                ):
                    if isinstance(piece, ToolActivity):
                        yield line({"type": "tool", "name": piece.name, "text": piece.text})
                    else:
                        # How many sources there are so far (tools add some), so
                        # the page can tell which citations are real.
                        count = len(prepared.context)
                        yield line({"type": "delta", "text": piece, "sources": count})
        except LlmError as exc:
            logger.warning("Streamed chat failed: %s", exc)
            yield line({"type": "error", **failure(prepared.timer, str(exc), prepared.trace)})
            return
        except asyncio.CancelledError, GeneratorExit:
            # The browser went away mid-answer (closed, reloaded): save the
            # question and what was said so far, so the chat isn't lost from
            # history. The answer may be empty: the text before a tool call
            # is dropped while the tool runs.
            answer = ("".join(state.parts) + INTERRUPTED_NOTE).strip()
            logger.info("Browser disconnected mid-answer; saving the chat as interrupted")
            finish(request, settings, prepared, answer, state.result, username)
            raise
        response = finish(request, settings, prepared, "".join(state.parts), state.result, username)
        yield line({"type": "done", **response.model_dump(mode="json")})

    @app.post("/api/chat", response_model=ChatResponse)
    async def post_chat(request: ChatRequest, who: Annotated[Viewer, Depends(viewer)]) -> Response:
        # Only admins get a debug trace; anyone else's debug flag is ignored.
        trace = debug.DebugTrace() if request.debug and who.is_admin else None
        if request.debug and not who.is_admin:
            logger.info("Ignoring a debug request from a non-admin")
        with debug.tracing(trace):
            return await answer_chat(request, who)

    async def answer_chat(request: ChatRequest, who: Viewer) -> Response:
        settings = storage.get_settings()
        prepared = await prepare(request, settings)
        if not prepared.context and prepared.tools is None:
            # Nothing to answer from: say so and give next steps, without the model.
            response = finish(
                request, settings, prepared, config.no_answer_message, None, who.username
            )
            if request.stream:
                done = {"type": "done", **response.model_dump(mode="json")}
                return StreamingResponse(
                    iter([json.dumps(done) + "\n"]), media_type="application/x-ndjson"
                )
            return Response(response.model_dump_json(), media_type="application/json")
        if request.stream:
            return StreamingResponse(
                stream_chat(request, settings, prepared, who.username),
                media_type="application/x-ndjson",
            )
        try:
            with prepared.timer.stage(LLM):
                llm_result = await svc.llm.chat(
                    settings=settings,
                    question=request.question,
                    context=prepared.context,
                    history=prepared.history,
                    now=prepared.now,
                    tools=prepared.tools,
                    notes=prompt_note(prepared.slack_channels),
                )
        except LlmError as exc:
            logger.warning("Chat failed: %s", exc)
            return JSONResponse(failure(prepared.timer, str(exc), prepared.trace), status_code=502)
        response = finish(request, settings, prepared, llm_result.answer, llm_result, who.username)
        return Response(response.model_dump_json(), media_type="application/json")

    return app
