"""FastAPI application entrypoint for DevPilot (compatible with local & Vercel runtimes)."""

from collections import defaultdict, deque
from datetime import datetime, timezone
import hmac
import logging
from pathlib import Path
import threading
import time
from typing import Any, Callable
from uuid import uuid4

from fastapi import FastAPI, Query, Request, status
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.agent import AgentOrchestrator, AgentRunResult, RunManager, SQLiteRunStore
from app.config import Settings, WorkspaceConfigStore, get_settings, resolve_build_identifier
from app.local_agent import (
    LocalAgentStore,
    build_local_agent_store,
    create_local_agent_router,
)
from app.models.common import (
    AgentRunRequest,
    ApprovalDecisionRequest,
    ErrorDetail,
    ErrorResponse,
    HealthResponse,
    SystemInfoResponse,
    WorkspaceResponse,
    WorkspaceUpdateRequest,
)
from app.models.errors import DevPilotError, SecurityViolationError
from app.security import (
    SecurityPolicy,
    VirtualWorkspaceGuard,
    WorkspaceGuard,
    redact_secrets,
    validate_virtual_workspace_id,
)
from app.storage import (
    LocalWorkspaceBackend,
    PostgresRunStore,
    PostgresWorkspaceBackend,
    WorkspaceBackend,
)
from app.tools import ToolRegistry, create_default_tool_registry

logger = logging.getLogger("devpilot.api")

_FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"


def _configure_logging(log_level: str) -> None:
    """Configure root logging level and formatting."""
    logging.basicConfig(
        level=getattr(logging, log_level, logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def _get_request_id(request: Request) -> str | None:
    """Retrieve the request ID attached by middleware if present."""
    return getattr(request.state, "request_id", None)


def _sanitize_error_payload(value: Any, extra_secrets: tuple[str, ...]) -> Any:
    if isinstance(value, str):
        return redact_secrets(value, extra_secrets=extra_secrets)
    if isinstance(value, dict):
        return {k: _sanitize_error_payload(v, extra_secrets) for k, v in value.items()}
    if isinstance(value, list):
        return [_sanitize_error_payload(item, extra_secrets) for item in value]
    return value


def _build_error_response(
    *,
    request: Request,
    status_code: int,
    code: str,
    message: str,
    details: dict[str, Any] | list[Any] | None = None,
) -> JSONResponse:
    """Build a consistent structured JSON error response with secret redaction."""
    app_settings: Settings | None = getattr(request.app.state, "settings", None)
    extra_secrets: tuple[str, ...] = app_settings.secret_values if app_settings else ()
    encoded_details = jsonable_encoder(details) if details is not None else None
    payload = ErrorResponse(
        error=ErrorDetail(
            code=code,
            message=redact_secrets(message, extra_secrets=extra_secrets),
            details=_sanitize_error_payload(encoded_details, extra_secrets)
            if encoded_details is not None
            else None,
        ),
        request_id=_get_request_id(request),
    )
    return JSONResponse(status_code=status_code, content=payload.model_dump(mode="json"))


def _ensure_ephemeral_vercel_workspace(root: Path) -> None:
    """Create writable /tmp starter workspace on Vercel when no external DB is configured."""
    root.mkdir(parents=True, exist_ok=True)
    if not any(root.iterdir()):
        (root / "README.md").write_text(
            "# DevPilot Vercel Ephemeral Workspace\n\n"
            "No Postgres database URL is configured yet, so this instance uses "
            "ephemeral container `/tmp` storage. Connect Vercel Postgres (`POSTGRES_URL`) "
            "for durable cross-invocation runs and workspaces.\n",
            encoding="utf-8",
            newline="\n",
        )


def _build_workspace_context(
    settings: Settings,
    *,
    run_store: Any | None = None,
) -> tuple[WorkspaceGuard | VirtualWorkspaceGuard, SecurityPolicy, WorkspaceBackend, ToolRegistry]:
    """Create workspace security, storage backend, and tool registry from active settings."""
    if isinstance(run_store, PostgresRunStore):
        workspace_id = run_store.get_active_workspace_id()
        guard: WorkspaceGuard | VirtualWorkspaceGuard = VirtualWorkspaceGuard(workspace_id)
        policy = SecurityPolicy(
            workspace_guard=guard,
            require_approval_for_risky_ops=settings.require_approval_for_risky_ops,
        )
        backend: WorkspaceBackend = PostgresWorkspaceBackend(
            run_store=run_store,
            workspace_id=workspace_id,
            security_policy=policy,
        )
    else:
        local_guard = WorkspaceGuard(settings.workspace_root)
        guard = local_guard
        policy = SecurityPolicy(
            workspace_guard=local_guard,
            require_approval_for_risky_ops=settings.require_approval_for_risky_ops,
        )
        backend = LocalWorkspaceBackend(policy)

    registry = create_default_tool_registry(policy, workspace_backend=backend)
    return guard, policy, backend, registry


class _SlidingWindowRateLimiter:
    """Thread-safe sliding-window rate limiter per client IP and bucket."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._events: dict[str, deque[float]] = defaultdict(deque)

    def check(self, key: str, *, limit: int, window_seconds: float = 60.0) -> None:
        if limit <= 0:
            return
        now = time.monotonic()
        cutoff = now - window_seconds
        with self._lock:
            bucket = self._events[key]
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()
            if len(bucket) >= limit:
                raise DevPilotError(
                    "Too many requests. Please wait briefly before retrying.",
                    error_code="RATE_LIMITED",
                    status_code=429,
                )
            bucket.append(now)


def _client_key(request: Request) -> str:
    forwarded = (request.headers.get("X-Forwarded-For") or "").split(",")[0].strip()
    if forwarded:
        return forwarded
    return request.client.host if request.client else "unknown"


def _is_request_authorized(request: Request, settings: Settings) -> bool:
    """Return True when auth is disabled or the request presents a matching API token."""
    if not settings.is_auth_enabled or settings.api_auth_token is None:
        return True
    expected = settings.api_auth_token.get_secret_value().strip()
    if not expected:
        return True

    provided = (request.headers.get("X-DevPilot-Token") or "").strip()
    if not provided:
        auth_header = (request.headers.get("Authorization") or "").strip()
        if auth_header.lower().startswith("bearer "):
            provided = auth_header[7:].strip()

    return bool(provided and hmac.compare_digest(provided, expected))


def _authorize_api_request(request: Request, settings: Settings) -> None:
    """Enforce optional bearer/token auth on operational endpoints when DEVPILOT_API_AUTH_TOKEN is set."""
    if _is_request_authorized(request, settings):
        return
    limiter: _SlidingWindowRateLimiter | None = getattr(request.app.state, "rate_limiter", None)
    if limiter is not None and settings.rate_limit_requests_per_minute > 0:
        limiter.check(
            f"auth-fail:{_client_key(request)}",
            limit=max(10, settings.rate_limit_requests_per_minute // 2),
        )
    raise DevPilotError(
        "Valid API authentication token required.",
        error_code="UNAUTHORIZED",
        status_code=401,
    )


def _enforce_rate_limit(request: Request, settings: Settings, *, bucket: str) -> None:
    limiter: _SlidingWindowRateLimiter | None = getattr(request.app.state, "rate_limiter", None)
    if limiter is not None:
        limiter.check(
            f"{bucket}:{_client_key(request)}",
            limit=settings.rate_limit_requests_per_minute,
        )


def create_app(
    settings: Settings | None = None,
    *,
    run_store_override: Any | None = None,
    local_agent_store_override: LocalAgentStore | None = None,
    local_agent_clock: Callable[[], datetime] | None = None,
) -> FastAPI:
    """Application factory creating a configured FastAPI instance."""
    base_settings = settings or get_settings()
    _configure_logging(base_settings.log_level)

    storage_backend_mode = base_settings.resolved_storage_backend
    execution_mode = base_settings.resolved_execution_mode
    storage_durable = storage_backend_mode == "postgres" or not base_settings.is_vercel

    workspace_store: WorkspaceConfigStore | None = None
    if run_store_override is not None:
        run_store = run_store_override
        resolved_settings = base_settings
        if isinstance(run_store, PostgresRunStore):
            storage_backend_mode = "postgres"
            storage_durable = True
    elif storage_backend_mode == "postgres":
        assert base_settings.database_url is not None
        run_store = PostgresRunStore(base_settings.database_url.get_secret_value())
        resolved_settings = base_settings
    else:
        if base_settings.is_vercel:
            _ensure_ephemeral_vercel_workspace(base_settings.workspace_root)
        run_db_path = base_settings.resolved_run_db_path
        workspace_config_path = base_settings.resolved_workspace_config_path
        workspace_store = WorkspaceConfigStore(workspace_config_path)
        persisted_workspace = workspace_store.load()
        resolved_settings = base_settings.model_copy(
            update={
                "workspace_root": persisted_workspace or base_settings.workspace_root,
                "run_db_path": run_db_path,
                "workspace_config_path": workspace_config_path,
            }
        )
        run_store = SQLiteRunStore(run_db_path)

    application = FastAPI(
        title=resolved_settings.app_name,
        version=resolved_settings.app_version,
        debug=resolved_settings.debug,
        docs_url="/docs" if resolved_settings.environment != "production" else None,
        redoc_url="/redoc" if resolved_settings.environment != "production" else None,
    )
    application.state.settings = resolved_settings
    application.state.workspace_store = workspace_store
    application.state.storage_backend_mode = storage_backend_mode
    application.state.storage_durable = storage_durable
    application.state.execution_mode = execution_mode
    application.state.workspace_lock = threading.RLock()
    application.state.active_sync_runs = 0
    application.state.rate_limiter = _SlidingWindowRateLimiter()
    application.state.run_store = run_store
    application.state.local_agent_store = (
        local_agent_store_override
        if local_agent_store_override is not None
        else build_local_agent_store(resolved_settings, run_store)
    )
    application.state.local_agent_clock = local_agent_clock or (
        lambda: datetime.now(timezone.utc)
    )
    application.state.run_manager = RunManager(
        run_store=run_store,
        execution_mode=execution_mode,
    )

    application.include_router(
        create_local_agent_router(
            authorize=_authorize_api_request,
            enforce_rate_limit=_enforce_rate_limit,
        )
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=resolved_settings.effective_cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    if _FRONTEND_DIR.exists() and _FRONTEND_DIR.is_dir():
        application.mount(
            "/static",
            StaticFiles(directory=str(_FRONTEND_DIR)),
            name="static",
        )

    @application.middleware("http")
    async def attach_request_id(request: Request, call_next: Any) -> Any:
        incoming_id = request.headers.get("X-Request-ID", "").strip()
        request_id = incoming_id[:64] if incoming_id else uuid4().hex
        request.state.request_id = request_id
        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        return response

    @application.exception_handler(DevPilotError)
    async def handle_devpilot_error(request: Request, exc: DevPilotError) -> JSONResponse:
        logger.warning(
            "Handled DevPilotError code=%s status=%s request_id=%s",
            exc.error_code,
            exc.status_code,
            _get_request_id(request),
        )
        return _build_error_response(
            request=request,
            status_code=exc.status_code,
            code=exc.error_code,
            message=exc.message,
            details=exc.details,
        )

    @application.exception_handler(RequestValidationError)
    async def handle_validation_error(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        return _build_error_response(
            request=request,
            status_code=422,
            code="VALIDATION_ERROR",
            message="Request validation failed.",
            details=list(exc.errors()),
        )

    @application.exception_handler(StarletteHTTPException)
    async def handle_http_exception(
        request: Request, exc: StarletteHTTPException
    ) -> JSONResponse:
        detail_message = exc.detail if isinstance(exc.detail, str) else "HTTP request error."
        return _build_error_response(
            request=request,
            status_code=exc.status_code,
            code=f"HTTP_{exc.status_code}",
            message=detail_message,
        )

    @application.exception_handler(Exception)
    async def handle_unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        logger.exception(
            "Unhandled server exception request_id=%s",
            _get_request_id(request),
            exc_info=exc,
        )
        return _build_error_response(
            request=request,
            status_code=500,
            code="INTERNAL_SERVER_ERROR",
            message="An unexpected internal error occurred.",
        )

    @application.get("/", include_in_schema=False)
    async def serve_frontend() -> Any:
        """Serve the DevPilot web interface."""
        index_path = _FRONTEND_DIR / "index.html"
        if not index_path.exists():
            return JSONResponse(
                status_code=404,
                content={"error": {"code": "FRONTEND_NOT_FOUND", "message": "UI assets missing."}},
            )
        return FileResponse(path=index_path, media_type="text/html")

    @application.get("/health", response_model=HealthResponse, tags=["system"])
    async def health_check() -> HealthResponse:
        """Return non-sensitive service health and configuration readiness."""
        current_settings: Settings = application.state.settings
        return HealthResponse(
            status="ok",
            service=current_settings.app_name,
            version=current_settings.app_version,
            environment=current_settings.environment,
            gemini_configured=current_settings.is_gemini_configured,
            database_configured=current_settings.is_database_configured,
            storage_durable=application.state.storage_durable,
            execution_mode=application.state.execution_mode,
            timestamp=datetime.now(timezone.utc),
        )

    @application.get("/api/v1/system/info", response_model=SystemInfoResponse, tags=["system"])
    def system_info(request: Request) -> SystemInfoResponse:
        """Return non-sensitive runtime configuration, workspace info, and tool catalog."""
        with application.state.workspace_lock:
            current_settings: Settings = application.state.settings
            store = application.state.run_store
            db_configured = isinstance(store, PostgresRunStore) or current_settings.is_database_configured
            db_connected = False
            db_error: str | None = None
            storage_durable = application.state.storage_durable

            if isinstance(store, PostgresRunStore):
                db_connected, db_error = store.probe_connection()
                if not db_connected:
                    storage_durable = False

            if isinstance(store, PostgresRunStore) and not db_connected:
                guard: WorkspaceGuard | VirtualWorkspaceGuard = VirtualWorkspaceGuard(
                    current_settings.virtual_workspace_id
                )
                policy = SecurityPolicy(
                    workspace_guard=guard,
                    require_approval_for_risky_ops=current_settings.require_approval_for_risky_ops,
                )
                registry = create_default_tool_registry(policy)
            else:
                guard, _, _, registry = _build_workspace_context(
                    current_settings, run_store=store
                )

            workspace_label = guard.workspace_label
            if (
                current_settings.is_auth_enabled
                and not _is_request_authorized(request, current_settings)
                and not isinstance(store, PostgresRunStore)
            ):
                workspace_label = "<authentication required>"

            return SystemInfoResponse(
                app_name=current_settings.app_name,
                app_version=current_settings.app_version,
                build_id=resolve_build_identifier(),
                environment=current_settings.environment,
                gemini_configured=current_settings.is_gemini_configured,
                gemini_model=current_settings.gemini_model,
                workspace_root=workspace_label,
                max_agent_steps=current_settings.max_agent_steps,
                max_retries=current_settings.max_retries,
                max_consecutive_planning_failures=current_settings.max_consecutive_planning_failures,
                require_approval_for_risky_ops=current_settings.require_approval_for_risky_ops,
                storage_backend=(
                    "ephemeral_tmp"
                    if not application.state.storage_durable
                    else application.state.storage_backend_mode
                ),
                execution_mode=application.state.execution_mode,
                storage_durable=storage_durable,
                database_configured=db_configured,
                database_connected=db_connected,
                database_error=db_error,
                auth_required=current_settings.is_auth_enabled,
                tools=[tool.model_dump(mode="json") for tool in registry.list_metadata()],
            )

    @application.get("/api/v1/workspace", response_model=WorkspaceResponse, tags=["workspace"])
    def get_workspace(request: Request) -> WorkspaceResponse:
        """Return active configured workspace path and whether switching is permitted."""
        _authorize_api_request(request, application.state.settings)
        with application.state.workspace_lock:
            current_settings: Settings = application.state.settings
            store = application.state.run_store
            blocking = (
                application.state.run_manager.active_blocking_runs_count()
                + application.state.active_sync_runs
            )
            if isinstance(store, PostgresRunStore):
                ws_id = store.get_active_workspace_id()
                ws_label = f"/workspaces/{ws_id}"
                persisted = True
            else:
                ws_label = str(current_settings.workspace_root)
                persisted = bool(
                    application.state.workspace_store
                    and application.state.workspace_store.config_path.exists()
                )
            return WorkspaceResponse(
                workspace_root=ws_label,
                persisted=persisted,
                can_switch=blocking == 0,
                active_runs_count=blocking,
                storage_backend=application.state.storage_backend_mode,
            )

    @application.put("/api/v1/workspace", response_model=WorkspaceResponse, tags=["workspace"])
    def update_workspace(request: Request, payload: WorkspaceUpdateRequest) -> WorkspaceResponse:
        """Validate, persist, and switch the active configured workspace directory."""
        _authorize_api_request(request, application.state.settings)
        _enforce_rate_limit(request, application.state.settings, bucket="mutating")
        with application.state.workspace_lock:
            blocking = (
                application.state.run_manager.active_blocking_runs_count()
                + application.state.active_sync_runs
            )
            if blocking > 0:
                raise DevPilotError(
                    "Cannot switch workspace while an agent run is actively executing or awaiting approval.",
                    error_code="WORKSPACE_SWITCH_BLOCKED",
                    status_code=409,
                    details={"active_runs_count": blocking},
                )
            store = application.state.run_store
            if isinstance(store, PostgresRunStore):
                ws_id = validate_virtual_workspace_id(payload.workspace_root)
                store.set_active_workspace_id(ws_id)
                new_label = f"/workspaces/{ws_id}"
                return WorkspaceResponse(
                    workspace_root=new_label,
                    persisted=True,
                    can_switch=True,
                    active_runs_count=0,
                    storage_backend="postgres",
                    message=f"Workspace switched to {new_label}",
                )

            current_settings: Settings = application.state.settings
            if current_settings.is_vercel:
                raise SecurityViolationError(
                    "Switching host filesystem workspace directories is disabled on Vercel. "
                    "Attach PostgreSQL (POSTGRES_URL) to switch isolated cloud workspaces."
                )

            ws_store = application.state.workspace_store
            assert ws_store is not None
            validated_root = ws_store.save(payload.workspace_root)
            application.state.settings = current_settings.model_copy(
                update={"workspace_root": validated_root}
            )
            return WorkspaceResponse(
                workspace_root=str(validated_root),
                persisted=True,
                can_switch=True,
                active_runs_count=0,
                storage_backend=application.state.storage_backend_mode,
                message=f"Workspace switched to {validated_root}",
            )

    @application.get("/api/v1/workspace/files", tags=["workspace"])
    def list_workspace_files(
        request: Request,
        directory: str = Query(default="."),
    ) -> dict[str, Any]:
        """List files inside the configured workspace via SecurityPolicy and ToolRegistry."""
        _authorize_api_request(request, application.state.settings)
        with application.state.workspace_lock:
            current_settings: Settings = application.state.settings
            _, policy, _, registry = _build_workspace_context(
                current_settings, run_store=application.state.run_store
            )
        return registry.execute(
            "list_files",
            {"directory": directory, "recursive": True, "max_entries": 250},
            security_policy=policy,
        )

    @application.get("/api/v1/workspace/file", tags=["workspace"])
    def read_workspace_file(
        request: Request,
        path: str = Query(..., min_length=1),
        start_line: int = Query(default=1, ge=1),
        end_line: int | None = Query(default=None, ge=1),
    ) -> dict[str, Any]:
        """Read a workspace file via SecurityPolicy and ToolRegistry."""
        _authorize_api_request(request, application.state.settings)
        with application.state.workspace_lock:
            current_settings: Settings = application.state.settings
            _, policy, _, registry = _build_workspace_context(
                current_settings, run_store=application.state.run_store
            )
        args: dict[str, Any] = {"path": path, "start_line": start_line}
        if end_line is not None:
            args["end_line"] = end_line
        return registry.execute("read_file", args, security_policy=policy)

    @application.post("/api/v1/agent/run", response_model=AgentRunResult, tags=["agent"])
    def run_agent(request: Request, payload: AgentRunRequest) -> AgentRunResult:
        """Run the autonomous DevPilot agent synchronously and return the full result."""
        _authorize_api_request(request, application.state.settings)
        _enforce_rate_limit(request, application.state.settings, bucket="agent-exec")
        with application.state.workspace_lock:
            current_settings: Settings = application.state.settings
            _, policy, backend, registry = _build_workspace_context(
                current_settings, run_store=application.state.run_store
            )
            planner_factory = getattr(application.state, "planner_factory", None)
            planner = planner_factory(current_settings) if callable(planner_factory) else None
            orchestrator = AgentOrchestrator(
                settings=current_settings,
                tool_registry=registry,
                security_policy=policy,
                planner=planner,
                workspace_backend=backend,
            )
            application.state.active_sync_runs += 1
        try:
            return orchestrator.run(payload.objective)
        finally:
            with application.state.workspace_lock:
                application.state.active_sync_runs = max(
                    0, application.state.active_sync_runs - 1
                )

    @application.post(
        "/api/v1/agent/runs",
        response_model=AgentRunResult,
        status_code=status.HTTP_202_ACCEPTED,
        tags=["agent"],
    )
    def start_agent_run(request: Request, payload: AgentRunRequest) -> AgentRunResult:
        """Start an asynchronous/serverless agent run for live progress tracking and approvals."""
        _authorize_api_request(request, application.state.settings)
        _enforce_rate_limit(request, application.state.settings, bucket="agent-exec")
        with application.state.workspace_lock:
            current_settings: Settings = application.state.settings
            run_manager: RunManager = application.state.run_manager
            planner_factory = getattr(application.state, "planner_factory", None)
            _, _, backend, _ = _build_workspace_context(
                current_settings, run_store=application.state.run_store
            )
            return run_manager.start_run(
                payload.objective,
                settings=current_settings,
                planner_factory=planner_factory,
                workspace_backend=backend,
            )

    @application.post(
        "/api/v1/agent/runs/{run_id}/step",
        response_model=AgentRunResult,
        tags=["agent"],
    )
    def step_agent_run(request: Request, run_id: str) -> AgentRunResult:
        """Advance a serverless run by one durable step and return updated status."""
        _authorize_api_request(request, application.state.settings)
        _enforce_rate_limit(request, application.state.settings, bucket="agent-step")
        with application.state.workspace_lock:
            current_settings: Settings = application.state.settings
            run_manager: RunManager = application.state.run_manager
            planner_factory = getattr(application.state, "planner_factory", None)
            _, _, backend, _ = _build_workspace_context(
                current_settings, run_store=application.state.run_store
            )
        return run_manager.step_run(
            run_id,
            settings=current_settings,
            planner_factory=planner_factory,
            workspace_backend=backend,
        )

    @application.get("/api/v1/agent/runs", response_model=list[AgentRunResult], tags=["agent"])
    def list_agent_runs(request: Request) -> list[AgentRunResult]:
        """List recent agent runs and their statuses."""
        _authorize_api_request(request, application.state.settings)
        run_manager: RunManager = application.state.run_manager
        return run_manager.list_runs()

    @application.get(
        "/api/v1/agent/runs/{run_id}",
        response_model=AgentRunResult,
        tags=["agent"],
    )
    def get_agent_run(request: Request, run_id: str) -> AgentRunResult:
        """Retrieve the live state, execution log, and verification status of a run."""
        _authorize_api_request(request, application.state.settings)
        run_manager: RunManager = application.state.run_manager
        return run_manager.get_run(run_id)

    @application.post(
        "/api/v1/agent/runs/{run_id}/approval",
        response_model=AgentRunResult,
        tags=["agent"],
    )
    def submit_agent_approval(
        request: Request, run_id: str, payload: ApprovalDecisionRequest
    ) -> AgentRunResult:
        """Approve or reject a pending high-risk operation and resume/halt safely."""
        _authorize_api_request(request, application.state.settings)
        _enforce_rate_limit(request, application.state.settings, bucket="mutating")
        with application.state.workspace_lock:
            current_settings: Settings = application.state.settings
            run_manager: RunManager = application.state.run_manager
            planner_factory = getattr(application.state, "planner_factory", None)
            _, _, backend, _ = _build_workspace_context(
                current_settings, run_store=application.state.run_store
            )
            return run_manager.submit_approval(
                run_id,
                approval_id=payload.approval_id,
                decision=payload.decision,
                reason=payload.reason,
                settings=current_settings,
                planner_factory=planner_factory,
                workspace_backend=backend,
            )

    @application.post(
        "/api/v1/agent/runs/{run_id}/cancel",
        response_model=AgentRunResult,
        tags=["agent"],
    )
    def cancel_agent_run(request: Request, run_id: str) -> AgentRunResult:
        """Cancel an active or awaiting-approval agent run cleanly."""
        _authorize_api_request(request, application.state.settings)
        _enforce_rate_limit(request, application.state.settings, bucket="mutating")
        run_manager: RunManager = application.state.run_manager
        return run_manager.cancel_run(run_id)

    return application


app = create_app()
