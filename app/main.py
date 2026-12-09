"""FastAPI application entrypoint for DevPilot."""

from datetime import datetime, timezone
import logging
from pathlib import Path
import threading
from typing import Any
from uuid import uuid4

from fastapi import FastAPI, Query, Request, status
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.agent import AgentOrchestrator, AgentRunResult, RunManager, SQLiteRunStore
from app.config import Settings, WorkspaceConfigStore, get_settings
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
from app.models.errors import DevPilotError
from app.security import SecurityPolicy, WorkspaceGuard, redact_secrets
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
    extra_secrets: tuple[str, ...] = (
        (app_settings.gemini_api_key.get_secret_value(),)
        if app_settings and app_settings.is_gemini_configured and app_settings.gemini_api_key
        else ()
    )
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


def _build_workspace_context(
    settings: Settings,
) -> tuple[WorkspaceGuard, SecurityPolicy, ToolRegistry]:
    """Create workspace security and tool registry context from settings."""
    guard = WorkspaceGuard(settings.workspace_root)
    policy = SecurityPolicy(
        workspace_guard=guard,
        require_approval_for_risky_ops=settings.require_approval_for_risky_ops,
    )
    registry = create_default_tool_registry(policy)
    return guard, policy, registry


def create_app(settings: Settings | None = None) -> FastAPI:
    """Application factory creating a configured FastAPI instance."""
    base_settings = settings or get_settings()
    _configure_logging(base_settings.log_level)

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

    application = FastAPI(
        title=resolved_settings.app_name,
        version=resolved_settings.app_version,
        debug=resolved_settings.debug,
        docs_url="/docs" if resolved_settings.environment != "production" else None,
        redoc_url="/redoc" if resolved_settings.environment != "production" else None,
    )
    application.state.settings = resolved_settings
    application.state.workspace_store = workspace_store
    application.state.workspace_lock = threading.RLock()
    application.state.active_sync_runs = 0
    run_store = SQLiteRunStore(run_db_path)
    application.state.run_store = run_store
    application.state.run_manager = RunManager(run_store=run_store)

    application.add_middleware(
        CORSMiddleware,
        allow_origins=resolved_settings.cors_origins,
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
            timestamp=datetime.now(timezone.utc),
        )

    @application.get("/api/v1/system/info", response_model=SystemInfoResponse, tags=["system"])
    async def system_info() -> SystemInfoResponse:
        """Return non-sensitive runtime configuration, workspace info, and tool catalog."""
        with application.state.workspace_lock:
            current_settings: Settings = application.state.settings
            _, _, registry = _build_workspace_context(current_settings)
            return SystemInfoResponse(
                app_name=current_settings.app_name,
                app_version=current_settings.app_version,
                environment=current_settings.environment,
                gemini_configured=current_settings.is_gemini_configured,
                gemini_model=current_settings.gemini_model,
                workspace_root=str(current_settings.workspace_root),
                max_agent_steps=current_settings.max_agent_steps,
                max_retries=current_settings.max_retries,
                max_consecutive_planning_failures=current_settings.max_consecutive_planning_failures,
                require_approval_for_risky_ops=current_settings.require_approval_for_risky_ops,
                tools=[tool.model_dump(mode="json") for tool in registry.list_metadata()],
            )

    @application.get("/api/v1/workspace", response_model=WorkspaceResponse, tags=["workspace"])
    async def get_workspace() -> WorkspaceResponse:
        """Return active configured workspace path and whether switching is permitted."""
        with application.state.workspace_lock:
            current_settings: Settings = application.state.settings
            blocking = (
                application.state.run_manager.active_blocking_runs_count()
                + application.state.active_sync_runs
            )
            return WorkspaceResponse(
                workspace_root=str(current_settings.workspace_root),
                persisted=workspace_store.config_path.exists(),
                can_switch=blocking == 0,
                active_runs_count=blocking,
            )

    @application.put("/api/v1/workspace", response_model=WorkspaceResponse, tags=["workspace"])
    async def update_workspace(payload: WorkspaceUpdateRequest) -> WorkspaceResponse:
        """Validate, persist, and switch the active configured workspace directory."""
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
            validated_root = workspace_store.save(payload.workspace_root)
            current_settings: Settings = application.state.settings
            application.state.settings = current_settings.model_copy(
                update={"workspace_root": validated_root}
            )
            return WorkspaceResponse(
                workspace_root=str(validated_root),
                persisted=True,
                can_switch=True,
                active_runs_count=0,
                message=f"Workspace switched to {validated_root}",
            )

    @application.get("/api/v1/workspace/files", tags=["workspace"])
    async def list_workspace_files(
        directory: str = Query(default="."),
    ) -> dict[str, Any]:
        """List files inside the configured workspace via SecurityPolicy and ToolRegistry."""
        with application.state.workspace_lock:
            current_settings: Settings = application.state.settings
        _, policy, registry = _build_workspace_context(current_settings)
        return registry.execute(
            "list_files",
            {"directory": directory, "recursive": True, "max_entries": 250},
            security_policy=policy,
        )

    @application.get("/api/v1/workspace/file", tags=["workspace"])
    async def read_workspace_file(
        path: str = Query(..., min_length=1),
        start_line: int = Query(default=1, ge=1),
        end_line: int | None = Query(default=None, ge=1),
    ) -> dict[str, Any]:
        """Read a workspace file via SecurityPolicy and ToolRegistry."""
        with application.state.workspace_lock:
            current_settings: Settings = application.state.settings
        _, policy, registry = _build_workspace_context(current_settings)
        args: dict[str, Any] = {"path": path, "start_line": start_line}
        if end_line is not None:
            args["end_line"] = end_line
        return registry.execute("read_file", args, security_policy=policy)

    @application.post("/api/v1/agent/run", response_model=AgentRunResult, tags=["agent"])
    async def run_agent(payload: AgentRunRequest) -> AgentRunResult:
        """Run the autonomous DevPilot agent synchronously and return the full result."""
        with application.state.workspace_lock:
            current_settings: Settings = application.state.settings
            _, policy, registry = _build_workspace_context(current_settings)
            planner_factory = getattr(application.state, "planner_factory", None)
            planner = planner_factory(current_settings) if callable(planner_factory) else None
            orchestrator = AgentOrchestrator(
                settings=current_settings,
                tool_registry=registry,
                security_policy=policy,
                planner=planner,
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
    async def start_agent_run(payload: AgentRunRequest) -> AgentRunResult:
        """Start an asynchronous agent run for live progress tracking and approvals."""
        with application.state.workspace_lock:
            current_settings: Settings = application.state.settings
            run_manager: RunManager = application.state.run_manager
            planner_factory = getattr(application.state, "planner_factory", None)
            return run_manager.start_run(
                payload.objective,
                settings=current_settings,
                planner_factory=planner_factory,
            )

    @application.get("/api/v1/agent/runs", response_model=list[AgentRunResult], tags=["agent"])
    async def list_agent_runs() -> list[AgentRunResult]:
        """List recent agent runs and their statuses."""
        run_manager: RunManager = application.state.run_manager
        return run_manager.list_runs()

    @application.get(
        "/api/v1/agent/runs/{run_id}",
        response_model=AgentRunResult,
        tags=["agent"],
    )
    async def get_agent_run(run_id: str) -> AgentRunResult:
        """Retrieve the live state, execution log, and verification status of a run."""
        run_manager: RunManager = application.state.run_manager
        return run_manager.get_run(run_id)

    @application.post(
        "/api/v1/agent/runs/{run_id}/approval",
        response_model=AgentRunResult,
        tags=["agent"],
    )
    async def submit_agent_approval(
        run_id: str, payload: ApprovalDecisionRequest
    ) -> AgentRunResult:
        """Approve or reject a pending high-risk operation and resume/halt safely."""
        with application.state.workspace_lock:
            current_settings: Settings = application.state.settings
            run_manager: RunManager = application.state.run_manager
            planner_factory = getattr(application.state, "planner_factory", None)
            return run_manager.submit_approval(
                run_id,
                approval_id=payload.approval_id,
                decision=payload.decision,
                reason=payload.reason,
                settings=current_settings,
                planner_factory=planner_factory,
            )

    return application


app = create_app()
