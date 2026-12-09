"""FastAPI application entrypoint for DevPilot."""

import logging
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.agent import AgentOrchestrator, AgentRunResult
from app.config import Settings, get_settings
from app.models.common import AgentRunRequest, ErrorDetail, ErrorResponse, HealthResponse
from app.models.errors import DevPilotError
from app.security import SecurityPolicy, WorkspaceGuard
from app.tools import create_default_tool_registry

logger = logging.getLogger("devpilot.api")


def _configure_logging(log_level: str) -> None:
    """Configure root logging level and formatting."""
    logging.basicConfig(
        level=getattr(logging, log_level, logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def _get_request_id(request: Request) -> str | None:
    """Retrieve the request ID attached by middleware if present."""
    return getattr(request.state, "request_id", None)


def _build_error_response(
    *,
    request: Request,
    status_code: int,
    code: str,
    message: str,
    details: dict[str, Any] | list[Any] | None = None,
) -> JSONResponse:
    """Build a consistent structured JSON error response."""
    payload = ErrorResponse(
        error=ErrorDetail(
            code=code,
            message=message,
            details=jsonable_encoder(details) if details is not None else None,
        ),
        request_id=_get_request_id(request),
    )
    return JSONResponse(status_code=status_code, content=payload.model_dump(mode="json"))


def create_app(settings: Settings | None = None) -> FastAPI:
    """Application factory creating a configured FastAPI instance."""
    resolved_settings = settings or get_settings()
    _configure_logging(resolved_settings.log_level)

    application = FastAPI(
        title=resolved_settings.app_name,
        version=resolved_settings.app_version,
        debug=resolved_settings.debug,
        docs_url="/docs" if resolved_settings.environment != "production" else None,
        redoc_url="/redoc" if resolved_settings.environment != "production" else None,
    )
    application.state.settings = resolved_settings

    application.add_middleware(
        CORSMiddleware,
        allow_origins=resolved_settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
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

    @application.post(
        f"{resolved_settings.api_prefix if hasattr(resolved_settings, 'api_prefix') else '/api/v1'}/agent/run",
        response_model=AgentRunResult,
        tags=["agent"],
    )
    async def run_agent(payload: AgentRunRequest) -> AgentRunResult:
        """Run the autonomous DevPilot agent against the configured workspace."""
        current_settings: Settings = application.state.settings
        guard = WorkspaceGuard(current_settings.workspace_root)
        policy = SecurityPolicy(
            workspace_guard=guard,
            require_approval_for_risky_ops=current_settings.require_approval_for_risky_ops,
        )
        registry = create_default_tool_registry(policy)
        planner_factory = getattr(application.state, "planner_factory", None)
        planner = planner_factory(current_settings) if callable(planner_factory) else None
        orchestrator = AgentOrchestrator(
            settings=current_settings,
            tool_registry=registry,
            security_policy=policy,
            planner=planner,
        )
        return orchestrator.run(payload.objective)

    return application


app = create_app()
