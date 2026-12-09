# DevPilot

**DevPilot** is an Autonomous Software Engineering and Delivery Agent built with FastAPI, the official Google GenAI SDK (`google-genai`), Pytest, and Playwright.

> **Current Phase:** Autonomous Agent Execution (FastAPI API, Gemini planning via `google-genai`, `ToolRegistry` + workspace tools, `SecurityPolicy` & `WorkspaceGuard`, bounded execution loop, and step-by-step audit logging).

## Architecture Overview

DevPilot separates AI reasoning from deterministic tool execution behind explicit security and verification boundaries:

- `app/main.py` — FastAPI application factory (`create_app`), request-ID middleware, structured exception handlers, `GET /health`, and `POST /api/v1/agent/run`.
- `app/config.py` — Typed `pydantic-settings` configuration (`Settings`, `get_settings`) loading secrets from environment variables / `.env` using `SecretStr`.
- `app/models/` — Shared Pydantic response/error schemas (`HealthResponse`, `AgentRunRequest`, `ErrorResponse`, `ErrorDetail`) and domain exceptions (`DevPilotError`, `WorkspaceBoundaryError`, `SecurityViolationError`, `ApprovalRequiredError`, `PlannerError`, etc.).
- `app/security/` — Workspace containment (`WorkspaceGuard`), protected-path enforcement, secret redaction (`redact_secrets`), and authorization policy (`SecurityPolicy`, `RiskLevel`, `OperationDecision`).
- `app/tools/` — Controlled `ToolRegistry` enforcing `SecurityPolicy` and Pydantic argument validation before executing workspace tools (`list_files`, `read_file`, `create_file`, `edit_file`).
- `app/agent/` — `GeminiPlanner` (`google-genai` SDK) and `AgentOrchestrator` implementing a bounded multi-step plan-act-observe loop with error recovery, retry/step limits, and step-by-step `ExecutionLogEntry` records.
- `app/verification/` — Verification and evidence contracts (`BaseVerifier`, `VerificationResult`, `VerificationStatus`).
- `tests/` — Automated Pytest suite covering health checks, configuration, structured errors, security boundaries, workspace tools, Gemini planner integration, orchestrator loops, and API execution.

## Setup

1. Create and activate a virtual environment, then install dependencies:
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
   Or using `uv`:
   ```bash
   uv venv
   uv pip install -r requirements.txt
   ```

2. Configure environment variables:
   ```bash
   copy .env.example .env
   ```
   Set `DEVPILOT_GEMINI_API_KEY` in `.env` when integrating Gemini reasoning in later phases.

## Running the API

```bash
uvicorn app.main:app --reload
```

Verify health:
```bash
curl http://127.0.0.1:8000/health
```

## Running Tests

```bash
pytest -v
```
