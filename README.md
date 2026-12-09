# DevPilot

**DevPilot** is an Autonomous Software Engineering and Delivery Agent built with FastAPI, the official Google GenAI SDK (`google-genai`), Pytest, and a responsive web console served directly by the backend.

> **Current Phase:** End-to-End Application Integration & Web UI (live execution visibility, approval/rejection continuation workflow, disk-state verification, and workspace file inspection).

## Architecture Overview

DevPilot separates AI reasoning from deterministic tool execution behind explicit security and verification boundaries:

- `app/main.py` — FastAPI application factory (`create_app`), request-ID middleware, structured exception handlers, static UI hosting (`GET /`, `/static`), `GET /health`, `GET /api/v1/system/info`, workspace inspection (`/api/v1/workspace/*`), synchronous execution (`POST /api/v1/agent/run`), and live resumable run endpoints (`/api/v1/agent/runs/*`).
- `app/config.py` — Typed `pydantic-settings` configuration (`Settings`, `get_settings`) loading secrets from environment variables / `.env` using `SecretStr`.
- `app/models/` — Shared Pydantic schemas (`HealthResponse`, `AgentRunRequest`, `ApprovalDecisionRequest`, `SystemInfoResponse`, `ErrorResponse`) and domain exceptions (`DevPilotError`, `WorkspaceBoundaryError`, `SecurityViolationError`, `ApprovalRequiredError`, `PlannerError`, etc.).
- `app/security/` — Workspace containment (`WorkspaceGuard`), protected-path enforcement (`.env`, `.git`), secret redaction (`redact_secrets`), and authorization policy (`SecurityPolicy`, `RiskLevel`, `OperationDecision`).
- `app/tools/` — Controlled `ToolRegistry` enforcing `SecurityPolicy` and Pydantic argument validation before executing workspace tools (`list_files`, `read_file`, `create_file`, `edit_file`, and `HIGH`-risk `delete_file`).
- `app/agent/` — `GeminiPlanner` (`google-genai` SDK), `AgentOrchestrator` (bounded plan-act-verify loop with pause/resume checkpoints and error recovery), and thread-safe `RunManager` (`app/agent/session.py`).
- `app/verification/` — `WorkspaceFileVerifier` validating actual files on disk inside `WorkspaceGuard` before any run can be marked completed/verified.
- `frontend/` — Accessible, dependency-free HTML/CSS/JS web interface (`index.html`, `styles.css`, `app.js`) displaying live execution state, planned vs. executed vs. verified panels, approval/rejection controls, modified files, and live workspace file previews.
- `tests/` — Automated Pytest suite covering configuration, health, error envelopes, security boundaries, workspace tools, Gemini planner integration, orchestrator loops, disk verification, and approval workflows.

## Setup

1. Create and activate a virtual environment, then install dependencies:
   ```powershell
   uv venv .venv --python 3.12
   uv pip install -r requirements.txt
   ```
   Or using standard Python `venv`:
   ```powershell
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

2. Configure environment variables:
   ```powershell
   copy .env.example .env
   ```
   Set `DEVPILOT_GEMINI_API_KEY` and optionally `DEVPILOT_WORKSPACE_ROOT` in `.env` (point `DEVPILOT_WORKSPACE_ROOT` to a target project folder when testing changes).

## Launching the Application

Start the FastAPI backend and web UI from the project root:

```powershell
.venv\Scripts\uvicorn.exe app.main:app --host 127.0.0.1 --port 8000 --reload
```

Then open in your browser:
- Web Console: `http://127.0.0.1:8000/`
- API Docs (non-production): `http://127.0.0.1:8000/docs`
- Health Check: `http://127.0.0.1:8000/health`

## Running Tests

```powershell
.venv\Scripts\pytest.exe -v
```
