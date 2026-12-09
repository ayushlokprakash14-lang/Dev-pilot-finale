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


## Vercel Deployment (Single-Repo Setup)

DeskPilot deploys directly from GitHub to a single Vercel project using Vercel's native Python/FastAPI runtime (`app/main.py` exporting `app`), serving both the FastAPI API and the static web dashboard from one URL.

### Included Vercel Configuration

- `vercel.json`: Sets Fluid Compute `maxDuration: 300` on `app/main.py` and excludes tests/local runtime artifacts via `excludeFiles`.
- `.python-version`: Pins Python `3.12` on Vercel.
- `.vercelignore`: Excludes `.venv/`, local `.env`, `.devpilot/`, `tests/`, `agent_challenge/`, and temporary artifacts.
- `requirements.txt` / `requirements-dev.txt`: Keeps runtime bundle lean for Vercel while keeping `pytest` and `playwright` in `requirements-dev.txt` for local testing.

### Vercel Environment Variables

Configure these in **Vercel Project Settings -> Environment Variables**:

- **Required for AI execution**:
  - `DEVPILOT_GEMINI_API_KEY`: Your Google Gemini API key.
- **Required for durable runs & persistent virtual workspaces**:
  - `POSTGRES_URL` (automatically injected when linking Neon / Vercel Postgres) or `DATABASE_URL` / `DEVPILOT_DATABASE_URL`.
  - When a PostgreSQL URL is present, DeskPilot automatically switches to `postgres` storage and `serverless` step execution (`POST /api/v1/agent/runs/{run_id}/step`) so long agent runs survive across serverless invocations.
  - Without Postgres on Vercel, DeskPilot falls back cleanly to ephemeral `/tmp/devpilot_runtime` storage so health checks and UI remain operational.
- **Optional security & tuning**:
  - `DEVPILOT_API_AUTH_TOKEN`: Protects `/api/*` endpoints with `Authorization: Bearer <token>` or `X-DevPilot-Token` (UI clients can store the token in `sessionStorage` under `devpilot_api_token`).
  - `DEVPILOT_STORAGE_BACKEND` (`auto`, `local`, `postgres`)
  - `DEVPILOT_EXECUTION_MODE` (`auto`, `local`, `serverless`)
  - `DEVPILOT_GEMINI_TIMEOUT_SECONDS` (default per-request Gemini HTTP timeout)

### GitHub -> Vercel Workflow

1. Push this repository to GitHub.
2. In Vercel, click **Add New... -> Project** and import the repository.
3. Attach a PostgreSQL database (Neon / Vercel Postgres) so `POSTGRES_URL` is set, and add `DEVPILOT_GEMINI_API_KEY`.
4. Click **Deploy**. Verify `/health` and the dashboard `/` on the generated URL.

### Local Test Setup

```powershell
pip install -r requirements-dev.txt
pytest -v
```
