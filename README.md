# DevPilot

**DevPilot** is an Autonomous Software Engineering and Delivery Agent built with FastAPI, the official Google GenAI SDK (`google-genai`), Pytest, PostgreSQL/SQLite persistence, and a web console served directly from the backend.

---

## Key Capabilities & Current Scope

### Implemented & Verified
- **Autonomous Planning & Execution Loop:** Uses Google Gemini (`gemini-2.5-flash` via `google-genai`) to build structured `ExecutionPlan` objects, select registered workspace tools (`list_files`, `read_file`, `create_file`, `edit_file`, `delete_file`), observe results, adapt plans (`replan`), and check actual workspace state before reporting completion.
- **Explicit Approval & Safe Resumption:** `HIGH`-risk mutations (`delete_file`) pause execution in `awaiting_approval`, store single-use server-side approval tokens (`approval_tokens`), validate exact tool/argument integrity, and resume safely on explicit user authorization (or halt on rejection / cancellation).
- **Independent Verification (`ObjectiveVerifier` / `WorkspaceFileVerifier`):** Distinguishes planned, executed, and verified results directly against actual workspace storage before marking any run `completed`.
- **Dual Storage & Runtime Modes:**
  - **Local Mode (`local`):** SQLite (`runs.db`), JSON workspace config, local disk `WorkspaceGuard`, and background thread worker execution.
  - **Vercel Serverless + PostgreSQL Mode (`postgres` + `serverless`):** Durable Neon/PostgreSQL storage (`PostgresRunStore`, `PostgresWorkspaceBackend`) with short execution leases (`acquire_run_lease`), stateless step execution (`POST /api/v1/agent/runs/{run_id}/step`), single-turn approval continuation, and `/workspaces/<id>` virtual workspace isolation.
  - **Ephemeral Vercel Fallback:** When deployed on Vercel without a Postgres URL, falls back safely to `/tmp/devpilot_runtime` for UI diagnostics while disabling arbitrary host directory switching.
- **Security Controls:** Path traversal prevention (`WorkspaceGuard` & `VirtualWorkspaceGuard`), protected-path blocks (`.env`, `.git`, `.devpilot`), optional constant-time token authentication (`DEVPILOT_API_AUTH_TOKEN`), secret redaction across logs/errors/DB snapshots, sliding-window per-instance rate limiting, and zero arbitrary shell execution.

### Planned / External Limitations
- **Long-Running Jobs on Vercel:** Vercel serverless requests have finite execution limits (`maxDuration: 300` in `vercel.json`). DevPilot addresses this through turn-by-turn `/step` orchestration; runs requiring long-lived daemons, arbitrary OS shells, or direct access to a developer's local `C:\` filesystem must run in **Local Mode**.
- **Global Rate Limiting:** Built-in rate limiting uses per-instance sliding windows (`DEVPILOT_RATE_LIMIT_REQUESTS_PER_MINUTE`); distributed multi-region throttling on serverless scales requires an external edge store or Vercel Firewall rules.

---

## Architecture Overview

- `app/main.py` — FastAPI application (`app = create_app()`), request-ID middleware, sliding-window rate limiter, token auth, UI/static hosting (`GET /`, `/static/*`), health & diagnostics (`/health`, `/api/v1/system/info`), workspace routes, synchronous `/api/v1/agent/run`, and resumable/serverless `/api/v1/agent/runs/*` routes.
- `app/config.py` — Typed `pydantic-settings` `Settings` (`DEVPILOT_` prefix, `.env` loading, `SecretStr` secrets, URL password extraction, Vercel `/tmp` defaults, Postgres URL detection).
- `app/models/` — Request/response Pydantic models and structured `DevPilotError` hierarchy.
- `app/security/` — `WorkspaceGuard` (local filesystem containment), `VirtualWorkspaceGuard` (cloud virtual containment), protected path rules, `SecurityPolicy`, and `redact_secrets`.
- `app/storage/` — Storage abstraction (`WorkspaceBackend`, `LocalWorkspaceBackend`, `PostgresWorkspaceBackend`) and `PostgresRunStore` (PgBouncer-compatible `psycopg` persistence for runs, checkpoints, approvals, leases, and virtual workspaces).
- `app/tools/` — `ToolRegistry` enforcing Pydantic argument schemas and risk gating (`list_files`, `read_file`, `create_file`, `edit_file`, `delete_file`).
- `app/agent/` — `GeminiPlanner` (`llm.py`), `ContextManager` (`context.py`), `AgentOrchestrator` (`orchestrator.py`), `SQLiteRunStore` (`store.py`), and `RunManager` (`session.py`).
- `app/verification/` — `WorkspaceFileVerifier` and `ObjectiveVerifier`.
- `frontend/` — Dependency-free HTML/CSS/JS dashboard (`index.html`, `styles.css`, `app.js`).

---

## API Endpoints

| Method & Path | Auth Required (when `DEVPILOT_API_AUTH_TOKEN` set) | Description |
| --- | --- | --- |
| `GET /` & `GET /static/*` | Public | Serves the DevPilot web console |
| `GET /health` | Public | Non-sensitive health & readiness check |
| `GET /api/v1/system/info` | Public (masks local disk paths when locked) | Gemini, Postgres, storage durability, runtime mode, auth status, and tools |
| `GET /api/v1/workspace` | Protected | Active workspace label & switch readiness |
| `PUT /api/v1/workspace` | Protected | Switch workspace directory (local) or virtual workspace ID (`postgres`) |
| `GET /api/v1/workspace/files` | Protected | List files inside the active workspace |
| `GET /api/v1/workspace/file` | Protected | Read line slices of a file inside the workspace |
| `POST /api/v1/agent/run` | Protected | Run an objective synchronously |
| `POST /api/v1/agent/runs` | Protected | Queue/create a persisted agent run (`202 Accepted`) |
| `GET /api/v1/agent/runs` | Protected | List recent runs newest-first |
| `GET /api/v1/agent/runs/{run_id}` | Protected | Inspect persisted run state, trace, and verification results |
| `POST /api/v1/agent/runs/{run_id}/step` | Protected | Execute one leased serverless turn and checkpoint state |
| `POST /api/v1/agent/runs/{run_id}/approval` | Protected | Approve or reject a pending `HIGH`-risk tool call |
| `POST /api/v1/agent/runs/{run_id}/cancel` | Protected | Cancel an active/awaiting-approval run cleanly and revoke approvals |

---

## Environment Variables

Configure via `.env` locally or **Vercel Project Settings -> Environment Variables** in production:

| Variable | Required In Prod | Default | Purpose |
| --- | --- | --- | --- |
| `DEVPILOT_GEMINI_API_KEY` | **Yes** | unset | Google Gemini API key (server-side only; never exposed to browser) |
| `POSTGRES_URL` (or `DATABASE_URL` / `DEVPILOT_DATABASE_URL`) | **Yes** (for durable persistence) | unset | Neon / PostgreSQL connection string (`postgresql://...?sslmode=require`) |
| `DEVPILOT_API_AUTH_TOKEN` | **Recommended / Yes** | unset | Secret token required in `X-DevPilot-Token` or `Authorization: Bearer <token>` |
| `DEVPILOT_GEMINI_MODEL` | No | `gemini-2.5-flash` | Gemini model ID |
| `DEVPILOT_GEMINI_TIMEOUT_SECONDS` | No | `45.0` | HTTP request timeout per Gemini API call (`5.0`–`240.0`) |
| `DEVPILOT_GEMINI_RETRY_BACKOFF_SECONDS` | No | `0.25` | Base exponential backoff delay for transient Gemini retries (`0.0`–`10.0`) |
| `DEVPILOT_RATE_LIMIT_REQUESTS_PER_MINUTE` | No | `60` | Per-instance per-client sliding-window limit (`0` disables) |
| `DEVPILOT_STORAGE_BACKEND` | No | `auto` | `auto`, `local`, or `postgres` |
| `DEVPILOT_EXECUTION_MODE` | No | `auto` | `auto`, `local`, or `serverless` |
| `DEVPILOT_MAX_AGENT_STEPS` | No | `30` | Maximum steps per run (`1`–`100`) |
| `DEVPILOT_MAX_RETRIES` | No | `3` | Maximum retries per run (`0`–`10`) |
| `DEVPILOT_MAX_CONSECUTIVE_PLANNING_FAILURES` | No | `2` | Circuit breaker for consecutive Gemini planning failures |

---

## Local Setup & Launch

1. Create a virtual environment and install dependencies:
   ```powershell
   uv venv .venv --python 3.12
   uv pip install -r requirements-dev.txt
   ```
   *(Or with standard `venv`: `python -m venv .venv`, `.venv\Scripts\Activate.ps1`, `pip install -r requirements-dev.txt`.)*

2. Copy environment template and add your local Gemini key:
   ```powershell
   copy .env.example .env
   ```

3. Start DevPilot locally:
   ```powershell
   .venv\Scripts\uvicorn.exe app.main:app --host 127.0.0.1 --port 8000 --reload
   ```
   Open `http://127.0.0.1:8000/`.

---

## PostgreSQL / Neon & Vercel Deployment

1. **Create a Neon Database:** Create a project at Neon (`https://console.neon.tech`) and copy the **Pooled** connection URI (`postgresql://...?sslmode=require`), or attach Vercel's official **Neon Integration** in **Vercel Dashboard -> Storage**.
2. **Import Repo in Vercel:** Connect your GitHub repository in Vercel (`app/main.py`, `.python-version`, `requirements.txt`, `vercel.json`, and `.vercelignore` are preconfigured).
3. **Set Vercel Environment Variables** for **Production** and **Preview**:
   - `DEVPILOT_GEMINI_API_KEY`
   - `POSTGRES_URL`
   - `DEVPILOT_API_AUTH_TOKEN`
   - *(Optional)* `DEVPILOT_ENVIRONMENT=production`
4. **Redeploy:** Changing environment variables in Vercel does **not** update existing deployments automatically — trigger a **Redeploy** after saving variables.
5. **Verify Live Console:** Check that the status bar shows **Backend: Online**, **Gemini: Ready**, **Database: PostgreSQL Connected**, **Storage: Durable (Postgres)**, **Runtime: Serverless (/step)**, and unlock protected API routes with your configured `DEVPILOT_API_AUTH_TOKEN`.

---

## Running Automated Tests

```powershell
# DevPilot full automated test suite (mocked Gemini; fake psycopg + real SQLite persistence)
.venv\Scripts\pytest.exe -v

# SmartCampus workspace challenge suite
.venv\Scripts\pytest.exe agent_challenge -v

# Frontend JavaScript syntax check
node --check frontend/app.js
```

Note: Automated tests mock external Gemini calls and use an in-memory fake psycopg adapter (`FakePsycopgConnection`) for SQL adapter coverage unless explicitly run against a live Neon database and Gemini key.
