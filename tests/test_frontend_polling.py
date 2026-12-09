"""Behavioral verification of frontend/app.js polling, stale run recovery, and history restore."""

import json
from pathlib import Path
import subprocess

_PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_frontend_app_js_polling_stale_id_and_history_restore() -> None:
    """Execute frontend/app.js in a minimal Node DOM/fetch harness to verify polling & recovery."""
    js_path = _PROJECT_ROOT / "frontend" / "app.js"
    harness = r"""
const fs = require("fs");
const vm = require("vm");
const assert = require("assert");

const elements = new Map();
function makeElement(id) {
  const listeners = {};
  const el = {
    id,
    textContent: "",
    value: "",
    hidden: false,
    disabled: false,
    className: "",
    max: 30,
    valueNum: 0,
    firstChild: null,
    children: [],
    classList: { add() {}, remove() {} },
    appendChild(child) {
      this.children.push(child);
      this.firstChild = this.children[0] || null;
      return child;
    },
    removeChild(child) {
      const idx = this.children.indexOf(child);
      if (idx >= 0) this.children.splice(idx, 1);
      this.firstChild = this.children[0] || null;
    },
    addEventListener(type, fn) {
      (listeners[type] = listeners[type] || []).push(fn);
    },
    getAttribute() { return ""; },
    focus() {},
    _listeners: listeners,
  };
  return el;
}

const neededIds = [
  "health-status", "gemini-status", "approval-policy-status", "limits-status",
  "workspace-path", "refresh-workspace-btn", "task-form", "objective-input",
  "run-btn", "run-id-label", "error-banner", "approval-panel",
  "approval-message", "approval-tool-name", "approval-id-value",
  "approval-args-pre", "approval-risk-badge", "approval-reason-input",
  "approve-btn", "reject-btn", "run-status-badge", "metric-state",
  "metric-steps", "metric-retries", "metric-remaining", "metric-verified",
  "execution-progress", "progress-text", "final-summary-box",
  "final-summary-text", "plan-badge", "plan-summary", "plan-steps-list",
  "trace-count-badge", "trace-empty", "execution-log-list",
  "verification-badge", "verification-summary", "verification-evidence-list",
  "recent-runs-count", "recent-runs-empty", "recent-runs-list",
  "modified-count-badge", "modified-empty", "modified-files-list",
  "workspace-count-badge", "workspace-files-list", "preview-file-path",
  "file-preview-content",
];
neededIds.forEach((id) => elements.set(id, makeElement(id)));

const storage = new Map([["devpilot.activeRunId", "stale-id-404"]]);
const scheduledTimers = [];
let nextTimerId = 1;
const fetchCalls = [];
let pollCounter = 0;

function jsonResponse(status, body) {
  return {
    ok: status >= 200 && status < 300,
    status,
    statusText: String(status),
    async text() { return JSON.stringify(body); },
  };
}

const sandbox = {
  console,
  URLSearchParams,
  encodeURIComponent,
  Set,
  Date,
  Math,
  JSON,
  Error,
  setTimeout(fn, ms) {
    const id = nextTimerId++;
    scheduledTimers.push({ id, fn, ms, cleared: false });
    return id;
  },
  clearTimeout(id) {
    const t = scheduledTimers.find((item) => item.id === id);
    if (t) t.cleared = true;
  },
  document: {
    getElementById(id) {
      if (!elements.has(id)) elements.set(id, makeElement(id));
      return elements.get(id);
    },
    createElement(tag) { return makeElement(tag); },
    querySelectorAll() { return []; },
  },
  window: {
    localStorage: {
      getItem(k) { return storage.has(k) ? storage.get(k) : null; },
      setItem(k, v) { storage.set(k, String(v)); },
      removeItem(k) { storage.delete(k); },
    },
  },
  fetch: async (url) => {
    fetchCalls.push(url);
    if (url === "/health") return jsonResponse(200, { status: "ok" });
    if (url === "/api/v1/system/info") {
      return jsonResponse(200, {
        gemini_configured: true,
        gemini_model: "gemini-2.5-flash",
        require_approval_for_risky_ops: true,
        max_agent_steps: 30,
        max_retries: 3,
        max_consecutive_planning_failures: 2,
        workspace_root: "/workspace",
      });
    }
    if (url === "/api/v1/workspace/files") return jsonResponse(200, { entries: [] });
    if (url === "/api/v1/agent/runs") {
      return jsonResponse(200, [
        {
          run_id: "persisted-run-1",
          objective: "Existing completed task",
          status: "completed",
          steps_executed: 2,
          retries_used: 0,
          max_steps: 30,
          max_retries: 3,
          remaining_steps: 28,
          verified: true,
          execution_log: [],
          modified_files: [],
          verification_results: [],
        },
      ]);
    }
    if (url === "/api/v1/agent/runs/stale-id-404") {
      return jsonResponse(404, {
        error: { code: "RUN_NOT_FOUND", message: "Run 'stale-id-404' was not found." },
      });
    }
    if (url === "/api/v1/agent/runs/run-live-1") {
      pollCounter += 1;
      const status = pollCounter === 1 ? "executing" : "completed";
      return jsonResponse(200, {
        run_id: "run-live-1",
        objective: "Live task",
        status,
        steps_executed: pollCounter,
        retries_used: 0,
        max_steps: 30,
        max_retries: 3,
        remaining_steps: 30 - pollCounter,
        verified: status === "completed",
        execution_log: [],
        modified_files: [],
        verification_results: [],
      });
    }
    throw new Error("Unexpected URL: " + url);
  },
};

(async () => {
  const code = fs.readFileSync(process.argv[1], "utf8");
  vm.runInNewContext(code, sandbox);
  await new Promise((r) => setImmediate(r));
  await new Promise((r) => setImmediate(r));

  // 1. Stale run ID from localStorage must be cleared gracefully on 404 RUN_NOT_FOUND
  assert.strictEqual(storage.has("devpilot.activeRunId"), false);
  assert.ok(elements.get("error-banner").textContent.includes("stale reference has been cleared"));
  assert.strictEqual(elements.get("recent-runs-count").textContent, "1");
  assert.strictEqual(elements.get("limits-status").textContent, "30 steps / 3 retries / 2 plan fails");

  // 2. Submitting a new run starts polling and stops automatically once terminal state reached
  sandbox.fetch = async (url, opts) => {
    fetchCalls.push(url);
    if (url === "/api/v1/agent/runs" && opts && opts.method === "POST") {
      return jsonResponse(202, {
        run_id: "run-live-1",
        objective: "Live task",
        status: "pending",
        steps_executed: 0,
        retries_used: 0,
        max_steps: 30,
        max_retries: 3,
        remaining_steps: 30,
        verified: false,
        execution_log: [],
        modified_files: [],
        verification_results: [],
      });
    }
    if (url === "/api/v1/agent/runs/run-live-1") {
      pollCounter += 1;
      const status = pollCounter === 1 ? "executing" : "completed";
      return jsonResponse(200, {
        run_id: "run-live-1",
        objective: "Live task",
        status,
        steps_executed: pollCounter,
        retries_used: 0,
        max_steps: 30,
        max_retries: 3,
        remaining_steps: 30 - pollCounter,
        verified: status === "completed",
        execution_log: [],
        modified_files: [],
        verification_results: [],
      });
    }
    if (url === "/api/v1/agent/runs" || url === "/api/v1/workspace/files") {
      return jsonResponse(200, { entries: [] });
    }
    return jsonResponse(200, []);
  };

  elements.get("objective-input").value = "Live task";
  await elements.get("task-form")._listeners.submit[0]({ preventDefault() {} });
  assert.strictEqual(storage.get("devpilot.activeRunId"), "run-live-1");

  // Trigger poll #1 (executing -> schedules poll #2)
  const pendingTimers1 = scheduledTimers.filter((t) => !t.cleared);
  assert.strictEqual(pendingTimers1.length, 1);
  pendingTimers1[0].cleared = true;
  await pendingTimers1[0].fn();

  // Trigger poll #2 (completed -> stops polling, no new uncleared timers)
  const pendingTimers2 = scheduledTimers.filter((t) => !t.cleared);
  assert.strictEqual(pendingTimers2.length, 1);
  pendingTimers2[0].cleared = true;
  await pendingTimers2[0].fn();

  const remainingActiveTimers = scheduledTimers.filter((t) => !t.cleared);
  assert.strictEqual(remainingActiveTimers.length, 0);
  assert.strictEqual(elements.get("run-status-badge").textContent, "COMPLETED");
  assert.strictEqual(elements.get("metric-remaining").textContent, "28 steps left");
})();
"""
    proc = subprocess.run(
        ["node", "-e", harness, str(js_path)],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert proc.returncode == 0, f"Node harness failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


def test_frontend_app_js_workspace_settings_switch_and_validation() -> None:
    """Verify Workspace Settings UI displays workspace, validates errors, switches, and refreshes files."""
    js_path = _PROJECT_ROOT / "frontend" / "app.js"
    harness = r"""
const fs = require("fs");
const vm = require("vm");
const assert = require("assert");

const elements = new Map();
function makeElement(id) {
  const listeners = {};
  const attrs = {};
  return {
    id,
    textContent: "",
    value: "",
    hidden: false,
    disabled: false,
    className: "",
    max: 30,
    firstChild: null,
    children: [],
    classList: { add() {}, remove() {} },
    setAttribute(k, v) { attrs[k] = String(v); },
    getAttribute(k) { return attrs[k] || ""; },
    appendChild(child) {
      this.children.push(child);
      this.firstChild = this.children[0] || null;
      return child;
    },
    removeChild(child) {
      const idx = this.children.indexOf(child);
      if (idx >= 0) this.children.splice(idx, 1);
      this.firstChild = this.children[0] || null;
    },
    addEventListener(type, fn) {
      (listeners[type] = listeners[type] || []).push(fn);
    },
    focus() {},
    _listeners: listeners,
    _attrs: attrs,
  };
}

const storage = new Map();
let activeWorkspace = "/workspace/one";
let fileListRefreshCount = 0;

function jsonResponse(status, body) {
  return {
    ok: status >= 200 && status < 300,
    status,
    statusText: String(status),
    async text() { return JSON.stringify(body); },
  };
}

const sandbox = {
  console,
  URLSearchParams,
  encodeURIComponent,
  Set,
  Date,
  Math,
  JSON,
  Error,
  setTimeout: () => 1,
  clearTimeout: () => {},
  document: {
    getElementById(id) {
      if (!elements.has(id)) elements.set(id, makeElement(id));
      return elements.get(id);
    },
    createElement(tag) { return makeElement(tag); },
    querySelectorAll() { return []; },
  },
  window: {
    localStorage: {
      getItem(k) { return storage.has(k) ? storage.get(k) : null; },
      setItem(k, v) { storage.set(k, String(v)); },
      removeItem(k) { storage.delete(k); },
    },
  },
  fetch: async (url, opts = {}) => {
    if (url === "/health") {
      return jsonResponse(200, { status: "ok" });
    }
    if (url === "/api/v1/system/info") {
      return jsonResponse(200, {
        gemini_configured: true,
        gemini_model: "gemini-2.5-flash",
        require_approval_for_risky_ops: true,
        workspace_root: activeWorkspace,
        max_agent_steps: 30,
        max_retries: 3,
        max_consecutive_planning_failures: 2,
      });
    }
    if (url === "/api/v1/workspace" && opts.method === "PUT") {
      const payload = JSON.parse(opts.body);
      if (payload.workspace_root === "/missing/dir") {
        return jsonResponse(400, {
          error: { code: "INVALID_WORKSPACE_PATH", message: "Workspace directory does not exist." },
        });
      }
      activeWorkspace = payload.workspace_root;
      return jsonResponse(200, {
        workspace_root: activeWorkspace,
        persisted: true,
        can_switch: true,
        active_runs_count: 0,
        message: `Workspace switched to ${activeWorkspace}`,
      });
    }
    if (url === "/api/v1/workspace/files") {
      fileListRefreshCount += 1;
      return jsonResponse(200, {
        entries: activeWorkspace === "/workspace/two"
          ? [{ path: "from_two.py", type: "file", size_bytes: 12 }]
          : [{ path: "from_one.py", type: "file", size_bytes: 8 }],
      });
    }
    if (url === "/api/v1/agent/runs") {
      return jsonResponse(200, []);
    }
    return jsonResponse(404, { error: { code: "NOT_FOUND", message: "Not found" } });
  },
};

(async () => {
  const code = fs.readFileSync(process.argv[1], "utf8");
  vm.runInNewContext(code, sandbox);
  await new Promise((r) => setImmediate(r));
  await new Promise((r) => setImmediate(r));

  assert.strictEqual(elements.get("workspace-path").textContent, "/workspace/one");
  assert.strictEqual(elements.get("workspace-input").value, "/workspace/one");
  const initialCount = fileListRefreshCount;

  // 1. Blank input validation error
  elements.get("workspace-input").value = "   ";
  await elements.get("workspace-form")._listeners.submit[0]({ preventDefault() {} });
  assert.strictEqual(elements.get("workspace-feedback").hidden, false);
  assert.ok(elements.get("workspace-feedback").className.includes("alert-error"));

  // 2. Backend rejection keeps active workspace unchanged and shows error
  elements.get("workspace-input").value = "/missing/dir";
  await elements.get("workspace-form")._listeners.submit[0]({ preventDefault() {} });
  assert.strictEqual(elements.get("workspace-path").textContent, "/workspace/one");
  assert.ok(elements.get("workspace-feedback").className.includes("alert-error"));
  assert.ok(elements.get("workspace-feedback").textContent.includes("INVALID_WORKSPACE_PATH"));

  // 3. Valid switch updates displayed workspace, shows success, and refreshes file explorer
  elements.get("workspace-input").value = "/workspace/two";
  await elements.get("workspace-form")._listeners.submit[0]({ preventDefault() {} });
  assert.strictEqual(elements.get("workspace-path").textContent, "/workspace/two");
  assert.ok(elements.get("workspace-feedback").className.includes("alert-success"));
  assert.ok(elements.get("workspace-feedback").textContent.includes("/workspace/two"));
  assert.ok(fileListRefreshCount > initialCount);
  assert.strictEqual(elements.get("workspace-count-badge").textContent, "1");
})();
"""
    proc = subprocess.run(
        ["node", "-e", harness, str(js_path)],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert proc.returncode == 0, f"Node harness failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
