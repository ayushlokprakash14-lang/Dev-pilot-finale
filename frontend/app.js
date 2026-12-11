(() => {
  const POLL_INTERVAL_MS = 350;
  const ACTIVE_STATES = new Set(["pending", "planning", "executing", "verifying"]);
  const STORAGE_KEY_ACTIVE_RUN = "devpilot.activeRunId";

  const state = {
    activeRunId: null,
    activeRunWorkspace: null,
    currentWorkspaceRoot: null,
    executionMode: "local",
    storageBackend: "local",
    storageDurable: true,
    authRequired: false,
    pollTimer: null,
    pollInFlight: false,
    pollGeneration: 0,
    selectedFilePath: null,
    submittingApproval: false,
    switchingWorkspace: false,
    maxAgentSteps: null,
    maxRetries: null,
    maxPlanningFailures: null,
  };

  const els = {
    healthStatus: document.getElementById("health-status"),
    geminiStatus: document.getElementById("gemini-status"),
    dbStatus: document.getElementById("db-status"),
    storageStatus: document.getElementById("storage-status"),
    executionModeStatus: document.getElementById("execution-mode-status"),
    authStatus: document.getElementById("auth-status"),
    buildInfo: document.getElementById("build-info"),
    approvalPolicyStatus: document.getElementById("approval-policy-status"),
    limitsStatus: document.getElementById("limits-status"),
    workspacePath: document.getElementById("workspace-path"),
    workspaceForm: document.getElementById("workspace-form"),
    workspaceInput: document.getElementById("workspace-input"),
    applyWorkspaceBtn: document.getElementById("apply-workspace-btn"),
    workspaceFeedback: document.getElementById("workspace-feedback"),
    configBanner: document.getElementById("config-banner"),
    authTokenBar: document.getElementById("auth-token-bar"),
    apiTokenInput: document.getElementById("api-token-input"),
    clearTokenBtn: document.getElementById("clear-token-btn"),
    refreshWorkspaceBtn: document.getElementById("refresh-workspace-btn"),
    taskForm: document.getElementById("task-form"),
    objectiveInput: document.getElementById("objective-input"),
    runBtn: document.getElementById("run-btn"),
    cancelRunBtn: document.getElementById("cancel-run-btn"),
    runIdLabel: document.getElementById("run-id-label"),
    errorBanner: document.getElementById("error-banner"),
    approvalPanel: document.getElementById("approval-panel"),
    approvalMessage: document.getElementById("approval-message"),
    approvalToolName: document.getElementById("approval-tool-name"),
    approvalIdValue: document.getElementById("approval-id-value"),
    approvalArgsPre: document.getElementById("approval-args-pre"),
    approvalRiskBadge: document.getElementById("approval-risk-badge"),
    approvalReasonInput: document.getElementById("approval-reason-input"),
    approveBtn: document.getElementById("approve-btn"),
    rejectBtn: document.getElementById("reject-btn"),
    runStatusBadge: document.getElementById("run-status-badge"),
    metricState: document.getElementById("metric-state"),
    metricSteps: document.getElementById("metric-steps"),
    metricRetries: document.getElementById("metric-retries"),
    metricRemaining: document.getElementById("metric-remaining"),
    metricVerified: document.getElementById("metric-verified"),
    executionProgress: document.getElementById("execution-progress"),
    progressText: document.getElementById("progress-text"),
    finalSummaryBox: document.getElementById("final-summary-box"),
    finalSummaryText: document.getElementById("final-summary-text"),
    planBadge: document.getElementById("plan-badge"),
    planSummary: document.getElementById("plan-summary"),
    planStepsList: document.getElementById("plan-steps-list"),
    traceCountBadge: document.getElementById("trace-count-badge"),
    traceEmpty: document.getElementById("trace-empty"),
    executionLogList: document.getElementById("execution-log-list"),
    verificationBadge: document.getElementById("verification-badge"),
    verificationSummary: document.getElementById("verification-summary"),
    verificationEvidenceList: document.getElementById("verification-evidence-list"),
    recentRunsCount: document.getElementById("recent-runs-count"),
    recentRunsEmpty: document.getElementById("recent-runs-empty"),
    recentRunsList: document.getElementById("recent-runs-list"),
    modifiedCountBadge: document.getElementById("modified-count-badge"),
    modifiedEmpty: document.getElementById("modified-empty"),
    modifiedFilesList: document.getElementById("modified-files-list"),
    workspaceCountBadge: document.getElementById("workspace-count-badge"),
    workspaceFilesList: document.getElementById("workspace-files-list"),
    previewFilePath: document.getElementById("preview-file-path"),
    filePreviewContent: document.getElementById("file-preview-content"),
  };

  function saveActiveRunId(runId) {
    state.activeRunId = runId;
    try {
      if (runId) {
        window.localStorage.setItem(STORAGE_KEY_ACTIVE_RUN, runId);
      } else {
        window.localStorage.removeItem(STORAGE_KEY_ACTIVE_RUN);
      }
    } catch {
      // Ignore storage errors in restricted browser contexts.
    }
  }

  function loadStoredRunId() {
    try {
      return window.localStorage.getItem(STORAGE_KEY_ACTIVE_RUN);
    } catch {
      return null;
    }
  }

  function showError(message) {
    els.errorBanner.textContent = message;
    els.errorBanner.hidden = false;
  }

  function clearError() {
    els.errorBanner.textContent = "";
    els.errorBanner.hidden = true;
  }

  function showWorkspaceFeedback(message, kind = "success") {
    if (!els.workspaceFeedback) return;
    els.workspaceFeedback.textContent = message;
    els.workspaceFeedback.className =
      kind === "error"
        ? "alert alert-error workspace-feedback"
        : "alert alert-success workspace-feedback";
    if (typeof els.workspaceFeedback.setAttribute === "function") {
      els.workspaceFeedback.setAttribute("role", kind === "error" ? "alert" : "status");
    }
    els.workspaceFeedback.hidden = false;
  }

  function clearWorkspaceFeedback() {
    if (!els.workspaceFeedback) return;
    els.workspaceFeedback.textContent = "";
    els.workspaceFeedback.hidden = true;
  }

  function resetRunDisplay() {
    saveActiveRunId(null);
    state.activeRunWorkspace = null;
    els.runIdLabel.hidden = true;
    els.runIdLabel.textContent = "";
    els.runStatusBadge.className = "badge badge-neutral";
    els.runStatusBadge.textContent = "IDLE";
    els.metricState.textContent = "Idle";
    els.metricSteps.textContent = "0";
    els.metricRetries.textContent = "0";
    els.metricRemaining.textContent = "—";
    els.metricVerified.textContent = "Not Run";
    els.executionProgress.value = 0;
    els.progressText.textContent = "0%";
    els.finalSummaryBox.hidden = true;
    els.finalSummaryText.textContent = "";
    els.approvalPanel.hidden = true;
    els.planBadge.className = "badge badge-neutral";
    els.planBadge.textContent = "None";
    els.planSummary.textContent = "Submit an objective to generate a structured execution plan.";
    clearChildren(els.planStepsList);
    els.traceCountBadge.textContent = "0 entries";
    els.traceEmpty.hidden = false;
    clearChildren(els.executionLogList);
    els.verificationBadge.className = "badge badge-neutral";
    els.verificationBadge.textContent = "Pending";
    els.verificationSummary.textContent =
      "Verification checks actual files on disk inside the configured workspace before reporting completion.";
    clearChildren(els.verificationEvidenceList);
    els.modifiedCountBadge.textContent = "0";
    els.modifiedEmpty.hidden = false;
    clearChildren(els.modifiedFilesList);
    els.runBtn.disabled = false;
    els.runBtn.textContent = "Run Task";
  }

  function getStoredApiToken() {
    try {
      return typeof window !== "undefined" && window.sessionStorage
        ? window.sessionStorage.getItem("devpilot_api_token") || ""
        : "";
    } catch {
      return "";
    }
  }

  function setStoredApiToken(token) {
    try {
      if (typeof window !== "undefined" && window.sessionStorage) {
        if (token) {
          window.sessionStorage.setItem("devpilot_api_token", token);
        } else {
          window.sessionStorage.removeItem("devpilot_api_token");
        }
      }
    } catch {
      // Ignore storage errors in restricted browser contexts.
    }
  }

  function updateConfigBanner(notices, kind = "warning") {
    if (!els.configBanner) return;
    if (!notices || notices.length === 0) {
      els.configBanner.textContent = "";
      els.configBanner.hidden = true;
      return;
    }
    els.configBanner.textContent = notices.join(" ");
    els.configBanner.className =
      kind === "error"
        ? "alert alert-error workspace-feedback"
        : "alert alert-warning workspace-feedback";
    els.configBanner.hidden = false;
  }

  async function apiFetch(url, options = {}) {
    const token = getStoredApiToken().trim();
    const authHeaders = token ? { "X-DevPilot-Token": token } : {};
    const response = await fetch(url, {
      headers: { "Content-Type": "application/json", ...authHeaders, ...(options.headers || {}) },
      ...options,
    });
    const text = await response.text();
    let data = null;
    try {
      data = text ? JSON.parse(text) : null;
    } catch {
      data = null;
    }

    if (!response.ok) {
      const errCode = data?.error?.code || `HTTP_${response.status}`;
      const errMsg = data?.error?.message || response.statusText || "Request failed.";
      const requestId = data?.request_id ? ` [Request ID: ${data.request_id}]` : "";
      if (response.status === 401 && els.authTokenBar) {
        els.authTokenBar.hidden = false;
      }
      const err = new Error(`${errCode}: ${errMsg}${requestId}`);
      err.code = errCode;
      err.status = response.status;
      throw err;
    }
    return data;
  }

  function statusBadgeClass(status) {
    switch (status) {
      case "completed":
      case "passed":
      case "succeeded":
      case "approved":
      case "cached_unchanged":
        return "badge badge-success";
      case "awaiting_approval":
      case "interrupted":
      case "retrying":
      case "replanned":
      case "partial":
        return "badge badge-warning";
      case "failed":
      case "error":
      case "rejected":
      case "skipped_duplicate":
      case "skipped_parallel_conflict":
        return "badge badge-error";
      case "planning":
      case "executing":
      case "verifying":
      case "pending":
      case "started":
      case "in_progress":
      case "planned":
        return "badge badge-info";
      default:
        return "badge badge-neutral";
    }
  }

  function formatTimestamp(isoString) {
    if (!isoString) return "";
    const parsed = new Date(isoString);
    return Number.isNaN(parsed.getTime()) ? isoString : parsed.toLocaleTimeString();
  }

  function clearChildren(node) {
    while (node.firstChild) {
      node.removeChild(node.firstChild);
    }
  }

  function createEl(tag, className, text) {
    const el = document.createElement(tag);
    if (className) el.className = className;
    if (text !== undefined && text !== null) el.textContent = String(text);
    return el;
  }

  function renderPlan(run) {
    clearChildren(els.planStepsList);
    const plan = run.plan;
    if (!plan) {
      els.planBadge.className = "badge badge-neutral";
      els.planBadge.textContent = run.status === "planning" ? "Generating..." : "None";
      els.planSummary.textContent =
        run.status === "planning"
          ? "Generating structured execution plan..."
          : "No execution plan generated yet.";
      return;
    }

    els.planSummary.textContent = plan.replan_reason
      ? `${plan.summary} (Rev ${plan.revision || 1}: ${plan.replan_reason})`
      : plan.summary;
    const steps = Array.isArray(plan.steps) ? plan.steps : [];
    els.planBadge.className = "badge badge-info";
    const revTag = plan.revision && plan.revision > 1 ? ` · Rev ${plan.revision}` : "";
    els.planBadge.textContent = `${steps.length} step${steps.length === 1 ? "" : "s"}${revTag}`;

    const toolActionsExecuted = (run.execution_log || []).filter((e) =>
      e.action.startsWith("tool:")
    ).length;

    steps.forEach((stepText, index) => {
      let stepStatus = "pending";
      if (run.status === "completed") {
        stepStatus = "completed";
      } else if (run.status === "failed" || run.status === "interrupted") {
        stepStatus = index < toolActionsExecuted ? "completed" : "failed";
      } else if (index < toolActionsExecuted) {
        stepStatus = "completed";
      } else if (index === toolActionsExecuted && ACTIVE_STATES.has(run.status)) {
        stepStatus = "in_progress";
      }

      const li = createEl("li", "plan-item");
      const label = createEl("span", "", `${index + 1}. ${stepText}`);
      const badge = createEl("span", statusBadgeClass(stepStatus), stepStatus.replace("_", " "));
      li.appendChild(label);
      li.appendChild(badge);
      els.planStepsList.appendChild(li);
    });
  }

  function renderExecutionLog(run) {
    clearChildren(els.executionLogList);
    const entries = Array.isArray(run.execution_log) ? run.execution_log : [];
    els.traceCountBadge.textContent = `${entries.length} entr${entries.length === 1 ? "y" : "ies"}`;
    els.traceEmpty.hidden = entries.length > 0;

    entries.forEach((entry) => {
      const li = createEl("li", "trace-item");

      const head = createEl("div", "trace-item-head");
      const title = createEl(
        "span",
        "trace-title",
        `Step ${entry.step} · ${entry.action}`
      );
      const rightGroup = createEl("div", "trace-meta");
      const badge = createEl("span", statusBadgeClass(entry.status), entry.status);
      const timeSpan = createEl("span", "trace-meta", ` ${formatTimestamp(entry.timestamp)}`);
      rightGroup.appendChild(badge);
      rightGroup.appendChild(timeSpan);
      head.appendChild(title);
      head.appendChild(rightGroup);
      li.appendChild(head);

      const details = entry.details || {};
      if (details.rationale) {
        li.appendChild(createEl("p", "muted-text", `Why: ${details.rationale}`));
      }
      if (details.arguments !== undefined) {
        const argWrap = createEl("div", "code-block-wrapper");
        argWrap.appendChild(createEl("span", "field-label", "Arguments"));
        argWrap.appendChild(
          createEl("pre", "code-block", JSON.stringify(details.arguments, null, 2))
        );
        li.appendChild(argWrap);
      }

      if (details.result !== undefined) {
        const resWrap = createEl("div", "code-block-wrapper");
        resWrap.appendChild(createEl("span", "field-label", "Observed Result"));
        resWrap.appendChild(
          createEl("pre", "code-block", JSON.stringify(details.result, null, 2))
        );
        li.appendChild(resWrap);
      } else if (details.summary || details.message || details.error) {
        const msg = details.error || details.message || details.summary;
        const msgEl = createEl(
          "p",
          entry.status === "error" || entry.status === "failed" || entry.status === "interrupted"
            ? "alert alert-error"
            : "muted-text",
          msg
        );
        li.appendChild(msgEl);
      }

      els.executionLogList.appendChild(li);
    });
  }

  function renderVerification(run) {
    clearChildren(els.verificationEvidenceList);
    const results = Array.isArray(run.verification_results) ? run.verification_results : [];

    if (results.length === 0) {
      els.verificationBadge.className = "badge badge-neutral";
      els.verificationBadge.textContent = run.status === "verifying" ? "Verifying..." : "Pending";
      els.verificationSummary.textContent =
        run.status === "failed" || run.status === "interrupted"
          ? "Run did not reach workspace verification."
          : "Verification inspects actual disk state after execution finishes.";
      return;
    }

    const latest = results[results.length - 1];
    els.verificationBadge.className = statusBadgeClass(latest.status);
    els.verificationBadge.textContent = latest.status.toUpperCase();
    els.verificationSummary.textContent = latest.summary;

    (latest.evidence || []).forEach((line) => {
      els.verificationEvidenceList.appendChild(createEl("li", "evidence-item", line));
    });
  }

  function renderModifiedFiles(run) {
    clearChildren(els.modifiedFilesList);
    const modified = Array.isArray(run.modified_files) ? run.modified_files : [];
    els.modifiedCountBadge.textContent = String(modified.length);
    els.modifiedEmpty.hidden = modified.length > 0;

    modified.forEach((relPath) => {
      const li = createEl("li");
      const btn = createEl("button", "file-item-btn");
      btn.type = "button";
      if (state.selectedFilePath === relPath) btn.classList.add("is-selected");
      btn.appendChild(createEl("span", "", relPath));
      btn.appendChild(createEl("span", "badge badge-info", "Inspect"));
      btn.addEventListener("click", () => loadFilePreview(relPath));
      li.appendChild(btn);
      els.modifiedFilesList.appendChild(li);
    });
  }

  function renderApprovalPanel(run) {
    const pending = run.pending_approval;
    if (run.status === "awaiting_approval" && pending) {
      els.approvalPanel.hidden = false;
      els.approvalMessage.textContent = pending.message || "Explicit approval required.";
      els.approvalToolName.textContent = pending.tool || "unknown";
      els.approvalIdValue.textContent = pending.approval_id || "";
      els.approvalRiskBadge.textContent = `${(pending.risk_level || "high").toUpperCase()} RISK`;
      els.approvalArgsPre.textContent = JSON.stringify(pending.arguments || {}, null, 2);
      els.approveBtn.disabled = state.submittingApproval;
      els.rejectBtn.disabled = state.submittingApproval;
    } else {
      els.approvalPanel.hidden = true;
      els.approvalReasonInput.value = "";
    }
  }

  function renderRun(run) {
    if (!run) return;

    state.activeRunWorkspace = run.workspace_root || state.currentWorkspaceRoot || null;
    if (run.run_id) {
      els.runIdLabel.hidden = false;
      els.runIdLabel.textContent = `Run: ${run.run_id}`;
    }

    const maxSteps = run.max_steps ?? state.maxAgentSteps ?? 30;
    const maxRetries = run.max_retries ?? state.maxRetries ?? 3;
    const remainingSteps =
      run.remaining_steps ?? Math.max(0, maxSteps - (run.steps_executed || 0));

    els.runStatusBadge.className = statusBadgeClass(run.status);
    els.runStatusBadge.textContent = run.status.replace("_", " ").toUpperCase();
    els.metricState.textContent = run.status.replace("_", " ");
    els.metricSteps.textContent = `${run.steps_executed} / ${maxSteps}`;
    els.metricRetries.textContent = `${run.retries_used} / ${maxRetries}`;
    els.metricRemaining.textContent = `${remainingSteps} steps left`;

    els.executionProgress.max = maxSteps;
    if (run.status === "completed") {
      els.executionProgress.value = maxSteps;
      els.progressText.textContent = `100% (${run.steps_executed}/${maxSteps} steps)`;
    } else {
      els.executionProgress.value = Math.min(run.steps_executed || 0, maxSteps);
      const pct = maxSteps > 0 ? Math.round(((run.steps_executed || 0) / maxSteps) * 100) : 0;
      els.progressText.textContent = `${pct}% (${remainingSteps} remaining)`;
    }

    if (run.verified) {
      els.metricVerified.textContent = "Verified on disk";
    } else if (run.status === "failed") {
      els.metricVerified.textContent = "Failed";
    } else if (run.status === "interrupted") {
      els.metricVerified.textContent = "Interrupted";
    } else if (run.status === "awaiting_approval") {
      els.metricVerified.textContent = "Awaiting approval";
    } else {
      els.metricVerified.textContent = "Pending";
    }

    if ((run.status === "failed" || run.status === "interrupted") && run.error) {
      showError(run.error);
    }

    if (run.final_summary) {
      els.finalSummaryBox.hidden = false;
      els.finalSummaryText.textContent = run.stop_reason
        ? `${run.final_summary}\n\nStop reason: ${run.stop_reason}`
        : run.final_summary;
    } else if (run.stop_reason && run.status !== "failed" && run.status !== "interrupted") {
      els.finalSummaryBox.hidden = false;
      els.finalSummaryText.textContent = `Status note: ${run.stop_reason}`;
    } else {
      els.finalSummaryBox.hidden = true;
      els.finalSummaryText.textContent = "";
    }

    const isBusy = ACTIVE_STATES.has(run.status);
    els.runBtn.disabled = isBusy;
    els.runBtn.textContent = isBusy ? "Running..." : "Run Task";
    if (els.cancelRunBtn) {
      const canCancel = isBusy || run.status === "awaiting_approval";
      els.cancelRunBtn.hidden = !canCancel;
      els.cancelRunBtn.disabled = !canCancel;
    }

    renderApprovalPanel(run);
    renderPlan(run);
    renderExecutionLog(run);
    renderVerification(run);
    renderModifiedFiles(run);
  }

  function renderRecentRuns(runs) {
    clearChildren(els.recentRunsList);
    const items = Array.isArray(runs) ? runs : [];
    els.recentRunsCount.textContent = String(items.length);
    els.recentRunsEmpty.hidden = items.length > 0;

    items.forEach((run) => {
      const li = createEl("li");
      const btn = createEl("button", "file-item-btn");
      btn.type = "button";
      if (state.activeRunId === run.run_id) btn.classList.add("is-selected");
      const shortObjective =
        run.objective.length > 36 ? `${run.objective.slice(0, 36)}...` : run.objective;
      btn.appendChild(createEl("span", "", shortObjective));
      btn.appendChild(
        createEl("span", statusBadgeClass(run.status), run.status.replace("_", " "))
      );
      btn.addEventListener("click", () => selectRun(run.run_id));
      li.appendChild(btn);
      els.recentRunsList.appendChild(li);
    });
  }

  async function loadRecentRuns() {
    try {
      const runs = await apiFetch("/api/v1/agent/runs");
      renderRecentRuns(runs);
      return runs;
    } catch {
      return [];
    }
  }

  async function loadSystemStatus() {
    try {
      const [health, info] = await Promise.all([
        apiFetch("/health"),
        apiFetch("/api/v1/system/info"),
      ]);
      els.healthStatus.textContent = health.status === "ok" ? "Online" : health.status;
      els.healthStatus.className = "status-text status-ok";

      if (info.gemini_configured) {
        els.geminiStatus.textContent = `Ready (${info.gemini_model})`;
        els.geminiStatus.className = "status-text status-ok";
      } else {
        els.geminiStatus.textContent = "Missing (set DEVPILOT_GEMINI_API_KEY)";
        els.geminiStatus.className = "status-text status-warn";
      }

      els.approvalPolicyStatus.textContent = info.require_approval_for_risky_ops
        ? "Enabled (HIGH risk gated)"
        : "Disabled";
      state.maxAgentSteps = info.max_agent_steps;
      state.maxRetries = info.max_retries;
      state.maxPlanningFailures = info.max_consecutive_planning_failures;
      state.currentWorkspaceRoot = info.workspace_root;
      state.executionMode = info.execution_mode || "local";
      state.storageBackend = info.storage_backend || "local";
      state.storageDurable = info.storage_durable !== false;
      state.authRequired = Boolean(info.auth_required);

      const dbConfigured = Boolean(info.database_configured);
      const dbConnected = Boolean(info.database_connected);
      const hasToken = Boolean(getStoredApiToken().trim());

      if (els.dbStatus) {
        if (dbConnected) {
          els.dbStatus.textContent = "PostgreSQL Connected";
          els.dbStatus.className = "status-text status-ok";
        } else if (dbConfigured) {
          els.dbStatus.textContent = "PostgreSQL Disconnected";
          els.dbStatus.className = "status-text status-err";
        } else if (state.storageBackend === "ephemeral_tmp") {
          els.dbStatus.textContent = "Not Connected (set POSTGRES_URL)";
          els.dbStatus.className = "status-text status-warn";
        } else {
          els.dbStatus.textContent = "SQLite (Local)";
          els.dbStatus.className = "status-text status-ok";
        }
      }

      if (els.storageStatus) {
        if (!state.storageDurable) {
          els.storageStatus.textContent = "Ephemeral (/tmp)";
          els.storageStatus.className = "status-text status-warn";
        } else if (state.storageBackend === "postgres") {
          els.storageStatus.textContent = "Durable (Postgres)";
          els.storageStatus.className = "status-text status-ok";
        } else {
          els.storageStatus.textContent = "Durable (Disk)";
          els.storageStatus.className = "status-text status-ok";
        }
      }

      if (els.executionModeStatus) {
        els.executionModeStatus.textContent =
          state.executionMode === "serverless" ? "Serverless (/step)" : "Local Worker";
        els.executionModeStatus.className = "status-text";
      }

      if (els.buildInfo) {
        els.buildInfo.textContent = info.build_id || "unknown";
        els.buildInfo.title = `Deployment build: ${info.build_id || "unknown"}`;
      }

      if (els.authStatus) {
        if (!state.authRequired) {
          els.authStatus.textContent = "Open";
          els.authStatus.className = "status-text";
        } else if (hasToken) {
          els.authStatus.textContent = "Token Unlocked";
          els.authStatus.className = "status-text status-ok";
        } else {
          els.authStatus.textContent = "Token Required";
          els.authStatus.className = "status-text status-warn";
        }
      }

      if (els.authTokenBar) {
        els.authTokenBar.hidden = !state.authRequired;
      }

      els.limitsStatus.textContent =
        `${info.max_agent_steps} steps / ${info.max_retries} retries / ${info.max_consecutive_planning_failures} plan fails`;
      els.workspacePath.textContent = info.workspace_root;
      if (els.workspaceInput && !els.workspaceInput.value.trim()) {
        els.workspaceInput.value = info.workspace_root;
      }
      if (els.workspaceInput && state.storageBackend === "postgres") {
        els.workspaceInput.placeholder = "Virtual workspace ID (e.g. default, project-a)";
      }
      if (els.applyWorkspaceBtn && state.storageBackend === "ephemeral_tmp") {
        els.applyWorkspaceBtn.disabled = true;
        if (els.workspaceInput) {
          els.workspaceInput.placeholder =
            "Cloud workspace switching requires POSTGRES_URL (local C:\\ paths are inaccessible to Vercel)";
        }
      } else if (els.applyWorkspaceBtn && !state.switchingWorkspace) {
        els.applyWorkspaceBtn.disabled = false;
      }

      const setupNotices = [];
      let noticeKind = "warning";
      if (!info.gemini_configured) {
        setupNotices.push("Gemini is not configured: set DEVPILOT_GEMINI_API_KEY in Vercel Environment Variables.");
      }
      if (dbConfigured && !dbConnected) {
        noticeKind = "error";
        setupNotices.push(
          info.database_error ||
            "PostgreSQL connection failed: verify POSTGRES_URL / DATABASE_URL and Neon SSL settings."
        );
      } else if (!state.storageDurable) {
        setupNotices.push(
          "Running with ephemeral /tmp storage on Vercel; configure POSTGRES_URL (Neon PostgreSQL) for durable runs and files."
        );
      }
      if (state.authRequired && !hasToken) {
        setupNotices.push(
          "API authentication is active (DEVPILOT_API_AUTH_TOKEN): enter your access token below to load runs and files."
        );
      }
      updateConfigBanner(setupNotices, noticeKind);
    } catch (err) {
      els.healthStatus.textContent = "Offline";
      els.healthStatus.className = "status-text status-err";
      showError(`Unable to reach DevPilot backend: ${err.message}`);
    }
  }

  async function loadWorkspaceFiles() {
    try {
      const data = await apiFetch("/api/v1/workspace/files");
      clearChildren(els.workspaceFilesList);
      const entries = (data.entries || []).filter((e) => e.type === "file");
      els.workspaceCountBadge.textContent = String(entries.length);

      if (entries.length === 0) {
        const empty = createEl("li", "muted-text", "No readable files in workspace.");
        els.workspaceFilesList.appendChild(empty);
        return;
      }

      entries.forEach((entry) => {
        const li = createEl("li");
        const btn = createEl("button", "file-item-btn");
        btn.type = "button";
        if (state.selectedFilePath === entry.path) btn.classList.add("is-selected");
        btn.appendChild(createEl("span", "", entry.path));
        btn.appendChild(createEl("span", "mono-muted", `${entry.size_bytes ?? 0} B`));
        btn.addEventListener("click", () => loadFilePreview(entry.path));
        li.appendChild(btn);
        els.workspaceFilesList.appendChild(li);
      });
    } catch (err) {
      showError(`Failed to list workspace files: ${err.message}`);
    }
  }

  async function loadFilePreview(relPath) {
    state.selectedFilePath = relPath;
    els.previewFilePath.textContent = relPath;
    els.filePreviewContent.textContent = "Loading...";
    try {
      const data = await apiFetch(
        `/api/v1/workspace/file?path=${encodeURIComponent(relPath)}`
      );
      els.filePreviewContent.textContent = data.content || "(empty file)";
    } catch (err) {
      els.filePreviewContent.textContent = `Unable to read file: ${err.message}`;
    }
  }

  function stopPolling() {
    state.pollGeneration += 1;
    if (state.pollTimer !== null) {
      clearTimeout(state.pollTimer);
      state.pollTimer = null;
    }
  }

  function schedulePoll(runId) {
    stopPolling();
    const generation = state.pollGeneration;
    state.pollTimer = setTimeout(() => pollRun(runId, generation), POLL_INTERVAL_MS);
  }

  function handleStaleRunId(runId) {
    stopPolling();
    saveActiveRunId(null);
    els.runIdLabel.hidden = true;
    els.runBtn.disabled = false;
    els.runBtn.textContent = "Run Task";
    showError(
      `Previous run '${runId}' was not found on the server and its stale reference has been cleared.`
    );
  }

  async function pollRun(runId, generation) {
    if (state.pollInFlight) return;
    if (generation !== state.pollGeneration || state.activeRunId !== runId) return;

    state.pollInFlight = true;
    try {
      const useStepEndpoint = state.executionMode === "serverless";
      const run = await apiFetch(
        useStepEndpoint
          ? `/api/v1/agent/runs/${encodeURIComponent(runId)}/step`
          : `/api/v1/agent/runs/${encodeURIComponent(runId)}`,
        useStepEndpoint ? { method: "POST" } : {}
      );
      if (generation !== state.pollGeneration || state.activeRunId !== runId) {
        return;
      }
      renderRun(run);
      if (ACTIVE_STATES.has(run.status)) {
        state.pollTimer = setTimeout(() => pollRun(runId, generation), POLL_INTERVAL_MS);
      } else {
        stopPolling();
        await Promise.all([loadWorkspaceFiles(), loadRecentRuns()]);
        if (state.selectedFilePath) {
          await loadFilePreview(state.selectedFilePath);
        }
      }
    } catch (err) {
      if (err.code === "RUN_NOT_FOUND" || err.status === 404) {
        handleStaleRunId(runId);
        await loadRecentRuns();
      } else {
        stopPolling();
        showError(`Failed to refresh run status: ${err.message}`);
        els.runBtn.disabled = false;
        els.runBtn.textContent = "Run Task";
      }
    } finally {
      state.pollInFlight = false;
    }
  }

  async function selectRun(runId) {
    if (!runId) return;
    clearError();
    stopPolling();
    saveActiveRunId(runId);
    try {
      const run = await apiFetch(`/api/v1/agent/runs/${encodeURIComponent(runId)}`);
      renderRun(run);
      await loadRecentRuns();
      if (ACTIVE_STATES.has(run.status)) {
        schedulePoll(runId);
      }
    } catch (err) {
      if (err.code === "RUN_NOT_FOUND" || err.status === 404) {
        handleStaleRunId(runId);
        await loadRecentRuns();
      } else {
        showError(`Unable to load run '${runId}': ${err.message}`);
      }
    }
  }

  async function restoreSessionOnLoad(preloadedRuns = null) {
    const runs = preloadedRuns ?? (await loadRecentRuns());
    const storedId = loadStoredRunId();
    if (storedId) {
      await selectRun(storedId);
      return;
    }
    if (runs.length > 0) {
      await selectRun(runs[0].run_id);
    }
  }

  async function submitTask(event) {
    event.preventDefault();
    clearError();
    const objective = els.objectiveInput.value.trim();
    if (!objective) {
      showError("Please enter a natural-language engineering objective.");
      els.objectiveInput.focus();
      return;
    }

    stopPolling();
    els.runBtn.disabled = true;
    els.runBtn.textContent = "Starting...";

    try {
      const run = await apiFetch("/api/v1/agent/runs", {
        method: "POST",
        body: JSON.stringify({ objective }),
      });
      saveActiveRunId(run.run_id);
      renderRun(run);
      await loadRecentRuns();
      if (ACTIVE_STATES.has(run.status)) {
        schedulePoll(run.run_id);
      }
    } catch (err) {
      showError(err.message);
      els.runBtn.disabled = false;
      els.runBtn.textContent = "Run Task";
    }
  }

  async function handleApprovalDecision(decision) {
    if (!state.activeRunId) return;
    const approvalId = els.approvalIdValue.textContent.trim();
    if (!approvalId) return;

    clearError();
    state.submittingApproval = true;
    els.approveBtn.disabled = true;
    els.rejectBtn.disabled = true;

    try {
      const reason = els.approvalReasonInput.value.trim() || null;
      const run = await apiFetch(
        `/api/v1/agent/runs/${encodeURIComponent(state.activeRunId)}/approval`,
        {
          method: "POST",
          body: JSON.stringify({
            approval_id: approvalId,
            decision,
            reason,
          }),
        }
      );
      state.submittingApproval = false;
      renderRun(run);
      await loadRecentRuns();
      if (ACTIVE_STATES.has(run.status)) {
        schedulePoll(state.activeRunId);
      } else {
        await loadWorkspaceFiles();
      }
    } catch (err) {
      state.submittingApproval = false;
      els.approveBtn.disabled = false;
      els.rejectBtn.disabled = false;
      showError(err.message);
    }
  }

  document.querySelectorAll(".preset-chip").forEach((btn) => {
    btn.addEventListener("click", () => {
      els.objectiveInput.value = btn.getAttribute("data-objective") || "";
      els.objectiveInput.focus();
    });
  });

  async function applyWorkspace(event) {
    if (event) event.preventDefault();
    if (state.switchingWorkspace) return;
    clearWorkspaceFeedback();
    clearError();

    const candidate = (els.workspaceInput?.value || "").trim();
    if (!candidate) {
      showWorkspaceFeedback("Please enter an absolute workspace directory path.", "error");
      if (els.workspaceInput) els.workspaceInput.focus();
      return;
    }

    state.switchingWorkspace = true;
    if (els.applyWorkspaceBtn) {
      els.applyWorkspaceBtn.disabled = true;
      els.applyWorkspaceBtn.textContent = "Applying...";
    }

    try {
      const result = await apiFetch("/api/v1/workspace", {
        method: "PUT",
        body: JSON.stringify({ workspace_root: candidate }),
      });

      state.currentWorkspaceRoot = result.workspace_root;
      els.workspacePath.textContent = result.workspace_root;
      if (els.workspaceInput) {
        els.workspaceInput.value = result.workspace_root;
      }

      state.selectedFilePath = null;
      els.previewFilePath.textContent = "None selected";
      els.filePreviewContent.textContent = "Select a workspace file to inspect its contents.";

      if (
        state.activeRunId &&
        state.activeRunWorkspace &&
        state.activeRunWorkspace !== result.workspace_root
      ) {
        stopPolling();
        resetRunDisplay();
      }

      await Promise.all([loadSystemStatus(), loadWorkspaceFiles(), loadRecentRuns()]);
      showWorkspaceFeedback(
        result.message || `Workspace switched to ${result.workspace_root}`,
        "success"
      );
    } catch (err) {
      showWorkspaceFeedback(err.message || "Failed to update workspace.", "error");
    } finally {
      state.switchingWorkspace = false;
      if (els.applyWorkspaceBtn) {
        els.applyWorkspaceBtn.disabled = false;
        els.applyWorkspaceBtn.textContent = "Apply Workspace";
      }
    }
  }

  async function cancelActiveRun() {
    if (!state.activeRunId) return;
    clearError();
    if (els.cancelRunBtn) els.cancelRunBtn.disabled = true;
    try {
      const run = await apiFetch(
        `/api/v1/agent/runs/${encodeURIComponent(state.activeRunId)}/cancel`,
        { method: "POST" }
      );
      stopPolling();
      renderRun(run);
      await loadRecentRuns();
    } catch (err) {
      showError(`Failed to cancel run: ${err.message}`);
    } finally {
      if (els.cancelRunBtn) {
        const canCancel =
          state.activeRunId &&
          (ACTIVE_STATES.has(els.metricState?.textContent?.replace(" ", "_") || "") ||
            els.metricState?.textContent === "awaiting approval");
        els.cancelRunBtn.disabled = !canCancel;
      }
    }
  }

  if (els.cancelRunBtn) {
    els.cancelRunBtn.addEventListener("click", cancelActiveRun);
  }
  if (els.authTokenBar) {
    els.authTokenBar.addEventListener("submit", async (event) => {
      event.preventDefault();
      clearError();
      const entered = (els.apiTokenInput?.value || "").trim();
      if (!entered) {
        showError("Enter the configured DEVPILOT_API_AUTH_TOKEN value to unlock API requests.");
        return;
      }
      setStoredApiToken(entered);
      if (els.apiTokenInput) els.apiTokenInput.value = "";
      await Promise.all([loadSystemStatus(), loadWorkspaceFiles(), restoreSessionOnLoad()]);
    });
  }
  if (els.clearTokenBtn) {
    els.clearTokenBtn.addEventListener("click", async () => {
      setStoredApiToken("");
      if (els.apiTokenInput) els.apiTokenInput.value = "";
      stopPolling();
      clearChildren(els.workspaceFilesList);
      clearChildren(els.recentRunsList);
      await loadSystemStatus();
    });
  }
  els.taskForm.addEventListener("submit", submitTask);
  if (els.workspaceForm) {
    els.workspaceForm.addEventListener("submit", applyWorkspace);
  }
  els.objectiveInput.addEventListener("keydown", (event) => {
    if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
      submitTask(event);
    }
  });
  els.refreshWorkspaceBtn.addEventListener("click", () => {
    loadSystemStatus();
    if (!state.authRequired || getStoredApiToken().trim()) {
      loadWorkspaceFiles();
      loadRecentRuns();
    }
  });
  els.approveBtn.addEventListener("click", () => handleApprovalDecision("approve"));
  els.rejectBtn.addEventListener("click", () => handleApprovalDecision("reject"));

  (async () => {
    await loadSystemStatus();
    if (state.authRequired && !getStoredApiToken().trim()) {
      return;
    }
    const recentRuns = await loadRecentRuns();
    await Promise.all([loadWorkspaceFiles(), restoreSessionOnLoad(recentRuns)]);
  })();
})();
