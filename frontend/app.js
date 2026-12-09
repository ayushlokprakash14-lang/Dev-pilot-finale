(() => {
  const POLL_INTERVAL_MS = 350;
  const ACTIVE_STATES = new Set(["pending", "planning", "executing", "verifying"]);

  const state = {
    activeRunId: null,
    pollTimer: null,
    selectedFilePath: null,
    submittingApproval: false,
    maxAgentSteps: null,
  };

  const els = {
    healthStatus: document.getElementById("health-status"),
    geminiStatus: document.getElementById("gemini-status"),
    approvalPolicyStatus: document.getElementById("approval-policy-status"),
    limitsStatus: document.getElementById("limits-status"),
    workspacePath: document.getElementById("workspace-path"),
    refreshWorkspaceBtn: document.getElementById("refresh-workspace-btn"),
    taskForm: document.getElementById("task-form"),
    objectiveInput: document.getElementById("objective-input"),
    runBtn: document.getElementById("run-btn"),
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
    metricVerified: document.getElementById("metric-verified"),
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
    modifiedCountBadge: document.getElementById("modified-count-badge"),
    modifiedEmpty: document.getElementById("modified-empty"),
    modifiedFilesList: document.getElementById("modified-files-list"),
    workspaceCountBadge: document.getElementById("workspace-count-badge"),
    workspaceFilesList: document.getElementById("workspace-files-list"),
    previewFilePath: document.getElementById("preview-file-path"),
    filePreviewContent: document.getElementById("file-preview-content"),
  };

  function showError(message) {
    els.errorBanner.textContent = message;
    els.errorBanner.hidden = false;
  }

  function clearError() {
    els.errorBanner.textContent = "";
    els.errorBanner.hidden = true;
  }

  async function apiFetch(url, options = {}) {
    const response = await fetch(url, {
      headers: { "Content-Type": "application/json", ...(options.headers || {}) },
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
      throw new Error(`${errCode}: ${errMsg}${requestId}`);
    }
    return data;
  }

  function statusBadgeClass(status) {
    switch (status) {
      case "completed":
      case "passed":
      case "succeeded":
      case "approved":
        return "badge badge-success";
      case "awaiting_approval":
      case "retrying":
        return "badge badge-warning";
      case "failed":
      case "error":
      case "rejected":
        return "badge badge-error";
      case "planning":
      case "executing":
      case "verifying":
      case "pending":
      case "started":
      case "in_progress":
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

    els.planSummary.textContent = plan.summary;
    const steps = Array.isArray(plan.steps) ? plan.steps : [];
    els.planBadge.className = "badge badge-info";
    els.planBadge.textContent = `${steps.length} step${steps.length === 1 ? "" : "s"}`;

    const toolActionsExecuted = (run.execution_log || []).filter((e) =>
      e.action.startsWith("tool:")
    ).length;

    steps.forEach((stepText, index) => {
      let stepStatus = "pending";
      if (run.status === "completed") {
        stepStatus = "completed";
      } else if (run.status === "failed") {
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
          entry.status === "error" || entry.status === "failed" ? "alert alert-error" : "muted-text",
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
        run.status === "failed"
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

    if (run.run_id) {
      els.runIdLabel.hidden = false;
      els.runIdLabel.textContent = `Run: ${run.run_id}`;
    }

    els.runStatusBadge.className = statusBadgeClass(run.status);
    els.runStatusBadge.textContent = run.status.replace("_", " ").toUpperCase();
    els.metricState.textContent = run.status.replace("_", " ");
    els.metricSteps.textContent = state.maxAgentSteps
      ? `${run.steps_executed} / ${state.maxAgentSteps}`
      : String(run.steps_executed);
    els.metricRetries.textContent = String(run.retries_used);

    if (run.verified) {
      els.metricVerified.textContent = "Verified on disk";
    } else if (run.status === "failed") {
      els.metricVerified.textContent = "Failed";
    } else if (run.status === "awaiting_approval") {
      els.metricVerified.textContent = "Awaiting approval";
    } else {
      els.metricVerified.textContent = "Pending";
    }

    if (run.status === "failed" && run.error) {
      showError(run.error);
    }

    if (run.final_summary) {
      els.finalSummaryBox.hidden = false;
      els.finalSummaryText.textContent = run.final_summary;
    } else {
      els.finalSummaryBox.hidden = true;
      els.finalSummaryText.textContent = "";
    }

    const isBusy = ACTIVE_STATES.has(run.status);
    els.runBtn.disabled = isBusy;
    els.runBtn.textContent = isBusy ? "Running..." : "Run Task";

    renderApprovalPanel(run);
    renderPlan(run);
    renderExecutionLog(run);
    renderVerification(run);
    renderModifiedFiles(run);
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
        els.geminiStatus.textContent = "API Key Missing";
        els.geminiStatus.className = "status-text status-warn";
      }

      els.approvalPolicyStatus.textContent = info.require_approval_for_risky_ops
        ? "Enabled (HIGH risk gated)"
        : "Disabled";
      state.maxAgentSteps = info.max_agent_steps;
      els.limitsStatus.textContent = `${info.max_agent_steps} steps / ${info.max_retries} retries`;
      els.workspacePath.textContent = info.workspace_root;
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
    if (state.pollTimer !== null) {
      clearTimeout(state.pollTimer);
      state.pollTimer = null;
    }
  }

  async function pollRun(runId) {
    stopPolling();
    try {
      const run = await apiFetch(`/api/v1/agent/runs/${encodeURIComponent(runId)}`);
      renderRun(run);
      if (ACTIVE_STATES.has(run.status)) {
        state.pollTimer = setTimeout(() => pollRun(runId), POLL_INTERVAL_MS);
      } else {
        await loadWorkspaceFiles();
        if (state.selectedFilePath) {
          await loadFilePreview(state.selectedFilePath);
        }
      }
    } catch (err) {
      showError(`Failed to refresh run status: ${err.message}`);
      els.runBtn.disabled = false;
      els.runBtn.textContent = "Run Task";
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
      state.activeRunId = run.run_id;
      renderRun(run);
      if (ACTIVE_STATES.has(run.status)) {
        state.pollTimer = setTimeout(() => pollRun(run.run_id), 150);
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
      if (ACTIVE_STATES.has(run.status)) {
        state.pollTimer = setTimeout(() => pollRun(state.activeRunId), 150);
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

  els.taskForm.addEventListener("submit", submitTask);
  els.objectiveInput.addEventListener("keydown", (event) => {
    if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
      submitTask(event);
    }
  });
  els.refreshWorkspaceBtn.addEventListener("click", () => {
    loadSystemStatus();
    loadWorkspaceFiles();
  });
  els.approveBtn.addEventListener("click", () => handleApprovalDecision("approve"));
  els.rejectBtn.addEventListener("click", () => handleApprovalDecision("reject"));

  loadSystemStatus();
  loadWorkspaceFiles();
})();
