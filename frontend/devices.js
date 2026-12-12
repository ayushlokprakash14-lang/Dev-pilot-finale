(() => {
  const REFRESH_INTERVAL_MS = 15000;

  const els = {
    count: document.getElementById("devices-count"),
    list: document.getElementById("devices-list"),
    empty: document.getElementById("devices-empty"),
    codeBox: document.getElementById("pairing-code-box"),
    codeValue: document.getElementById("pairing-code-value"),
    pairBtn: document.getElementById("pair-device-btn"),
    refreshBtn: document.getElementById("refresh-devices-btn"),
  };

  if (!els.list) return;

  function apiToken() {
    try {
      return window.sessionStorage.getItem("devpilot_api_token") || "";
    } catch {
      return "";
    }
  }

  function clear(node) {
    while (node.firstChild) node.removeChild(node.firstChild);
  }

  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }

  async function callApi(path, options = {}) {
    const token = apiToken().trim();
    const response = await fetch(path, {
      headers: {
        "Content-Type": "application/json",
        ...(token ? { "X-DevPilot-Token": token } : {}),
      },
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
      const message = data?.error?.message || response.statusText || "Request failed.";
      throw new Error(message);
    }
    return data;
  }

  function formatWhen(isoString) {
    if (!isoString) return "Never seen";
    const parsed = new Date(isoString);
    return Number.isNaN(parsed.getTime())
      ? `Last seen ${isoString}`
      : `Last seen ${parsed.toLocaleTimeString()}`;
  }

  function render(devices) {
    clear(els.list);
    const items = Array.isArray(devices) ? devices : [];
    if (els.count) els.count.textContent = String(items.length);
    if (els.empty) els.empty.hidden = items.length > 0;

    items.forEach((device) => {
      const row = el("li", "file-row");
      const state = device.revoked ? "revoked" : device.online ? "online" : "offline";
      const badge = device.revoked
        ? "badge badge-error"
        : device.online
          ? "badge badge-success"
          : "badge badge-neutral";
      row.appendChild(el("span", "", `${device.name} (${device.platform})`));
      row.appendChild(el("span", badge, state));
      row.appendChild(el("span", "mono-muted", formatWhen(device.last_seen)));
      if (!device.revoked) {
        const revoke = el("button", "btn btn-danger btn-sm", "Revoke");
        revoke.type = "button";
        revoke.addEventListener("click", () => revokeDevice(device.id, revoke));
        row.appendChild(revoke);
      }
      els.list.appendChild(row);
    });
  }

  async function loadDevices() {
    try {
      const result = await callApi("/api/v1/local-agent/devices");
      render(result.devices);
    } catch {
      // The panel stays quiet until the API is unlocked or reachable.
    }
  }

  async function pairDevice() {
    if (els.pairBtn) els.pairBtn.disabled = true;
    try {
      const result = await callApi("/api/v1/local-agent/pairing-codes", { method: "POST" });
      if (els.codeValue) els.codeValue.textContent = result.code;
      if (els.codeBox) els.codeBox.hidden = false;
      await loadDevices();
    } catch (error) {
      if (els.codeBox) {
        els.codeBox.hidden = false;
        if (els.codeValue) els.codeValue.textContent = "------";
      }
      window.alert(`Failed to create a pairing code: ${error.message}`);
    } finally {
      if (els.pairBtn) els.pairBtn.disabled = false;
    }
  }

  async function revokeDevice(deviceId, button) {
    if (button) button.disabled = true;
    try {
      await callApi(
        `/api/v1/local-agent/devices/${encodeURIComponent(deviceId)}/revoke`,
        { method: "POST" }
      );
      await loadDevices();
    } catch (error) {
      if (button) button.disabled = false;
      window.alert(`Failed to revoke device: ${error.message}`);
    }
  }

  if (els.pairBtn) els.pairBtn.addEventListener("click", pairDevice);
  if (els.refreshBtn) els.refreshBtn.addEventListener("click", loadDevices);

  loadDevices();
  window.setInterval(loadDevices, REFRESH_INTERVAL_MS);
})();
