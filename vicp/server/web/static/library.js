/* Library: every production on disk under one folder, from
   /api/editors/library/productions. Status filter and recency sort run here,
   over the entries the endpoint already returns most-recent-first.
   Vanilla JS, no build step. */
(() => {
  "use strict";

  const form = document.getElementById("library-form");
  if (!form) return;

  const rootInput = document.getElementById("library-root");
  const recent = document.getElementById("library-recent");
  const statusFilter = document.getElementById("library-status-filter");
  const sortSelect = document.getElementById("library-sort");
  const refreshBtn = document.getElementById("library-refresh");
  const statusEl = document.getElementById("library-status");
  const rows = document.getElementById("library-rows");
  const empty = document.getElementById("library-empty");
  const tableWrap = document.getElementById("library-table-wrap");
  const STORAGE_KEY = "vicp_library_roots";

  let root = "";
  let entries = [];

  function setStatus(message, tone = "") {
    if (!statusEl) return;
    statusEl.textContent = message;
    statusEl.dataset.tone = tone;
  }

  function readRecent() {
    try {
      const raw = JSON.parse(localStorage.getItem(STORAGE_KEY) || "[]");
      return Array.isArray(raw) ? raw.filter((item) => typeof item === "string" && item) : [];
    } catch {
      return [];
    }
  }

  function remember(value) {
    try {
      const items = readRecent().filter((item) => item !== value);
      items.unshift(value);
      localStorage.setItem(STORAGE_KEY, JSON.stringify(items.slice(0, 8)));
    } catch {
      /* storage can be full or disabled; the page still works */
    }
    renderRecent();
  }

  function renderRecent() {
    if (!recent) return;
    recent.replaceChildren();
    for (const item of readRecent()) {
      const option = document.createElement("option");
      option.value = item;
      recent.append(option);
    }
  }

  function formatSize(bytes) {
    const value = Number(bytes);
    if (!Number.isFinite(value) || value <= 0) return "0 B";
    const units = ["B", "KiB", "MiB", "GiB", "TiB"];
    let size = value;
    let unit = 0;
    while (size >= 1024 && unit < units.length - 1) {
      size /= 1024;
      unit += 1;
    }
    return `${unit === 0 ? size.toFixed(0) : size.toFixed(1)} ${units[unit]}`;
  }

  function formatUpdated(seconds) {
    const value = Number(seconds);
    if (!Number.isFinite(value) || value <= 0) return "unknown";
    return new Date(value * 1000).toLocaleString();
  }

  function statusBadge(status) {
    const key = String(status || "").toLowerCase();
    const badge = document.createElement("span");
    let tone = "badge-neutral";
    if (["done", "completed", "ready", "published"].includes(key)) tone = "badge-success";
    else if (["running", "active", "rendering"].includes(key)) tone = "badge-warning";
    else if (["failed", "error"].includes(key)) tone = "badge-error";
    badge.className = `badge badge-sm ${tone}`;
    badge.textContent = status || "unknown";
    return badge;
  }

  function renderStatusOptions() {
    if (!statusFilter) return;
    const current = statusFilter.value;
    const statuses = [...new Set(entries.map((entry) => entry.status).filter(Boolean))].sort();
    statusFilter.replaceChildren(new Option("All statuses", ""));
    for (const status of statuses) statusFilter.append(new Option(status, status));
    statusFilter.value = statuses.includes(current) ? current : "";
  }

  function visibleEntries() {
    const status = statusFilter?.value || "";
    const filtered = status ? entries.filter((entry) => entry.status === status) : entries.slice();
    const order = sortSelect?.value || "recent";
    filtered.sort((a, b) => {
      const delta = (Number(a.updated_at) || 0) - (Number(b.updated_at) || 0);
      return order === "oldest" ? delta : -delta;
    });
    return filtered;
  }

  function renderRows() {
    if (!rows) return;
    const visible = visibleEntries();
    rows.replaceChildren(
      ...visible.map((entry) => {
        const row = document.createElement("tr");
        row.dataset.status = String(entry.status || "");

        const name = document.createElement("th");
        name.scope = "row";
        name.className = "font-medium";
        name.textContent = entry.project || "(untitled)";

        const status = document.createElement("td");
        status.append(statusBadge(entry.status));

        const updated = document.createElement("td");
        updated.textContent = formatUpdated(entry.updated_at);

        const size = document.createElement("td");
        size.className = "text-right";
        size.textContent = formatSize(entry.size_bytes);

        const path = document.createElement("td");
        const code = document.createElement("code");
        code.className = "text-xs opacity-70";
        code.textContent = entry.path || "";
        path.append(code);

        row.append(name, status, updated, size, path);
        return row;
      }),
    );
    if (empty) empty.hidden = visible.length > 0;
  }

  async function load() {
    if (!root) {
      setStatus("Enter a productions folder first.", "warning");
      return;
    }
    if (tableWrap) tableWrap.setAttribute("aria-busy", "true");
    try {
      const response = await fetch(`/api/editors/library/productions?root=${encodeURIComponent(root)}`);
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const data = await response.json();
      entries = Array.isArray(data.entries) ? data.entries : [];
      renderStatusOptions();
      renderRows();
      setStatus(`Listed ${entries.length} production${entries.length === 1 ? "" : "s"} in ${data.root}.`, "success");
    } catch (error) {
      entries = [];
      renderStatusOptions();
      renderRows();
      setStatus(`Could not scan the library (${error instanceof Error ? error.message : error}).`, "error");
    } finally {
      if (tableWrap) tableWrap.removeAttribute("aria-busy");
    }
  }

  form.addEventListener("submit", (event) => {
    event.preventDefault();
    root = (rootInput?.value || "").trim();
    if (root) remember(root);
    void load();
  });

  refreshBtn?.addEventListener("click", () => void load());
  statusFilter?.addEventListener("change", renderRows);
  sortSelect?.addEventListener("change", renderRows);

  renderRecent();
  const [last] = readRecent();
  if (last) {
    if (rootInput) rootInput.value = last;
    root = last;
    void load();
  }
})();
