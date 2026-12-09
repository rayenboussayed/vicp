/* Library: every production on disk under one folder, from
   /api/editors/library/productions. Status filter and recency sort run here,
   over the entries the endpoint already returns most-recent-first, and each
   row can be opened, renamed in place or deleted after a second click.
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
  let renaming = ""; // path of the row whose name is being edited
  let confirming = ""; // path of the row whose delete is armed

  function setStatus(message, tone = "") {
    if (!statusEl) return;
    statusEl.textContent = message;
    statusEl.dataset.tone = tone;
  }

  function errorText(error) {
    return error instanceof Error ? error.message : String(error);
  }

  /* The folder name of an entry: the rename and delete endpoints take it, and
     it can differ from the display name read out of project.json. */
  function entryName(entry) {
    const parts = String(entry.path || "").split(/[\\/]/).filter(Boolean);
    return parts.length ? parts[parts.length - 1] : String(entry.project || "");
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

  async function requestJson(url, options) {
    const response = await fetch(url, options);
    const data = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(data.detail || `HTTP ${response.status}`);
    return data;
  }

  function actionButton(label, tone, onClick, ariaLabel) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = `btn btn-xs ${tone}`.trim();
    button.textContent = label;
    if (ariaLabel) button.setAttribute("aria-label", ariaLabel);
    button.addEventListener("click", onClick);
    return button;
  }

  async function openProject(entry) {
    const name = entryName(entry);
    try {
      const data = await requestJson(
        `/api/editors/library/open?root=${encodeURIComponent(root)}&name=${encodeURIComponent(name)}`,
      );
      const tab = window.open(data.url, "_blank");
      if (tab) tab.opener = null;
      else window.location.assign(data.url);
      setStatus(`Opening ${name}.`, "success");
    } catch (error) {
      setStatus(`Could not open ${name} (${errorText(error)}).`, "error");
    }
  }

  async function renameProject(entry, input) {
    const oldName = entryName(entry);
    const newName = (input?.value || "").trim();
    if (!newName || newName === oldName) {
      renaming = "";
      renderRows();
      return;
    }
    try {
      const data = await requestJson("/api/editors/library/rename", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ root, old_name: oldName, new_name: newName }),
      });
      renaming = "";
      if (await load()) setStatus(`Renamed ${oldName} to ${data.name}.`, "success");
    } catch (error) {
      setStatus(`Could not rename ${oldName} (${errorText(error)}).`, "error");
    }
  }

  async function deleteProject(entry) {
    const name = entryName(entry);
    if (confirming !== entry.path) {
      confirming = entry.path;
      renderRows();
      setStatus(`Click Confirm delete to remove ${name}.`, "warning");
      return;
    }
    try {
      await requestJson("/api/editors/library/delete", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ root, name, confirm: true }),
      });
      confirming = "";
      if (await load()) setStatus(`Deleted ${name}.`, "success");
    } catch (error) {
      setStatus(`Could not delete ${name} (${errorText(error)}).`, "error");
    }
  }

  function nameCell(entry) {
    const cell = document.createElement("th");
    cell.scope = "row";
    cell.className = "font-medium";
    const folder = entryName(entry);
    if (renaming !== entry.path) {
      cell.textContent = entry.project || "(untitled)";
      return cell;
    }
    const input = document.createElement("input");
    input.className = "input input-xs input-bordered w-40";
    input.value = folder;
    input.setAttribute("aria-label", `New name for ${folder}`);
    input.addEventListener("keydown", (event) => {
      if (event.key === "Enter") {
        event.preventDefault();
        void renameProject(entry, input);
      } else if (event.key === "Escape") {
        renaming = "";
        renderRows();
      }
    });
    cell.append(
      input,
      actionButton("Save", "btn-primary", () => void renameProject(entry, input), `Save the new name for ${folder}`),
      actionButton(
        "Cancel",
        "btn-ghost",
        () => {
          renaming = "";
          renderRows();
        },
        `Cancel renaming ${folder}`,
      ),
    );
    queueMicrotask(() => {
      input.focus();
      input.select();
    });
    return cell;
  }

  function actionsCell(entry) {
    const folder = entryName(entry);
    const armed = confirming === entry.path;
    const cell = document.createElement("td");
    cell.className = "text-right whitespace-nowrap space-x-1";
    cell.append(
      actionButton("Open", "btn-ghost", () => void openProject(entry), `Open ${folder} in the editor`),
      actionButton(
        "Rename",
        "btn-ghost",
        () => {
          renaming = entry.path;
          renderRows();
        },
        `Rename ${folder}`,
      ),
      actionButton(
        armed ? "Confirm delete" : "Delete",
        armed ? "btn-error" : "btn-ghost",
        () => void deleteProject(entry),
        armed ? `Confirm deleting ${folder}` : `Delete ${folder}`,
      ),
    );
    return cell;
  }

  function renderRows() {
    if (!rows) return;
    const visible = visibleEntries();
    rows.replaceChildren(
      ...visible.map((entry) => {
        const row = document.createElement("tr");
        row.dataset.status = String(entry.status || "");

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

        row.append(nameCell(entry), status, updated, size, path, actionsCell(entry));
        return row;
      }),
    );
    if (empty) empty.hidden = visible.length > 0;
  }

  async function load() {
    if (!root) {
      setStatus("Enter a productions folder first.", "warning");
      return false;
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
      return true;
    } catch (error) {
      entries = [];
      renderStatusOptions();
      renderRows();
      setStatus(`Could not scan the library (${errorText(error)}).`, "error");
      return false;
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
