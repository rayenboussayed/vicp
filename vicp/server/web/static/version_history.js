/* Version history panel for the Screening editor page.
   Vanilla JS, no build step: lists /api/editors/versions/list, restores a version
   through /versions/restore, diffs it against the current files through
   /versions/diff and 3-way merges JSON through /versions/merge. */
(() => {
  const panel = document.getElementById("version-history");
  if (!panel) return;

  const api = panel.dataset.apiBase || "/api/editors";
  const rootInput = document.getElementById("versions-root");
  const currentInput = document.getElementById("versions-current-files");
  const list = document.getElementById("versions-list");
  const empty = document.getElementById("versions-empty");
  const statusEl = document.getElementById("versions-status");
  const refreshBtn = document.getElementById("versions-refresh");
  const listSummary = document.getElementById("version-list-summary");
  const diffBody = document.getElementById("version-diff-body");
  const diffRegion = document.getElementById("version-diff");
  const mergeBase = document.getElementById("merge-base");
  const mergeOurs = document.getElementById("merge-ours");
  const mergeTheirs = document.getElementById("merge-theirs");
  const mergeRun = document.getElementById("merge-run");

  let versions = [];
  let statusTimer = 0;
  let inFlight = 0;

  function status(message) {
    if (!statusEl) return;
    statusEl.textContent = message;
    window.clearTimeout(statusTimer);
    statusTimer = window.setTimeout(() => {
      statusEl.textContent = "";
    }, 5000);
  }

  function setBusy(busy) {
    inFlight = Math.max(0, inFlight + (busy ? 1 : -1));
    const active = inFlight > 0;
    panel.setAttribute("aria-busy", String(active));
    for (const button of panel.querySelectorAll("button")) button.disabled = active;
  }

  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  function root() {
    return (rootInput?.value || "").trim() || "/tmp/vicp-versions";
  }

  function fileList(version) {
    return Array.isArray(version.files) ? version.files.map(String) : [];
  }

  function formatTime(timestamp) {
    const seconds = Number(timestamp);
    if (!Number.isFinite(seconds) || seconds <= 0) return "no timestamp";
    return new Date(seconds * 1000).toLocaleString();
  }

  async function requestJSON(url, options) {
    const response = await fetch(url, options);
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    return response.json();
  }

  function actionButton(label, aria, handler) {
    const button = el("button", "btn btn-xs", label);
    button.type = "button";
    button.setAttribute("aria-label", aria);
    button.addEventListener("click", () => void handler());
    return button;
  }

  function versionRow(version) {
    const id = String(version.version || "");
    const item = el("li", "rounded border border-base-300 p-2 space-y-1");
    item.dataset.versionId = id;

    const head = el("div", "flex items-center gap-2 flex-wrap");
    head.append(el("span", "font-semibold text-sm", id || "(unnamed)"));
    const time = el("time", "text-xs opacity-70", formatTime(version.timestamp));
    const stamp = Number(version.timestamp);
    if (Number.isFinite(stamp) && stamp > 0) time.dateTime = new Date(stamp * 1000).toISOString();
    head.append(time);
    const files = fileList(version);
    head.append(el("span", "badge badge-ghost badge-sm", `${files.length} file${files.length === 1 ? "" : "s"}`));
    if (version.summary) head.append(el("span", "text-xs opacity-70", String(version.summary)));
    item.append(head);

    const actions = el("div", "flex gap-2 flex-wrap pt-1");
    actions.append(
      actionButton("Restore", `Restore version ${id}`, () => restore(id)),
      actionButton("Compare with current", `Compare version ${id} with current`, () => compare(id)),
      actionButton("Merge", `Merge version ${id}`, () => merge(id)),
    );
    item.append(actions);
    return item;
  }

  function renderList(data) {
    versions = Array.isArray(data.versions) ? data.versions : [];
    if (list) list.replaceChildren(...versions.map(versionRow));
    if (empty) empty.hidden = versions.length > 0;
    if (listSummary) {
      const count = Number(data.count) || versions.length;
      listSummary.textContent = versions.length
        ? `${count} version${count === 1 ? "" : "s"} · newest ${versions[0].version}`
        : "0 versions stored";
    }
  }

  async function load() {
    setBusy(true);
    try {
      const query = new URLSearchParams({ root: root() });
      renderList(await requestJSON(`${api}/versions/list?${query}`));
    } catch (error) {
      status(`Could not load versions (${error}).`);
    } finally {
      setBusy(false);
    }
  }

  function currentFiles() {
    const typed = (currentInput?.value || "")
      .split(/[\n,]+/)
      .map((name) => name.trim())
      .filter(Boolean);
    if (typed.length) return typed;
    return versions.length ? fileList(versions[0]) : [];
  }

  function diffGroup(title, names, tone) {
    const group = el("div", "space-y-1");
    group.append(el("h4", `text-xs font-semibold ${tone}`, `${title} (${names.length})`));
    const items = el("ul", "list-disc list-inside text-xs font-mono");
    for (const name of names) items.append(el("li", "", String(name)));
    group.append(items);
    return group;
  }

  function renderDiff(data, heading) {
    if (!diffBody) return;
    const body = el("div", "space-y-2");
    body.append(el("h3", "text-sm font-semibold", heading));
    body.append(el("p", "text-xs opacity-70", String(data.summary || "")));
    const groups = [
      ["Added", data.added, "text-success"],
      ["Removed", data.removed, "text-error"],
      ["Changed", data.changed, "text-warning"],
      ["Unchanged", data.unchanged, "opacity-70"],
    ];
    const shown = groups.filter(([, names]) => Array.isArray(names) && names.length);
    if (!shown.length) body.append(el("p", "text-xs opacity-60", "No file name differences."));
    for (const [title, names, tone] of shown) body.append(diffGroup(title, names, tone));
    diffBody.replaceChildren(body);
    diffRegion?.focus();
  }

  function renderMerge(data, heading) {
    if (!diffBody) return;
    const body = el("div", "space-y-2");
    body.append(el("h3", "text-sm font-semibold", heading));
    const conflicts = Array.isArray(data.conflicts) ? data.conflicts : [];
    if (conflicts.length) {
      const box = el("div", "alert alert-error text-xs");
      box.setAttribute("role", "alert");
      const inner = el("div", "space-y-1");
      inner.append(el("h4", "font-semibold", `Conflicts (${conflicts.length}) · ours kept`));
      const items = el("ul", "list-disc list-inside font-mono");
      for (const conflict of conflicts) items.append(el("li", "", String(conflict)));
      inner.append(items);
      box.append(inner);
      body.append(box);
    } else {
      body.append(el("p", "text-xs text-success", "Merged with no conflicts."));
    }
    body.append(el("pre", "text-xs bg-base-200 p-2 rounded max-h-48 overflow-auto", JSON.stringify(data.merged, null, 2)));
    diffBody.replaceChildren(body);
    diffRegion?.focus();
  }

  function renderRestore(versionId, restored) {
    if (!diffBody) return;
    const body = el("div", "space-y-2");
    body.append(el("h3", "text-sm font-semibold", "Restore result"));
    body.append(el("p", "text-xs", `Restored ${versionId} as ${String(restored.version || "a new version")}.`));
    const files = fileList(restored);
    body.append(
      el("p", "text-xs opacity-70", `${files.length} file${files.length === 1 ? "" : "s"}: ${files.join(", ") || "none"}`),
    );
    diffBody.replaceChildren(body);
    diffRegion?.focus();
  }

  async function restore(versionId) {
    setBusy(true);
    try {
      const data = await requestJSON(`${api}/versions/restore`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ version_id: versionId, root: root() }),
      });
      renderRestore(versionId, data.version || {});
      status(`Restored ${versionId}.`);
      await load();
    } catch (error) {
      status(`Could not restore ${versionId} (${error}).`);
    } finally {
      setBusy(false);
    }
  }

  async function compare(versionId) {
    const version = versions.find((item) => String(item.version) === versionId);
    if (!version) return;
    setBusy(true);
    try {
      const data = await requestJSON(`${api}/versions/diff`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ old_files: fileList(version), new_files: currentFiles() }),
      });
      renderDiff(data, `Diff · ${versionId} → current`);
    } catch (error) {
      status(`Could not diff ${versionId} (${error}).`);
    } finally {
      setBusy(false);
    }
  }

  function readJSON(field, name) {
    const raw = (field?.value || "").trim();
    if (!raw) return {};
    try {
      return JSON.parse(raw);
    } catch (error) {
      throw new Error(`${name} is not valid JSON (${error.message})`);
    }
  }

  function seedMerge(version) {
    if (mergeTheirs) mergeTheirs.value = JSON.stringify(version, null, 2);
    if (mergeOurs && !mergeOurs.value.trim().replace(/^\{\s*\}$/, "")) {
      mergeOurs.value = JSON.stringify(versions[0] || {}, null, 2);
    }
  }

  async function runMerge(heading) {
    let base;
    let ours;
    let theirs;
    try {
      base = readJSON(mergeBase, "Base");
      ours = readJSON(mergeOurs, "Ours");
      theirs = readJSON(mergeTheirs, "Theirs");
    } catch (error) {
      status(String(error.message || error));
      return;
    }
    setBusy(true);
    try {
      const data = await requestJSON(`${api}/versions/merge`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ base, ours, theirs }),
      });
      renderMerge(data, heading);
      const conflicts = Array.isArray(data.conflicts) ? data.conflicts.length : 0;
      status(`${heading}: ${conflicts} conflict${conflicts === 1 ? "" : "s"}.`);
    } catch (error) {
      status(`Could not merge (${error}).`);
    } finally {
      setBusy(false);
    }
  }

  async function merge(versionId) {
    const version = versions.find((item) => String(item.version) === versionId);
    if (!version) return;
    seedMerge(version);
    await runMerge(`Merge · ${versionId}`);
  }

  refreshBtn?.addEventListener("click", () => void load());
  rootInput?.addEventListener("change", () => void load());
  mergeRun?.addEventListener("click", () => void runMerge("Merge"));

  void load();
})();
