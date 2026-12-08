/* Plugins browser: manifests discovered from /api/editors/plugins/list, and one
   plugin's full manifest plus resolved entry path from /api/editors/plugins/detail.
   Vanilla JS, no build step. Every string from the server goes into the page with
   textContent, so a hostile manifest cannot inject markup. */
(() => {
  "use strict";

  const form = document.getElementById("plugins-form");
  if (!form) return;

  const directoryInput = document.getElementById("plugins-directory");
  const statusEl = document.getElementById("plugins-status");
  const list = document.getElementById("plugins-list");
  const empty = document.getElementById("plugins-empty");
  const drawer = document.getElementById("plugins-detail");
  const drawerTitle = document.getElementById("plugins-detail-title");
  const drawerBody = document.getElementById("plugins-detail-body");
  const drawerClose = document.getElementById("plugins-detail-close");
  const API = "/api/editors/plugins";

  let directory = (directoryInput?.value || "").trim();

  function setStatus(message, tone = "") {
    if (!statusEl) return;
    statusEl.textContent = message;
    statusEl.dataset.tone = tone;
  }

  function element(tag, className = "", text = "") {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text) node.textContent = text;
    return node;
  }

  function asList(value) {
    return Array.isArray(value) ? value.filter((item) => typeof item === "string" && item) : [];
  }

  function asServices(value) {
    if (!Array.isArray(value)) return [];
    return value.filter((item) => item && typeof item === "object" && !Array.isArray(item));
  }

  function chipRow(label, values) {
    if (!values.length) return null;
    const row = element("div", "flex flex-wrap items-center gap-1");
    row.append(element("span", "text-xs uppercase opacity-60 mr-1", label));
    for (const value of values) row.append(element("span", "badge badge-sm badge-outline", value));
    return row;
  }

  function serviceSection(services) {
    if (!services.length) return null;
    const section = element("div", "space-y-1");
    section.append(element("h3", "text-xs uppercase opacity-60", "Services"));
    const items = element("ul", "space-y-1");
    for (const service of services) {
      const pairs = Object.entries(service).map(([key, value]) => `${key}: ${value}`);
      const item = element("li");
      item.append(element("code", "text-xs", pairs.join(" · ") || "(empty service)"));
      items.append(item);
    }
    section.append(items);
    return section;
  }

  function pluginCard(plugin) {
    const name = String(plugin.name || "unnamed plugin");
    const item = element("li", "rounded-lg border border-base-300 bg-base-100 p-3 space-y-2");
    item.dataset.name = name;

    const head = element("div", "flex items-center justify-between gap-2");
    head.append(
      element("h2", "text-sm font-semibold truncate", name),
      element("span", "badge badge-sm badge-secondary", String(plugin.kind || "unknown")),
    );

    const meta = element("p", "text-xs opacity-60", `v${String(plugin.version || "?")}`);
    if (plugin.description) meta.append(element("span", "", ` · ${plugin.description}`));

    item.append(head, meta);
    for (const row of [
      chipRow("Capabilities", asList(plugin.capabilities)),
      chipRow("Workbenches", asList(plugin.workbenches)),
      serviceSection(asServices(plugin.services)),
      chipRow("Connectors", asList(plugin.connectors)),
    ]) {
      if (row) item.append(row);
    }

    const details = element("button", "btn btn-xs btn-ghost", "Details");
    details.type = "button";
    details.setAttribute("aria-label", `Details for ${name}`);
    details.addEventListener("click", () => void openDetail(name));
    item.append(details);
    return item;
  }

  function render(plugins) {
    if (!list) return;
    list.replaceChildren(...plugins.map(pluginCard));
    if (empty) empty.hidden = plugins.length > 0;
  }

  function detailSection(title, values) {
    const section = element("div", "space-y-1");
    section.append(element("h3", "text-xs uppercase opacity-60", title));
    const items = element("ul", "flex flex-wrap gap-1");
    for (const value of values) {
      const item = element("li");
      item.append(element("span", "badge badge-sm badge-ghost", value));
      items.append(item);
    }
    section.append(items);
    return section;
  }

  function renderDetail(plugin, entryPath) {
    if (!drawerBody) return;
    if (drawerTitle) drawerTitle.textContent = String(plugin.name || "Plugin");

    const facts = element("dl", "grid grid-cols-[auto_1fr] gap-x-3 gap-y-1");
    const rows = [
      ["Version", String(plugin.version || "")],
      ["Kind", String(plugin.kind || "")],
      ["Entry", String(plugin.entry || "")],
      ["Entry path", entryPath],
      ["Description", String(plugin.description || "(none)")],
      ["Requires", asList(plugin.requires).join(", ") || "(nothing)"],
    ];
    for (const [term, value] of rows) {
      facts.append(element("dt", "opacity-60", term), element("dd", "break-all", value));
    }

    const blocks = [
      facts,
      detailSection("Capabilities", asList(plugin.capabilities)),
      detailSection("Workbenches", asList(plugin.workbenches)),
      serviceSection(asServices(plugin.services)),
      detailSection("Connectors", asList(plugin.connectors)),
    ].filter(Boolean);
    drawerBody.replaceChildren(...blocks);
  }

  async function load() {
    directory = (directoryInput?.value || "").trim();
    if (!directory) {
      setStatus("Enter a plugins folder first.", "warning");
      return;
    }
    if (list) list.setAttribute("aria-busy", "true");
    try {
      const response = await fetch(`${API}/list?directory=${encodeURIComponent(directory)}`);
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const data = await response.json();
      const plugins = Array.isArray(data.plugins) ? data.plugins : [];
      render(plugins);
      setStatus(`Found ${plugins.length} plugin${plugins.length === 1 ? "" : "s"} in ${directory}.`, "success");
    } catch (error) {
      render([]);
      setStatus(`Could not list plugins (${error instanceof Error ? error.message : error}).`, "error");
    } finally {
      if (list) list.removeAttribute("aria-busy");
    }
  }

  async function openDetail(name) {
    setStatus(`Loading ${name}…`);
    try {
      const query = `directory=${encodeURIComponent(directory)}&name=${encodeURIComponent(name)}`;
      const response = await fetch(`${API}/detail?${query}`);
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const data = await response.json();
      renderDetail(data.plugin || {}, String(data.entry || ""));
      if (drawer && typeof drawer.showModal === "function") drawer.showModal();
      setStatus(`Showing ${name}.`, "success");
    } catch (error) {
      setStatus(`Could not load ${name} (${error instanceof Error ? error.message : error}).`, "error");
    }
  }

  form.addEventListener("submit", (event) => {
    event.preventDefault();
    void load();
  });

  drawerClose?.addEventListener("click", () => drawer?.close());

  void load();
})();
