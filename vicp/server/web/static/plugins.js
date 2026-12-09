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
  const runtimeLoadButton = document.getElementById("plugins-runtime-load");
  const runtimeSandboxed = document.getElementById("plugins-runtime-sandboxed");
  const runtimeStatus = document.getElementById("plugins-runtime-status");
  const runtimeRows = document.getElementById("plugins-runtime-rows");
  const runtimeEmpty = document.getElementById("plugins-runtime-empty");
  const runtimeServices = document.getElementById("plugins-services");
  const runtimeServicesEmpty = document.getElementById("plugins-services-empty");
  const runtimeConnectors = document.getElementById("plugins-connectors");
  const runtimeConnectorsEmpty = document.getElementById("plugins-connectors-empty");
  const API = "/api/editors/plugins";
  const KIND_LABELS = { workbench: "Workbench", service: "Service", connector: "Connector" };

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

  function setRuntimeStatus(message, tone = "") {
    if (!runtimeStatus) return;
    runtimeStatus.textContent = message;
    runtimeStatus.dataset.tone = tone;
  }

  function runtimeSummaryText(state) {
    const summary = state && typeof state.summary === "object" && state.summary ? state.summary : {};
    const parts = Object.entries(summary).map(([kind, count]) => `${KIND_LABELS[kind] || kind} ${count}`);
    return parts.length ? parts.join(" · ") : "nothing loaded";
  }

  function runtimeRow(plugin) {
    const name = String(plugin.name || "unnamed plugin");
    const row = element("tr");
    row.dataset.name = name;

    const nameCell = element("th", "align-top");
    nameCell.scope = "row";
    nameCell.append(element("div", "font-semibold", name));
    const meta = [plugin.version ? `v${plugin.version}` : "", plugin.kind ? String(plugin.kind) : ""].filter(Boolean);
    if (meta.length) nameCell.append(element("div", "text-xs opacity-60", meta.join(" · ")));
    const kindsCell = element("td", "align-top");
    const counts = plugin.counts && typeof plugin.counts === "object" ? plugin.counts : {};
    const entries = {
      workbench: asList(plugin.workbenches),
      service: asList(plugin.services),
      connector: asList(plugin.connectors),
    };
    for (const kind of Object.keys(KIND_LABELS)) {
      const names = entries[kind];
      const count = Number(counts[kind] ?? names.length) || 0;
      const tone = count ? "badge-outline" : "badge-ghost";
      const badge = element("span", `badge badge-sm mr-1 ${tone}`, `${KIND_LABELS[kind]} ${count}`);
      badge.title = names.length ? names.join(", ") : `No ${kind} entries loaded`;
      kindsCell.append(badge);
    }

    const errorsCell = element("td", "align-top text-xs");
    const errors = asList(plugin.errors);
    if (errors.length) {
      const items = element("ul", "list-disc list-inside text-error space-y-0.5");
      for (const error of errors) items.append(element("li", "", error));
      errorsCell.append(items);
    } else {
      errorsCell.append(element("span", "opacity-60", "None"));
    }

    const actionsCell = element("td", "align-top text-right");
    const actions = element("div", "flex flex-wrap justify-end gap-1");
    for (const workbench of asList(plugin.workbenches)) {
      // The workbench page runs in its own sandboxed tab: opener access is cut with noopener.
      const open = element("a", "btn btn-xs btn-outline", "Open");
      open.href = `/plugins/workbench?name=${encodeURIComponent(workbench)}`;
      open.target = "_blank";
      open.rel = "noopener";
      open.setAttribute("aria-label", `Open workbench ${workbench}`);
      actions.append(open);
    }
    const unload = element("button", "btn btn-xs btn-ghost", "Unload");
    unload.type = "button";
    unload.setAttribute("aria-label", `Unload ${name} from the runtime`);
    unload.addEventListener("click", () => void runtimeUnload(name));
    actions.append(unload);
    actionsCell.append(actions);

    row.append(nameCell, kindsCell, errorsCell, actionsCell);
    return row;
  }

  function renderRuntime(state) {
    if (!runtimeRows) return;
    const plugins = Array.isArray(state?.plugins)
      ? state.plugins.filter((plugin) => plugin && typeof plugin === "object")
      : [];
    runtimeRows.replaceChildren(...plugins.map(runtimeRow));
    if (runtimeEmpty) runtimeEmpty.hidden = plugins.length > 0;
  }

  function slug(value) {
    return String(value || "service")
      .replace(/[^a-zA-Z0-9_-]+/g, "-")
      .toLowerCase();
  }

  async function serviceCall(name, pathInput, methodSelect, payloadInput, result) {
    const path = (pathInput.value || "").trim();
    if (!path) {
      result.textContent = "Enter a request path.";
      result.dataset.tone = "warning";
      return;
    }
    let payload = {};
    const raw = (payloadInput.value || "").trim();
    if (raw) {
      try {
        payload = JSON.parse(raw);
      } catch {
        result.textContent = "Payload is not valid JSON.";
        result.dataset.tone = "warning";
        return;
      }
      if (!payload || typeof payload !== "object" || Array.isArray(payload)) {
        result.textContent = "Payload must be a JSON object.";
        result.dataset.tone = "warning";
        return;
      }
    }
    const method = methodSelect.value || "GET";
    result.textContent = `Calling ${method} ${path}…`;
    result.dataset.tone = "";
    try {
      const response = await fetch(`${API}/services/request`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name, path, method, payload }),
      });
      const data = await response.json().catch(() => null);
      if (data && typeof data.status === "number" && ("json" in data || "text" in data)) {
        const body = "json" in data ? JSON.stringify(data.json, null, 2) : String(data.text ?? "");
        result.textContent = `HTTP ${data.status}\n${body}`;
        result.dataset.tone = data.status >= 400 ? "warning" : "success";
        return;
      }
      const detail = data && typeof data.detail === "string" ? data.detail : `HTTP ${response.status}`;
      result.textContent = `Error: ${detail}`;
      result.dataset.tone = "error";
    } catch (error) {
      result.textContent = `Could not call ${name} (${error instanceof Error ? error.message : error}).`;
      result.dataset.tone = "error";
    }
  }

  function serviceCallForm(service) {
    const name = String(service.name || "");
    const id = `service-call-${slug(name)}`;
    const form = element("form", "space-y-1 border-t border-base-300 pt-1");
    form.dataset.service = name;
    form.setAttribute("aria-label", `Call service ${name}`);

    const controls = element("div", "flex flex-wrap items-center gap-1");
    const pathInput = element("input", "input input-bordered input-xs grow min-w-32");
    pathInput.type = "text";
    pathInput.id = `${id}-path`;
    pathInput.placeholder = "/v1/models";
    pathInput.autocomplete = "off";
    pathInput.spellcheck = false;
    pathInput.setAttribute("aria-label", `Request path for ${name}`);

    const methodSelect = element("select", "select select-bordered select-xs");
    methodSelect.id = `${id}-method`;
    methodSelect.setAttribute("aria-label", `HTTP method for ${name}`);
    for (const method of ["GET", "POST", "PUT", "PATCH", "DELETE"]) {
      const option = element("option", "", method);
      option.value = method;
      methodSelect.append(option);
    }

    const callButton = element("button", "btn btn-xs btn-outline", "Call");
    callButton.type = "submit";
    controls.append(pathInput, methodSelect, callButton);

    const payloadInput = element("textarea", "textarea textarea-bordered textarea-xs w-full font-mono");
    payloadInput.id = `${id}-payload`;
    payloadInput.rows = 2;
    payloadInput.placeholder = '{"input": "hello"}';
    payloadInput.setAttribute("aria-label", `JSON payload for ${name}`);

    const result = element("p", "text-xs whitespace-pre-wrap break-all opacity-80");
    result.id = `${id}-status`;
    result.setAttribute("role", "status");
    result.setAttribute("aria-live", "polite");

    form.append(controls, payloadInput, result);
    form.addEventListener("submit", (event) => {
      event.preventDefault();
      void serviceCall(name, pathInput, methodSelect, payloadInput, result);
    });
    return form;
  }

  function runtimeServiceRow(service) {
    const item = element("li", "rounded border border-base-300 p-2 space-y-1");
    const head = element("div", "flex flex-wrap items-center gap-1");
    head.append(element("span", "font-semibold", String(service.name || "unnamed service")));
    if (service.plugin) head.append(element("span", "badge badge-sm badge-outline", String(service.plugin)));
    head.append(
      service.configured
        ? element("span", "badge badge-sm badge-success", "Configured")
        : element("span", "badge badge-sm badge-ghost", "Not configured"),
    );
    item.append(head);
    const models = chipRow("Models", asList(service.models));
    if (models) item.append(models);
    if (service.base_url) item.append(element("p", "text-xs opacity-60 break-all", String(service.base_url)));
    if (service.api_key_env) item.append(element("p", "text-xs opacity-60", `Key: ${String(service.api_key_env)}`));
    item.append(serviceCallForm(service));
    return item;
  }

  function runtimeConnectorRow(connector) {
    const item = element("li", "rounded border border-base-300 p-2 space-y-1");
    const head = element("div", "flex flex-wrap items-center gap-1");
    head.append(element("span", "font-semibold", String(connector.name || "unnamed connector")));
    if (connector.plugin) head.append(element("span", "badge badge-sm badge-outline", String(connector.plugin)));
    if (connector.target) head.append(element("span", "badge badge-sm badge-ghost", String(connector.target)));
    item.append(head);
    const operations = chipRow("Operations", asList(connector.operations));
    if (operations) item.append(operations);
    return item;
  }

  async function runtimeRefreshServices() {
    const [serviceData, connectorData] = await Promise.all([
      runtimeFetch("/services"),
      runtimeFetch("/connectors"),
    ]);
    const services = Array.isArray(serviceData?.services)
      ? serviceData.services.filter((service) => service && typeof service === "object")
      : [];
    runtimeServices?.replaceChildren(...services.map(runtimeServiceRow));
    if (runtimeServicesEmpty) runtimeServicesEmpty.hidden = services.length > 0;
    const connectors = Array.isArray(connectorData?.connectors)
      ? connectorData.connectors.filter((connector) => connector && typeof connector === "object")
      : [];
    runtimeConnectors?.replaceChildren(...connectors.map(runtimeConnectorRow));
    if (runtimeConnectorsEmpty) runtimeConnectorsEmpty.hidden = connectors.length > 0;
  }

  async function runtimeFetch(path, options) {
    const response = await fetch(`${API}${path}`, options);
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    return response.json();
  }

  async function runtimeRefresh() {
    try {
      const state = await runtimeFetch("/runtime/list");
      renderRuntime(state);
      await runtimeRefreshServices();
      setRuntimeStatus(`Runtime: ${runtimeSummaryText(state)}.`, "success");
    } catch (error) {
      renderRuntime({});
      setRuntimeStatus(`Could not read the runtime (${error instanceof Error ? error.message : error}).`, "error");
    }
  }

  async function runtimeLoad() {
    directory = (directoryInput?.value || "").trim();
    if (!directory) {
      setRuntimeStatus("Enter a plugins folder first.", "warning");
      return;
    }
    runtimeLoadButton?.setAttribute("aria-busy", "true");
    try {
      const sandboxed = runtimeSandboxed ? runtimeSandboxed.checked : true;
      const state = await runtimeFetch("/runtime/load", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ directory, sandboxed }),
      });
      renderRuntime(state);
      await runtimeRefreshServices();
      const errors = (Array.isArray(state.plugins) ? state.plugins : []).reduce(
        (total, plugin) => total + asList(plugin.errors).length,
        0,
      );
      const suffix = errors ? `, ${errors} error${errors === 1 ? "" : "s"}` : "";
      setRuntimeStatus(`Loaded ${directory}: ${runtimeSummaryText(state)}${suffix}.`, errors ? "warning" : "success");
    } catch (error) {
      setRuntimeStatus(`Could not load ${directory} (${error instanceof Error ? error.message : error}).`, "error");
    } finally {
      runtimeLoadButton?.removeAttribute("aria-busy");
    }
  }

  async function runtimeUnload(name) {
    try {
      const state = await runtimeFetch("/runtime/unload", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name }),
      });
      renderRuntime(state);
      await runtimeRefreshServices();
      const outcome = state.removed ? `Unloaded ${name}` : `${name} was not loaded`;
      setRuntimeStatus(`${outcome}: ${runtimeSummaryText(state)}.`, state.removed ? "success" : "warning");
    } catch (error) {
      setRuntimeStatus(`Could not unload ${name} (${error instanceof Error ? error.message : error}).`, "error");
    }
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

  runtimeLoadButton?.addEventListener("click", () => void runtimeLoad());

  drawerClose?.addEventListener("click", () => drawer?.close());

  void load();
  void runtimeRefresh();
})();
