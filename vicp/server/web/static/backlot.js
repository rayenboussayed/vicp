/* Backlot living storyboard: stage cards pushed over SSE from /api/backlot/events,
   with the 2 s /api/backlot/state poll as a fallback when the stream errors.
   Vanilla JS, no build step. Status colours follow the suite theme:
   teal = ready/done, amber = running, red = failed, grey = pending. */
(() => {
  "use strict";

  const form = document.getElementById("backlot-form");
  if (!form) return;

  const input = document.getElementById("backlot-project");
  const recent = document.getElementById("backlot-recent");
  const board = document.getElementById("backlot-board");
  const empty = document.getElementById("backlot-empty");
  const statusEl = document.getElementById("backlot-status");
  const pauseBtn = document.getElementById("backlot-pause");
  const totals = {
    stages: document.getElementById("backlot-total-stages"),
    cost: document.getElementById("backlot-total-cost"),
    duration: document.getElementById("backlot-total-duration"),
  };
  const eventsList = document.getElementById("backlot-events");
  const eventsEmpty = document.getElementById("backlot-events-empty");
  const eventsClear = document.getElementById("backlot-events-clear");
  const POLL_MS = 2000;
  const EVENTS_LIMIT = 200;
  const STORAGE_KEY = "vicp_backlot_projects";
  const STATUS_STYLES = {
    completed: ["badge-success", "Completed"],
    ready: ["badge-success", "Ready"],
    running: ["badge-warning", "Running"],
    active: ["badge-warning", "Running"],
    failed: ["badge-error", "Failed"],
    error: ["badge-error", "Failed"],
    pending: ["badge-neutral", "Pending"],
    queued: ["badge-neutral", "Queued"],
  };

  let root = "";
  let timer = 0;
  let stream = null;
  let paused = false;
  let eventItems = [];
  let eventsSince = 0; // newest server timestamp already fetched
  let eventsFloor = 0; // after "Clear view", entries at or below this stay hidden
  let eventsLoading = false;

  function setStatus(message, tone = "") {
    if (!statusEl) return;
    statusEl.textContent = message;
    statusEl.dataset.tone = tone;
  }

  function statusStyle(status) {
    const key = String(status || "").toLowerCase();
    return STATUS_STYLES[key] || ["badge-info", status || "Unknown"];
  }

  function formatCost(value) {
    const number = Number(value);
    return `$${(Number.isFinite(number) ? number : 0).toFixed(2)}`;
  }

  function formatDuration(value) {
    const number = Number(value);
    if (!Number.isFinite(number) || number <= 0) return "0s";
    if (number < 60) return `${number.toFixed(1)}s`;
    const minutes = Math.floor(number / 60);
    const seconds = Math.round(number % 60);
    return `${minutes}m ${seconds}s`;
  }

  function formatUpdated(value) {
    const seconds = Number(value);
    if (!Number.isFinite(seconds) || seconds <= 0) return "never";
    return new Date(seconds * 1000).toLocaleString();
  }

  function formatRelative(value) {
    const seconds = Number(value);
    if (!Number.isFinite(seconds) || seconds <= 0) return "unknown time";
    const delta = Math.max(0, Date.now() / 1000 - seconds);
    if (delta < 5) return "just now";
    if (delta < 60) return `${Math.floor(delta)}s ago`;
    if (delta < 3600) return `${Math.floor(delta / 60)}m ago`;
    if (delta < 86400) return `${Math.floor(delta / 3600)}h ago`;
    return `${Math.floor(delta / 86400)}d ago`;
  }

  function payloadSummary(payload) {
    if (!payload || typeof payload !== "object" || Array.isArray(payload)) return "";
    const text = Object.entries(payload)
      .map(([key, value]) => `${key}=${typeof value === "string" ? value : JSON.stringify(value)}`)
      .join(" · ");
    return text.length > 90 ? `${text.slice(0, 89)}…` : text;
  }

  function eventKey(entry) {
    return `${entry.timestamp}|${entry.kind}|${JSON.stringify(entry.payload ?? {})}`;
  }

  function eventRow(entry) {
    const item = document.createElement("li");
    item.className = "flex flex-wrap items-baseline gap-x-2";
    const kind = document.createElement("span");
    kind.className = "badge badge-sm badge-neutral";
    kind.textContent = String(entry.kind || "event");
    const when = document.createElement("time");
    when.className = "opacity-60";
    const seconds = Number(entry.timestamp);
    if (Number.isFinite(seconds) && seconds > 0) when.dateTime = new Date(seconds * 1000).toISOString();
    when.textContent = formatRelative(entry.timestamp);
    const summary = document.createElement("span");
    summary.className = "opacity-80 break-all";
    summary.textContent = payloadSummary(entry.payload);
    item.append(kind, when, summary);
    return item;
  }

  function renderEvents() {
    if (eventsList) eventsList.replaceChildren(...eventItems.map(eventRow));
    if (eventsEmpty) eventsEmpty.hidden = eventItems.length > 0;
  }

  function resetEvents() {
    eventItems = [];
    eventsSince = 0;
    eventsFloor = 0;
    renderEvents();
  }

  async function loadEvents() {
    if (!root || eventsLoading) return;
    eventsLoading = true;
    try {
      const query = `root=${encodeURIComponent(root)}&since=${eventsSince}`;
      const response = await fetch(`/api/backlot/log?${query}`);
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const entries = await response.json();
      if (!Array.isArray(entries) || entries.length === 0) return;
      const seen = new Set(eventItems.map(eventKey));
      for (const entry of entries) {
        const timestamp = Number(entry.timestamp) || 0;
        if (eventsFloor > 0 && timestamp <= eventsFloor) continue;
        const key = eventKey(entry);
        if (seen.has(key)) continue;
        seen.add(key);
        eventItems.push(entry);
        eventsSince = Math.max(eventsSince, timestamp);
      }
      eventItems.sort((a, b) => (Number(b.timestamp) || 0) - (Number(a.timestamp) || 0));
      eventItems = eventItems.slice(0, EVENTS_LIMIT);
      renderEvents();
    } catch {
      /* a side panel: a failed refresh keeps the last good list */
    } finally {
      eventsLoading = false;
    }
  }

  function remember(value) {
    try {
      const items = readRecent().filter((item) => item !== value);
      items.unshift(value);
      localStorage.setItem(STORAGE_KEY, JSON.stringify(items.slice(0, 8)));
    } catch {
      /* storage can be full or disabled; the board still works */
    }
    renderRecent();
  }

  function readRecent() {
    try {
      const raw = JSON.parse(localStorage.getItem(STORAGE_KEY) || "[]");
      return Array.isArray(raw) ? raw.filter((item) => typeof item === "string" && item) : [];
    } catch {
      return [];
    }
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

  function stageCard(stage) {
    const [badgeClass, label] = statusStyle(stage.status);
    const item = document.createElement("li");
    item.className = "rounded-lg border border-base-300 bg-base-100 p-3 space-y-2";
    item.dataset.status = String(stage.status || "");

    const head = document.createElement("div");
    head.className = "flex items-center justify-between gap-2";
    const name = document.createElement("h2");
    name.className = "text-sm font-semibold truncate";
    name.textContent = stage.name || "unnamed stage";
    const badge = document.createElement("span");
    badge.className = `badge badge-sm ${badgeClass}`;
    badge.textContent = label;
    head.append(name, badge);

    const facts = document.createElement("dl");
    facts.className = "grid grid-cols-[auto_1fr] gap-x-3 gap-y-1 text-xs";
    for (const [term, value] of [
      ["Cost", formatCost(stage.cost_usd)],
      ["Duration", formatDuration(stage.duration_s)],
      ["Updated", formatUpdated(stage.updated_at)],
    ]) {
      const dt = document.createElement("dt");
      dt.className = "opacity-60";
      dt.textContent = term;
      const dd = document.createElement("dd");
      dd.textContent = value;
      facts.append(dt, dd);
    }

    item.append(head, facts);
    return item;
  }

  function render(data) {
    const stages = Array.isArray(data.stages) ? data.stages : [];
    board?.replaceChildren(...stages.map(stageCard));
    if (empty) empty.hidden = stages.length > 0;
    if (totals.stages) totals.stages.textContent = String(stages.length);
    if (totals.cost) totals.cost.textContent = formatCost(data.total_cost_usd);
    if (totals.duration) totals.duration.textContent = formatDuration(data.total_duration_s);
  }

  async function load() {
    if (!root) return;
    void loadEvents();
    if (board) board.setAttribute("aria-busy", "true");
    try {
      const response = await fetch(`/api/backlot/state?root=${encodeURIComponent(root)}`);
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      render(await response.json());
      setStatus(`Board loaded from ${root} · ${new Date().toLocaleTimeString()}`, "success");
    } catch (error) {
      setStatus(`Could not load the board (${error instanceof Error ? error.message : error}).`, "error");
    } finally {
      if (board) board.removeAttribute("aria-busy");
    }
  }

  function stopPolling() {
    if (timer) window.clearInterval(timer);
    timer = 0;
  }

  function startPolling() {
    stopPolling();
    if (paused || !root) return;
    timer = window.setInterval(() => void load(), POLL_MS);
  }

  function stopStream() {
    if (stream) stream.close();
    stream = null;
  }

  function stopRefresh() {
    stopStream();
    stopPolling();
  }

  function onBoardEvent(event) {
    let data = null;
    try {
      data = JSON.parse(event.data);
    } catch {
      return; /* a malformed event is skipped; the next one replaces it */
    }
    render(data);
    void loadEvents();
    setStatus(`Board loaded from ${root} · ${new Date().toLocaleTimeString()}`, "success");
  }

  function startStream() {
    stopRefresh();
    if (paused || !root) return;
    if (typeof window.EventSource !== "function") {
      void load();
      startPolling();
      return;
    }
    stream = new EventSource(`/api/backlot/events?root=${encodeURIComponent(root)}`);
    stream.addEventListener("state", onBoardEvent);
    stream.addEventListener("board", onBoardEvent);
    stream.onerror = () => {
      if (!stream) return;
      stopStream();
      if (paused || !root) return;
      setStatus("Live stream unavailable; polling every 2 s.", "warning");
      void load();
      startPolling();
    };
  }

  form.addEventListener("submit", (event) => {
    event.preventDefault();
    root = (input?.value || "").trim();
    if (!root) {
      setStatus("Enter a project folder first.", "warning");
      return;
    }
    remember(root);
    resetEvents();
    startStream();
  });

  eventsClear?.addEventListener("click", () => {
    // "Clear view" only hides what is shown; the log on disk is untouched.
    eventsFloor = eventsSince;
    eventItems = [];
    renderEvents();
  });

  pauseBtn?.addEventListener("click", () => {
    paused = !paused;
    pauseBtn.setAttribute("aria-pressed", String(paused));
    pauseBtn.textContent = paused ? "Resume refresh" : "Pause refresh";
    if (paused) stopRefresh();
    else startStream();
    setStatus(paused ? "Auto-refresh paused." : "Live board stream resumed.");
  });

  renderRecent();
  const [last] = readRecent();
  if (last) {
    if (input) input.value = last;
    root = last;
    startStream();
  }
})();
