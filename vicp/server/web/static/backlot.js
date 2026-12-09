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
  const newForm = document.getElementById("backlot-new-form");
  const newRoot = document.getElementById("backlot-new-root");
  const newName = document.getElementById("backlot-new-name");
  const newPipeline = document.getElementById("backlot-new-pipeline");
  const newCreate = document.getElementById("backlot-new-create");
  const newStatus = document.getElementById("backlot-new-status");
  const totals = {
    stages: document.getElementById("backlot-total-stages"),
    cost: document.getElementById("backlot-total-cost"),
    duration: document.getElementById("backlot-total-duration"),
  };
  const eventsList = document.getElementById("backlot-events");
  const eventsEmpty = document.getElementById("backlot-events-empty");
  const eventsClear = document.getElementById("backlot-events-clear");
  const decisionsList = document.getElementById("backlot-decisions");
  const decisionsEmpty = document.getElementById("backlot-decisions-empty");
  const decisionsFilter = document.getElementById("backlot-decisions-filter");
  const replayScrubber = document.getElementById("backlot-replay-scrubber");
  const replayPlay = document.getElementById("backlot-replay-play");
  const replayTime = document.getElementById("backlot-replay-time");
  const replayStatus = document.getElementById("backlot-replay-status");
  const replayStage = document.getElementById("backlot-replay-stage");
  const replayEvent = document.getElementById("backlot-replay-event");
  const replayPayload = document.getElementById("backlot-replay-payload");
  const replayFrames = document.getElementById("backlot-replay-frames");
  const replayEmpty = document.getElementById("backlot-replay-empty");
  const POLL_MS = 2000;
  const EVENTS_LIMIT = 200;
  const DECISIONS_LIMIT = 100;
  const REPLAY_RECENT = 8;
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
  let decisionItems = [];
  let decisionsLoading = false;
  // Replay (OpenMontage audit row #42): a scrubbable timeline over the event log.
  const replay = { frames: [], start: 0, duration: 0, time: 0, playing: false, raf: 0, last: 0 };

  function setStatus(message, tone = "") {
    if (!statusEl) return;
    statusEl.textContent = message;
    statusEl.dataset.tone = tone;
  }

  function setNewStatus(message, tone = "") {
    if (!newStatus) return;
    newStatus.textContent = message;
    newStatus.dataset.tone = tone;
  }

  function defaultNewRoot() {
    // The projects folder starts as the parent of the loaded project.
    if (!newRoot || newRoot.value.trim() || !root) return;
    const index = Math.max(root.lastIndexOf("/"), root.lastIndexOf("\\"));
    if (index > 0) newRoot.value = root.slice(0, index);
  }

  async function loadPipelines() {
    // The pipeline choices come from the server, so a new project can only
    // pick a pipeline that really exists on disk.
    if (!newPipeline) return;
    try {
      const response = await fetch("/api/pipeline/list");
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const data = await response.json();
      const names = Array.isArray(data.pipelines) ? data.pipelines.filter((name) => typeof name === "string" && name) : [];
      if (!names.length) return;
      const current = newPipeline.value || "talking_head";
      newPipeline.replaceChildren(
        ...names.map((name) => {
          const option = document.createElement("option");
          option.value = name;
          option.textContent = name;
          return option;
        }),
      );
      newPipeline.value = names.includes(current) ? current : names[0];
    } catch {
      /* the static default option still lets a project be created */
    }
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

  function decisionSearchText(decision) {
    const alternatives = Array.isArray(decision.alternatives) ? decision.alternatives.join(" ") : "";
    return [decision.stage, decision.choice, alternatives, decision.reasoning]
      .map((part) => String(part ?? ""))
      .join(" ")
      .toLowerCase();
  }

  function decisionVisible(decision) {
    const query = (decisionsFilter?.value || "").trim().toLowerCase();
    return !query || decisionSearchText(decision).includes(query);
  }

  function decisionRow(decision) {
    const item = document.createElement("li");
    item.className = "rounded border border-base-300 p-2 space-y-1";
    const head = document.createElement("div");
    head.className = "flex flex-wrap items-baseline gap-x-2";
    const stage = document.createElement("span");
    stage.className = "badge badge-sm badge-neutral";
    stage.textContent = String(decision.stage || "decision");
    const choice = document.createElement("span");
    choice.className = "font-semibold";
    choice.textContent = String(decision.choice || "-");
    const confidence = document.createElement("span");
    confidence.className = "opacity-60 tabular-nums";
    const score = Number(decision.confidence);
    confidence.textContent = `confidence ${Number.isFinite(score) ? score.toFixed(2) : "-"}`;
    const when = document.createElement("time");
    when.className = "opacity-60";
    const seconds = Number(decision.timestamp);
    if (Number.isFinite(seconds) && seconds > 0) when.dateTime = new Date(seconds * 1000).toISOString();
    when.textContent = formatUpdated(decision.timestamp);
    head.append(stage, choice, confidence, when);
    item.append(head);
    const alternatives = Array.isArray(decision.alternatives) ? decision.alternatives.map(String).filter(Boolean) : [];
    if (alternatives.length) {
      const alt = document.createElement("p");
      alt.className = "opacity-70";
      alt.textContent = `Alternatives: ${alternatives.join(", ")}`;
      item.append(alt);
    }
    if (decision.reasoning) {
      const why = document.createElement("p");
      why.className = "opacity-80";
      why.textContent = String(decision.reasoning);
      item.append(why);
    }
    return item;
  }

  function renderDecisions() {
    const visible = decisionItems.filter(decisionVisible);
    if (decisionsList) decisionsList.replaceChildren(...visible.map(decisionRow));
    if (decisionsEmpty) decisionsEmpty.hidden = visible.length > 0;
  }

  function resetDecisions() {
    decisionItems = [];
    if (decisionsFilter) decisionsFilter.value = "";
    renderDecisions();
  }

  async function loadDecisions() {
    if (!root || decisionsLoading) return;
    decisionsLoading = true;
    try {
      const query = `root=${encodeURIComponent(root)}&limit=${DECISIONS_LIMIT}`;
      const response = await fetch(`/api/backlot/decisions?${query}`);
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const entries = await response.json();
      decisionItems = (Array.isArray(entries) ? entries : [])
        .filter((entry) => entry && typeof entry === "object")
        .sort((a, b) => (Number(b.timestamp) || 0) - (Number(a.timestamp) || 0))
        .slice(0, DECISIONS_LIMIT);
      renderDecisions();
    } catch {
      /* a side panel: a failed refresh keeps the last good list */
    } finally {
      decisionsLoading = false;
    }
  }

  function replayClock(seconds) {
    const value = Math.max(0, Number(seconds) || 0);
    if (value < 60) return `${value.toFixed(1)}s`;
    const minutes = Math.floor(value / 60);
    const rest = value - minutes * 60;
    return `${minutes}:${rest.toFixed(1).padStart(4, "0")}`;
  }

  function replayPosition() {
    return replay.start + replay.time;
  }

  function currentReplayFrame() {
    let current = null;
    const position = replayPosition();
    for (const frame of replay.frames) {
      if (frame.timestamp_s > position + 1e-9) break;
      current = frame;
    }
    return current;
  }

  function replayFrameRow(frame, isCurrent) {
    const item = document.createElement("li");
    item.className = "flex flex-wrap items-baseline gap-x-2";
    if (isCurrent) item.dataset.current = "true";
    const when = document.createElement("time");
    when.className = "opacity-60 tabular-nums";
    when.textContent = replayClock(frame.timestamp_s - replay.start);
    const stage = document.createElement("span");
    stage.className = "badge badge-sm badge-neutral";
    stage.textContent = frame.stage || "stage";
    const name = document.createElement("span");
    name.className = "font-semibold";
    name.textContent = frame.event || "event";
    const summary = document.createElement("span");
    summary.className = "opacity-80 break-all";
    summary.textContent = payloadSummary(frame.payload);
    item.append(when, stage, name, summary);
    return item;
  }

  function renderReplay() {
    const frame = currentReplayFrame();
    if (replayTime) replayTime.textContent = replayClock(replay.time);
    if (replayStage) replayStage.textContent = frame ? frame.stage || "-" : "-";
    if (replayEvent) replayEvent.textContent = frame ? frame.event || "-" : "-";
    if (replayPayload) replayPayload.textContent = frame ? payloadSummary(frame.payload) || "-" : "-";
    if (replayScrubber) replayScrubber.setAttribute("aria-valuetext", replayClock(replay.time));
    const recent = replay.frames
      .filter((item) => item.timestamp_s <= replayPosition() + 1e-9)
      .slice(-REPLAY_RECENT)
      .reverse();
    if (replayFrames) replayFrames.replaceChildren(...recent.map((item) => replayFrameRow(item, item === frame)));
    if (replayEmpty) replayEmpty.hidden = replay.frames.length > 0;
  }

  function syncReplayBounds() {
    if (!replayScrubber) return;
    const max = replay.start + replay.duration;
    replayScrubber.min = String(replay.start);
    replayScrubber.max = String(Math.max(max, replay.start));
    replayScrubber.value = String(replayPosition());
    replayScrubber.disabled = replay.frames.length === 0;
  }

  function applyReplay(data) {
    const rawFrames = data && Array.isArray(data.frames) ? data.frames : [];
    const frames = rawFrames
      .filter((frame) => frame && Number.isFinite(Number(frame.timestamp_s)))
      .map((frame) => ({
        timestamp_s: Number(frame.timestamp_s),
        stage: String(frame.stage || ""),
        event: String(frame.event || ""),
        payload: frame.payload && typeof frame.payload === "object" ? frame.payload : {},
      }));
    const anchor = replayPosition();
    const hadFrames = replay.frames.length > 0;
    replay.frames = frames;
    replay.start = frames.length ? frames[0].timestamp_s : 0;
    const duration = Number(data && data.duration_s);
    replay.duration = Number.isFinite(duration) && duration > 0 ? duration : 0;
    // A refresh keeps the playhead; a new project (reset) starts from the top.
    replay.time = hadFrames && anchor >= replay.start ? Math.min(replay.duration, anchor - replay.start) : 0;
    syncReplayBounds();
    renderReplay();
    if (replayStatus) {
      replayStatus.textContent = frames.length
        ? `${frames.length} frame${frames.length === 1 ? "" : "s"} over ${replayClock(replay.duration)} · ${data.project || root}`
        : "No replay frames logged for this project yet.";
    }
    if (replay.playing && replay.duration <= 0) stopReplay();
  }

  async function loadReplay() {
    if (!root) return;
    try {
      const response = await fetch(`/api/backlot/replay?root=${encodeURIComponent(root)}`);
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      applyReplay(await response.json());
    } catch {
      /* a side panel: a failed refresh keeps the last good replay */
    }
  }

  function stopReplay() {
    replay.playing = false;
    if (replay.raf) cancelAnimationFrame(replay.raf);
    replay.raf = 0;
    replay.last = 0;
    if (replayPlay) {
      replayPlay.setAttribute("aria-pressed", "false");
      replayPlay.setAttribute("aria-label", "Play replay");
      replayPlay.textContent = "Play";
    }
  }

  function replayTick(now) {
    if (!replay.playing) return;
    const delta = replay.last ? (now - replay.last) / 1000 : 0;
    replay.last = now;
    replay.time = Math.min(replay.duration, replay.time + Math.max(0, delta));
    if (replayScrubber) replayScrubber.value = String(replayPosition());
    renderReplay();
    if (replay.time >= replay.duration) {
      stopReplay();
      return;
    }
    replay.raf = requestAnimationFrame(replayTick);
  }

  function startReplay() {
    if (!replay.frames.length || replay.playing) return;
    if (replay.time >= replay.duration) replay.time = 0;
    replay.playing = true;
    replay.last = 0;
    if (replayPlay) {
      replayPlay.setAttribute("aria-pressed", "true");
      replayPlay.setAttribute("aria-label", "Pause replay");
      replayPlay.textContent = "Pause";
    }
    replay.raf = requestAnimationFrame(replayTick);
  }

  function resetReplay() {
    stopReplay();
    replay.frames = [];
    replay.start = 0;
    replay.duration = 0;
    replay.time = 0;
    syncReplayBounds();
    renderReplay();
    if (replayStatus) replayStatus.textContent = "Load a project to replay its event log.";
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
    void loadReplay();
    void loadDecisions();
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
    void loadReplay();
    void loadDecisions();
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
    defaultNewRoot();
    resetEvents();
    resetReplay();
    resetDecisions();
    startStream();
  });

  newForm?.addEventListener("submit", async (event) => {
    event.preventDefault();
    const rootValue = (newRoot?.value || "").trim();
    const name = (newName?.value || "").trim();
    const pipeline = newPipeline?.value || "talking_head";
    if (!rootValue || !name) {
      setNewStatus("Enter a projects folder and a project name first.", "warning");
      return;
    }
    if (newCreate) newCreate.disabled = true;
    setNewStatus("Creating project…");
    try {
      const response = await fetch("/api/backlot/projects", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ root: rootValue, name, pipeline }),
      });
      const data = await response.json().catch(() => ({}));
      if (!response.ok) {
        const detail = typeof data.detail === "string" ? data.detail : `HTTP ${response.status}`;
        setNewStatus(`Could not create the project: ${detail}`, "error");
        return;
      }
      const path = typeof data.path === "string" ? data.path : "";
      setNewStatus(`Created ${data.name || name} (${data.pipeline || pipeline}) at ${path}.`, "success");
      if (newName) newName.value = "";
      if (!path) return;
      // Add it to the selector (input + recent datalist) and load its board.
      remember(path);
      if (input) input.value = path;
      root = path;
      if (paused) {
        paused = false;
        pauseBtn?.setAttribute("aria-pressed", "false");
        if (pauseBtn) pauseBtn.textContent = "Pause refresh";
      }
      resetEvents();
      resetReplay();
      resetDecisions();
      startStream();
    } catch (error) {
      setNewStatus(`Could not create the project (${error instanceof Error ? error.message : error}).`, "error");
    } finally {
      if (newCreate) newCreate.disabled = false;
    }
  });

  eventsClear?.addEventListener("click", () => {
    // "Clear view" only hides what is shown; the log on disk is untouched.
    eventsFloor = eventsSince;
    eventItems = [];
    renderEvents();
  });

  decisionsFilter?.addEventListener("input", renderDecisions);

  replayPlay?.addEventListener("click", () => {
    if (replay.playing) stopReplay();
    else startReplay();
  });

  replayScrubber?.addEventListener("input", () => {
    // Scrubbing takes over from playback; the range input is keyboard-operable natively.
    stopReplay();
    replay.time = Math.max(0, Number(replayScrubber.value) - replay.start);
    renderReplay();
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
  void loadPipelines();
  const [last] = readRecent();
  if (last) {
    if (input) input.value = last;
    root = last;
    defaultNewRoot();
    startStream();
  }
})();
