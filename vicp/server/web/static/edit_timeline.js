/* Edit-page timeline strip.
   Renders a Timeline as one row of clip blocks per layer, keeps a single working
   timeline in sync with the JSON textarea, and drives trim / split / reorder
   through the existing /api/edit/timeline/* endpoints. Vanilla JS, no build step. */
(() => {
  "use strict";

  const strip = document.getElementById("tl-strip");
  const clips = document.getElementById("tl-clips");
  if (!strip || !clips) return;

  const ENDPOINTS = {
    summary: "/api/edit/timeline/summary",
    trim: "/api/edit/timeline/trim",
    split: "/api/edit/timeline/split",
    reorder: "/api/edit/timeline/reorder",
  };
  const LANE_H = 26;
  const HUES = ["var(--color-secondary)", "var(--color-info)", "var(--color-accent)", "var(--color-primary)"];
  const ACTION_LABELS = {
    "trim-in": "Trimmed in",
    "trim-out": "Trimmed out",
    split: "Split",
    "move-left": "Moved left",
    "move-right": "Moved right",
  };

  const el = (id) => document.getElementById(id);
  const ui = {
    textarea: el("timeline"),
    meta: el("tlmeta"),
    status: el("tl-status"),
    json: el("tl-json"),
    playhead: el("tl-playhead"),
    scrubber: el("transport-scrubber"),
    toolbar: el("tl-toolbar"),
    load: el("tl-load"),
    trimIn: el("tl-trim-in"),
    trimOut: el("tl-trim-out"),
    split: el("tl-split"),
    moveLeft: el("tl-move-left"),
    moveRight: el("tl-move-right"),
  };

  const state = { timeline: null, selectedId: null, busy: false };

  function clamp(value, low, high) {
    return Math.max(low, Math.min(high, value));
  }

  function playhead() {
    const value = Number.parseInt(ui.scrubber ? ui.scrubber.value : "0", 10);
    return Number.isFinite(value) ? Math.max(0, value) : 0;
  }

  function duration() {
    const value = state.timeline ? Number(state.timeline.duration_f) : 0;
    return Number.isFinite(value) && value > 0 ? value : 1;
  }

  function selected() {
    if (!state.timeline) return null;
    return state.timeline.layers.find((layer) => layer.id === state.selectedId) || null;
  }

  function setStatus(message) {
    if (ui.status) ui.status.textContent = message;
  }

  function showJson(value) {
    if (ui.json) ui.json.textContent = JSON.stringify(value, null, 2);
  }

  function setDisabled(button, disabled) {
    if (button) button.disabled = disabled;
  }

  async function post(url, body) {
    const response = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json", "HX-Request": "true" },
      body: JSON.stringify(body),
    });
    const data = await response.json().catch(() => null);
    if (!response.ok) {
      const detail = data && data.detail !== undefined ? data.detail : `HTTP ${response.status}`;
      throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
    }
    return data;
  }

  function updateMeta() {
    if (!ui.meta) return;
    const timeline = state.timeline;
    if (!timeline) {
      ui.meta.textContent = "–";
      return;
    }
    ui.meta.textContent =
      `${timeline.fps} fps · ${timeline.width}×${timeline.height} · ` +
      `${duration()} frames · ${timeline.layers.length} clips`;
  }

  function render() {
    clips.replaceChildren();
    const timeline = state.timeline;
    if (!timeline) {
      strip.style.removeProperty("height");
      updateMeta();
      return;
    }
    const total = duration();
    strip.style.height = `${Math.max(96, timeline.layers.length * LANE_H + 8)}px`;
    timeline.layers.forEach((layer, index) => {
      const isSelected = layer.id === state.selectedId;
      const kind = layer.source && layer.source.kind ? layer.source.kind : "clip";
      const hue = HUES[index % HUES.length];
      const left = clamp(layer.start_f, 0, total);
      const right = clamp(layer.end_f, 0, total);

      const button = document.createElement("button");
      button.type = "button";
      button.dataset.layerId = layer.id;
      button.setAttribute("aria-pressed", String(isSelected));
      button.setAttribute(
        "aria-label",
        `Clip ${layer.id}, ${kind}, frames ${layer.start_f} to ${layer.end_f}${isSelected ? ", selected" : ""}`,
      );
      button.title = `${layer.id} · ${kind} · ${layer.start_f}–${layer.end_f} · z ${layer.z}`;
      button.textContent = `${layer.id} · ${kind}`;
      button.style.cssText = [
        "position:absolute",
        "overflow:hidden",
        "text-overflow:ellipsis",
        "white-space:nowrap",
        "text-align:left",
        "font-size:10px",
        "line-height:18px",
        "padding:0 4px",
        "border-radius:4px",
        "min-width:12px",
        `top:${index * LANE_H + 4}px`,
        "height:20px",
        `left:${(100 * left) / total}%`,
        `width:${Math.max(0.6, (100 * (right - left)) / total)}%`,
        `background:${isSelected ? "var(--color-primary)" : `color-mix(in oklab, ${hue} 28%, var(--color-base-100))`}`,
        `border:1px solid ${isSelected ? "var(--color-primary)" : hue}`,
        `color:${isSelected ? "var(--color-primary-content)" : "var(--color-base-content)"}`,
      ].join(";");
      button.addEventListener("click", () => select(layer.id));
      clips.append(button);
    });
    updateMeta();
  }

  function updatePlayhead() {
    if (ui.playhead) {
      const total = duration();
      const at = clamp(playhead(), 0, total);
      ui.playhead.style.left = `${(100 * at) / total}%`;
      ui.playhead.hidden = !state.timeline;
    }
    syncActions();
  }

  function syncActions() {
    const clip = selected();
    const at = playhead();
    const layers = state.timeline ? state.timeline.layers : [];
    const index = clip ? layers.findIndex((layer) => layer.id === clip.id) : -1;
    const ready = Boolean(clip) && !state.busy;
    setDisabled(ui.load, state.busy);
    setDisabled(ui.trimIn, !ready || at <= clip.start_f || at >= clip.end_f);
    setDisabled(ui.trimOut, !ready || at <= clip.start_f || at >= clip.end_f);
    setDisabled(ui.split, !ready || at <= clip.start_f || at >= clip.end_f);
    setDisabled(ui.moveLeft, !ready || index <= 0);
    setDisabled(ui.moveRight, !ready || index < 0 || index >= layers.length - 1);
  }

  function select(id) {
    state.selectedId = id;
    render();
    updatePlayhead();
    const clip = selected();
    if (clip) setStatus(`Selected ${clip.id} · frames ${clip.start_f}–${clip.end_f}`);
  }

  function adopt(timeline) {
    state.timeline = { ...timeline, layers: Array.isArray(timeline.layers) ? timeline.layers : [] };
    const ids = state.timeline.layers.map((layer) => layer.id);
    if (!ids.includes(state.selectedId)) state.selectedId = ids[0] || null;
    if (ui.textarea) ui.textarea.value = JSON.stringify(state.timeline, null, 2);
    render();
    updatePlayhead();
    window.vicpTransport?.setDuration(duration());
  }

  async function load() {
    if (!ui.textarea || state.busy) return;
    const raw = ui.textarea.value.trim();
    if (!raw) {
      setStatus("Paste a timeline JSON first.");
      return;
    }
    let timeline;
    try {
      timeline = JSON.parse(raw);
    } catch (error) {
      setStatus(`Invalid JSON: ${error.message}`);
      return;
    }
    state.busy = true;
    syncActions();
    try {
      const data = await post(ENDPOINTS.summary, { timeline });
      adopt(data && data.timeline ? data.timeline : timeline);
      showJson(data);
      setStatus(`Loaded ${state.timeline.layers.length} clip(s).`);
    } catch (error) {
      setStatus(`Load failed: ${error.message}`);
    } finally {
      state.busy = false;
      syncActions();
    }
  }

  async function run(action) {
    const clip = selected();
    if (!state.timeline || !clip || state.busy) return;
    const at = playhead();
    let url;
    let body;
    if (action === "trim-in") {
      url = ENDPOINTS.trim;
      body = { timeline: state.timeline, layer_id: clip.id, start_f: at, end_f: clip.end_f };
    } else if (action === "trim-out") {
      url = ENDPOINTS.trim;
      body = { timeline: state.timeline, layer_id: clip.id, start_f: clip.start_f, end_f: at };
    } else if (action === "split") {
      url = ENDPOINTS.split;
      body = { timeline: state.timeline, layer_id: clip.id, at_f: at };
    } else if (action === "move-left" || action === "move-right") {
      const order = state.timeline.layers.map((layer) => layer.id);
      const index = order.indexOf(clip.id);
      const target = action === "move-left" ? index - 1 : index + 1;
      if (index < 0 || target < 0 || target >= order.length) return;
      [order[index], order[target]] = [order[target], order[index]];
      url = ENDPOINTS.reorder;
      body = { timeline: state.timeline, order };
    } else {
      return;
    }

    state.busy = true;
    syncActions();
    try {
      const data = await post(url, body);
      if (data && data.timeline) adopt(data.timeline);
      showJson(data);
      setStatus(`${ACTION_LABELS[action] || action} ${clip.id}.`);
    } catch (error) {
      setStatus(`${ACTION_LABELS[action] || action} failed: ${error.message}`);
    } finally {
      state.busy = false;
      syncActions();
    }
  }

  ui.load?.addEventListener("click", () => void load());
  ui.trimIn?.addEventListener("click", () => void run("trim-in"));
  ui.trimOut?.addEventListener("click", () => void run("trim-out"));
  ui.split?.addEventListener("click", () => void run("split"));
  ui.moveLeft?.addEventListener("click", () => void run("move-left"));
  ui.moveRight?.addEventListener("click", () => void run("move-right"));
  ui.scrubber?.addEventListener("input", updatePlayhead);
  ui.scrubber?.addEventListener("change", updatePlayhead);
  ui.toolbar?.addEventListener("keydown", (event) => {
    if (event.key !== "ArrowLeft" && event.key !== "ArrowRight") return;
    const buttons = Array.from(ui.toolbar.querySelectorAll("button:not([disabled])"));
    const index = buttons.indexOf(document.activeElement);
    if (index < 0) return;
    event.preventDefault();
    const step = event.key === "ArrowRight" ? 1 : -1;
    buttons[(index + step + buttons.length) % buttons.length].focus();
  });

  render();
  updatePlayhead();
})();
