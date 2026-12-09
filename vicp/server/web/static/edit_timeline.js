/* Edit-page timeline strip.
   Renders a Timeline as one row of clip blocks per layer, keeps a single working
   timeline in sync with the JSON textarea, drives trim / split / reorder through
   the existing /api/edit/timeline/* endpoints, and imports EDL / FCPXML files
   into that working timeline. Dragging the ruler or the playhead scrubs the
   transport (via window.vicpTransport.seek, throttled to ~10 fps), image/video
   clip blocks carry filmstrip thumbnails, and every layer boundary gets a scene
   marker. Vanilla JS, no build step. */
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
    gain: "/api/edit/timeline/gain",
    speed: "/api/edit/timeline/speed",
    fade: "/api/edit/timeline/fade",
    crop: "/api/edit/timeline/crop",
    grade: "/api/edit/timeline/grade",
    captions: "/api/edit/timeline/captions",
    vo: "/api/edit/timeline/vo",
    importTimeline: "/api/edit/timeline/import",
    thumbnails: "/api/editors/timeline/thumbnails",
    luts: "/api/editors/color/luts",
  };
  const LANE_H = 26;
  const SEEK_INTERVAL_MS = 100; // ~10 fps while dragging
  const THUMB_WIDTH = 64;
  const THUMBS_PER_CLIP = 4;
  const HUES = ["var(--color-secondary)", "var(--color-info)", "var(--color-accent)", "var(--color-primary)"];
  const ACTION_LABELS = {
    "trim-in": "Trimmed in",
    "trim-out": "Trimmed out",
    split: "Split",
    "move-left": "Moved left",
    "move-right": "Moved right",
    gain: "Applied gain",
    speed: "Set speed",
    fade: "Set fade",
    crop: "Cropped",
    grade: "Graded",
  };

  const el = (id) => document.getElementById(id);
  const ui = {
    textarea: el("timeline"),
    meta: el("tlmeta"),
    status: el("tl-status"),
    json: el("tl-json"),
    playhead: el("tl-playhead"),
    highlight: el("tl-highlight"),
    markers: el("tl-markers"),
    ruler: el("tl-ruler"),
    rulerTicks: el("tl-ruler-ticks"),
    rulerHead: el("tl-ruler-head"),
    position: el("transport-position"),
    scrubber: el("transport-scrubber"),
    toolbar: el("tl-toolbar"),
    load: el("tl-load"),
    trimIn: el("tl-trim-in"),
    trimOut: el("tl-trim-out"),
    split: el("tl-split"),
    moveLeft: el("tl-move-left"),
    moveRight: el("tl-move-right"),
    gain: el("tl-gain"),
    speed: el("tl-speed"),
    fadeIn: el("tl-fade-in"),
    fadeOut: el("tl-fade-out"),
    applyGain: el("tl-apply-gain"),
    applySpeed: el("tl-apply-speed"),
    applyFade: el("tl-apply-fade"),
    cropX: el("tl-crop-x"),
    cropY: el("tl-crop-y"),
    cropW: el("tl-crop-w"),
    cropH: el("tl-crop-h"),
    applyCrop: el("tl-apply-crop"),
    grade: el("tl-grade"),
    applyGrade: el("tl-apply-grade"),
    brightness: el("brightness"),
    contrast: el("contrast"),
    captions: el("tl-captions"),
    captionsValidate: el("tl-captions-validate"),
    captionsApply: el("tl-captions-apply"),
    captionsStatus: el("tl-captions-status"),
    voPath: el("tl-vo-path"),
    voVolume: el("tl-vo-volume"),
    applyVo: el("tl-apply-vo"),
    voStatus: el("tl-vo-status"),
    importFile: el("tl-import-file"),
    importFormat: el("tl-import-format"),
    importRun: el("tl-import-run"),
    importStatus: el("tl-import-status"),
  };

  const state = {
    timeline: null,
    selectedId: null,
    busy: false,
    frame: 0,
    dragging: false,
    thumbs: new Map(),
  };

  let seekTimer = 0;
  let lastSeekAt = 0;
  let pendingSeek = null;

  function clamp(value, low, high) {
    return Math.max(low, Math.min(high, value));
  }

  function numberValue(input) {
    if (!input || input.value.trim() === "") return null;
    const value = Number.parseFloat(input.value);
    return Number.isFinite(value) ? value : null;
  }

  function playhead() {
    return state.frame;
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

  function setImportStatus(message) {
    if (ui.importStatus) ui.importStatus.textContent = message;
  }

  function setCaptionsStatus(message) {
    if (ui.captionsStatus) ui.captionsStatus.textContent = message;
  }

  function setVoStatus(message) {
    if (ui.voStatus) ui.voStatus.textContent = message;
  }

  function hasImportFile() {
    return Boolean(ui.importFile && ui.importFile.files && ui.importFile.files.length);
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

  // ---------------------------------------------------------------- transport
  function flushSeek(now) {
    lastSeekAt = now;
    if (pendingSeek === null) return;
    const frame = pendingSeek;
    pendingSeek = null;
    if (window.vicpTransport && typeof window.vicpTransport.seek === "function") {
      void window.vicpTransport.seek(frame);
    }
  }

  function seekThrottled(frame) {
    pendingSeek = frame;
    const now = performance.now();
    const wait = SEEK_INTERVAL_MS - (now - lastSeekAt);
    if (wait <= 0) {
      flushSeek(now);
    } else if (!seekTimer) {
      seekTimer = window.setTimeout(() => {
        seekTimer = 0;
        flushSeek(performance.now());
      }, wait);
    }
  }

  function setPlayhead(frame, { seek = false } = {}) {
    const total = duration();
    const at = clamp(Math.round(Number(frame) || 0), 0, total);
    state.frame = at;
    if (ui.scrubber) ui.scrubber.value = String(at);
    if (ui.position) ui.position.textContent = `${at} / ${total}`;
    updatePlayhead();
    if (seek) seekThrottled(at);
  }

  function frameAt(clientX) {
    const rect = strip.getBoundingClientRect();
    if (rect.width <= 0) return 0;
    return clamp(Math.round(((clientX - rect.left) / rect.width) * duration()), 0, duration());
  }

  // ---------------------------------------------------------------- scrubbing
  function startScrub(event) {
    if (!state.timeline || event.button !== 0) return;
    const target = event.target instanceof Element ? event.target : null;
    if (target && target.closest("button")) return; // clip / marker clicks win over scrubbing
    event.preventDefault();
    state.dragging = true;
    // Capture on the strip even when the press was on the ruler, so pointermove stays here.
    strip.setPointerCapture(event.pointerId);
    ui.ruler?.focus({ preventScroll: true });
    setPlayhead(frameAt(event.clientX), { seek: true });
  }

  function endScrub(event) {
    if (!state.dragging) return;
    state.dragging = false;
    if (strip.hasPointerCapture(event.pointerId)) strip.releasePointerCapture(event.pointerId);
    flushSeek(performance.now());
  }

  strip.addEventListener("pointerdown", startScrub);
  ui.ruler?.addEventListener("pointerdown", startScrub);
  strip.addEventListener("pointermove", (event) => {
    if (!state.dragging) return;
    setPlayhead(frameAt(event.clientX), { seek: true });
  });
  strip.addEventListener("pointerup", endScrub);
  strip.addEventListener("pointercancel", endScrub);

  ui.ruler?.addEventListener("keydown", (event) => {
    const fps = state.timeline ? state.timeline.fps : 30;
    let target = null;
    if (event.key === "ArrowLeft" || event.key === "ArrowDown") target = state.frame - 1;
    else if (event.key === "ArrowRight" || event.key === "ArrowUp") target = state.frame + 1;
    else if (event.key === "PageUp") target = state.frame + fps;
    else if (event.key === "PageDown") target = state.frame - fps;
    else if (event.key === "Home") target = 0;
    else if (event.key === "End") target = duration();
    else return;
    event.preventDefault();
    setPlayhead(target, { seek: true });
  });

  // ---------------------------------------------------------------- scene marks
  function boundaries() {
    const frames = new Set();
    for (const layer of state.timeline ? state.timeline.layers : []) {
      frames.add(clamp(layer.start_f, 0, duration()));
      frames.add(clamp(layer.end_f, 0, duration()));
    }
    return [...frames].sort((a, b) => a - b);
  }

  function renderMarkers() {
    const marks = boundaries();
    if (ui.markers) {
      ui.markers.replaceChildren();
      for (const frame of marks) {
        const marker = document.createElement("button");
        marker.type = "button";
        marker.className = "tl-marker";
        marker.tabIndex = -1;
        marker.dataset.frame = String(frame);
        marker.title = `Scene boundary · frame ${frame} · click to jump`;
        marker.setAttribute("aria-hidden", "true");
        marker.style.cssText =
          "position:absolute;top:0;bottom:0;border:0;padding:0;background:transparent;cursor:pointer;" +
          `pointer-events:auto;left:${(100 * frame) / duration()}%;width:9px;margin-left:-4px;`;
        const line = document.createElement("span");
        line.style.cssText =
          "position:absolute;left:4px;top:0;bottom:0;width:1px;" +
          "border-left:1px dashed color-mix(in oklab, var(--color-base-content) 45%, transparent);";
        marker.append(line);
        marker.addEventListener("click", () => setPlayhead(frame, { seek: true }));
        ui.markers.append(marker);
      }
    }
    if (ui.rulerTicks) {
      ui.rulerTicks.replaceChildren();
      for (const frame of marks) {
        const tick = document.createElement("span");
        tick.className = "tl-tick";
        tick.style.left = `${(100 * frame) / duration()}%`;
        ui.rulerTicks.append(tick);
      }
    }
  }

  // Keyboard shortcuts in the fframes spirit: , . step a frame, [ ] jump scenes.
  document.addEventListener("keydown", (event) => {
    if (event.defaultPrevented || event.ctrlKey || event.metaKey || event.altKey) return;
    const target = event.target;
    if (target instanceof HTMLElement && target.closest("input, textarea, select, [contenteditable='true']")) return;
    if (!state.timeline) return;
    const marks = boundaries();
    if (event.key === "," || event.key === ".") {
      event.preventDefault();
      setPlayhead(state.frame + (event.key === "." ? 1 : -1), { seek: true });
    } else if (event.key === "[" || event.key === "]") {
      const next =
        event.key === "]"
          ? marks.find((frame) => frame > state.frame)
          : [...marks].reverse().find((frame) => frame < state.frame);
      if (next !== undefined) {
        event.preventDefault();
        setPlayhead(next, { seek: true });
      }
    }
  });

  // ---------------------------------------------------------------- filmstrip
  function filmTimes(layer) {
    const source = layer.source || {};
    if (source.kind === "image") return [0];
    const start = Number(source.start_s) || 0;
    const speed = Number(source.speed) || 1;
    const end = Number(source.end_s);
    const fps = state.timeline ? state.timeline.fps : 30;
    const span = Math.max(1, layer.end_f - layer.start_f);
    const times = new Set();
    for (let i = 0; i < THUMBS_PER_CLIP; i += 1) {
      const offset = (((i + 0.5) / THUMBS_PER_CLIP) * span * speed) / fps;
      let at = start + offset;
      if (Number.isFinite(end)) at = source.reverse ? Math.max(start, end - offset) : Math.min(end - 0.001, at);
      times.add(Math.round(Math.max(0, at) * 100) / 100);
    }
    return [...times];
  }

  async function fetchThumbnails(asset, times) {
    try {
      const response = await fetch(ENDPOINTS.thumbnails, {
        method: "POST",
        headers: { "Content-Type": "application/json", "HX-Request": "true" },
        body: JSON.stringify({ asset, times_s: times, width: THUMB_WIDTH }),
      });
      if (!response.ok) return [];
      const data = await response.json();
      return Array.isArray(data) ? data : [];
    } catch {
      return [];
    }
  }

  async function loadFilmstrip(button, layer) {
    const source = layer.source || {};
    const asset = typeof source.asset === "string" ? source.asset : "";
    if (!asset) return;
    const times = filmTimes(layer);
    const key = `${asset}|${times.join(",")}`;
    if (!state.thumbs.has(key)) state.thumbs.set(key, fetchThumbnails(asset, times));
    const thumbs = await state.thumbs.get(key);
    if (!button.isConnected || button.dataset.layerId !== layer.id || !thumbs.length) return;
    const film = button.querySelector(".tl-filmstrip");
    if (!film) return;
    film.replaceChildren(
      ...thumbs.map((thumb) => {
        const img = document.createElement("img");
        img.src = thumb.uri;
        img.alt = "";
        img.draggable = false;
        img.style.cssText = "height:100%;flex:1 1 0;min-width:0;object-fit:cover;";
        return img;
      }),
    );
  }

  // ---------------------------------------------------------------- rendering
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
      renderMarkers();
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
      button.dataset.startF = String(layer.start_f);
      button.dataset.endF = String(layer.end_f);
      button.setAttribute("aria-pressed", String(isSelected));
      button.setAttribute(
        "aria-label",
        `Clip ${layer.id}, ${kind}, frames ${layer.start_f} to ${layer.end_f}${isSelected ? ", selected" : ""}`,
      );
      button.title = `${layer.id} · ${kind} · ${layer.start_f}–${layer.end_f} · z ${layer.z}`;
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

      const film = document.createElement("span");
      film.className = "tl-filmstrip";
      film.setAttribute("aria-hidden", "true");
      film.style.cssText =
        "position:absolute;inset:0;display:flex;overflow:hidden;pointer-events:none;opacity:.6;";

      const label = document.createElement("span");
      label.textContent = `${layer.id} · ${kind}`;
      label.style.cssText = "position:relative;text-shadow:0 1px 2px var(--color-base-100);";

      button.append(film, label);
      button.addEventListener("click", () => select(layer.id));
      clips.append(button);

      const source = layer.source || {};
      if ((source.kind === "image" || source.kind === "video") && source.asset) {
        void loadFilmstrip(button, layer);
      }
    });
    renderMarkers();
    updateMeta();
  }

  function updatePlayhead() {
    const total = duration();
    const at = clamp(playhead(), 0, total);
    const left = `${(100 * at) / total}%`;
    if (ui.playhead) {
      ui.playhead.style.left = left;
      ui.playhead.hidden = !state.timeline;
    }
    if (ui.rulerHead) {
      ui.rulerHead.style.left = left;
      ui.rulerHead.hidden = !state.timeline;
    }
    if (ui.highlight) {
      ui.highlight.hidden = !state.timeline;
      ui.highlight.style.left = left;
      ui.highlight.style.width = `${Math.max(2, 100 / total)}%`;
      ui.highlight.style.borderLeft = "2px solid var(--color-primary)";
      ui.highlight.style.background = "color-mix(in oklab, var(--color-primary) 16%, transparent)";
    }
    if (ui.ruler) {
      ui.ruler.setAttribute("aria-valuemax", String(total));
      ui.ruler.setAttribute("aria-valuenow", String(at));
      ui.ruler.setAttribute("aria-valuetext", `Frame ${at} of ${total}`);
    }
    for (const block of clips.querySelectorAll("button[data-layer-id]")) {
      const start = Number(block.dataset.startF);
      const end = Number(block.dataset.endF);
      block.classList.toggle("tl-current", at >= start && at < end);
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
    setDisabled(ui.applyGain, !ready);
    setDisabled(ui.applySpeed, !ready);
    setDisabled(ui.applyFade, !ready);
    setDisabled(ui.applyCrop, !ready);
    setDisabled(ui.applyGrade, !ready);
    setDisabled(ui.captionsValidate, state.busy || !state.timeline);
    setDisabled(ui.captionsApply, state.busy || !state.timeline);
    setDisabled(ui.applyVo, state.busy || !state.timeline);
    setDisabled(ui.importRun, state.busy || !hasImportFile());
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
    state.frame = clamp(state.frame, 0, duration());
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
    } else if (action === "gain") {
      const gain = numberValue(ui.gain);
      if (gain === null) {
        setStatus("Gain must be a number.");
        return;
      }
      url = ENDPOINTS.gain;
      body = { timeline: state.timeline, layer_id: clip.id, gain };
    } else if (action === "speed") {
      const speed = numberValue(ui.speed);
      if (speed === null) {
        setStatus("Speed must be a number.");
        return;
      }
      url = ENDPOINTS.speed;
      body = { timeline: state.timeline, layer_id: clip.id, speed };
    } else if (action === "fade") {
      const fadeIn = numberValue(ui.fadeIn);
      const fadeOut = numberValue(ui.fadeOut);
      if (fadeIn === null && fadeOut === null) {
        setStatus("Enter fade in or fade out seconds.");
        return;
      }
      url = ENDPOINTS.fade;
      body = { timeline: state.timeline, layer_id: clip.id, fade_in_s: fadeIn, fade_out_s: fadeOut };
    } else if (action === "crop") {
      const rect = [numberValue(ui.cropX), numberValue(ui.cropY), numberValue(ui.cropW), numberValue(ui.cropH)];
      if (rect.some((value) => value === null)) {
        setStatus("Crop needs x, y, width and height in pixels.");
        return;
      }
      const [x, y, w, h] = rect;
      url = ENDPOINTS.crop;
      body = { timeline: state.timeline, layer_id: clip.id, x, y, w, h };
    } else if (action === "grade") {
      const lutPath = ui.grade ? ui.grade.value : "";
      if (!lutPath) {
        setStatus("Pick a LUT to grade with (the LUT library fills this list).");
        return;
      }
      const brightness = numberValue(ui.brightness);
      const contrast = numberValue(ui.contrast);
      url = ENDPOINTS.grade;
      body = {
        timeline: state.timeline,
        layer_id: clip.id,
        lut_path: lutPath,
        brightness: brightness === null ? 1 : brightness,
        contrast: contrast === null ? 1 : contrast,
      };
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

  async function runImport() {
    if (state.busy || !hasImportFile()) return;
    const file = ui.importFile.files[0];
    const format = ui.importFormat ? ui.importFormat.value : "edl";
    state.busy = true;
    syncActions();
    setImportStatus(`Reading ${file.name}…`);
    try {
      const text = await file.text();
      const body = { format, text };
      // EDL timecodes count at the working timeline's rate when one is loaded.
      if (format === "edl" && state.timeline && Number(state.timeline.fps) > 0) body.fps = Number(state.timeline.fps);
      const data = await post(ENDPOINTS.importTimeline, body);
      if (data && data.timeline) adopt(data.timeline);
      showJson(data);
      setImportStatus(`Imported ${state.timeline.layers.length} clip(s) from ${file.name}.`);
    } catch (error) {
      setImportStatus(`Import failed: ${error.message}`);
    } finally {
      state.busy = false;
      syncActions();
    }
  }

  async function runCaptions(apply) {
    if (!state.timeline || state.busy || !ui.captions) return;
    const text = ui.captions.value;
    if (!text.trim()) {
      setCaptionsStatus("Paste SRT captions first.");
      return;
    }
    state.busy = true;
    syncActions();
    setCaptionsStatus(apply ? "Applying captions…" : "Validating captions…");
    try {
      const data = await post(ENDPOINTS.captions, { timeline: state.timeline, text, apply });
      if (data && data.timeline) adopt(data.timeline);
      showJson(data);
      const stats = data && data.captions ? data.captions : {};
      setCaptionsStatus(`${apply ? "Applied" : "Validated"} ${stats.cue_count} cue(s), ${stats.word_count} word(s).`);
    } catch (error) {
      setCaptionsStatus(`Captions failed: ${error.message}`);
    } finally {
      state.busy = false;
      syncActions();
    }
  }

  async function runVoiceover() {
    if (!state.timeline || state.busy || !ui.voPath) return;
    const path = ui.voPath.value.trim();
    if (!path) {
      setVoStatus("Enter a voiceover audio path.");
      return;
    }
    const volume = numberValue(ui.voVolume);
    state.busy = true;
    syncActions();
    setVoStatus("Attaching voiceover…");
    try {
      const data = await post(ENDPOINTS.vo, {
        timeline: state.timeline,
        path,
        volume_db: volume === null ? 0 : volume,
      });
      if (data && data.timeline) adopt(data.timeline);
      showJson(data);
      setVoStatus(`Attached ${path} as a voice track.`);
    } catch (error) {
      setVoStatus(`VO failed: ${error.message}`);
    } finally {
      state.busy = false;
      syncActions();
    }
  }

  async function loadGrades() {
    if (!ui.grade) return;
    try {
      const response = await fetch(ENDPOINTS.luts, { headers: { "HX-Request": "true" } });
      if (!response.ok) return;
      const luts = await response.json();
      if (!Array.isArray(luts)) return;
      for (const lut of luts) {
        if (!lut || typeof lut.name !== "string" || typeof lut.path !== "string") continue;
        const option = document.createElement("option");
        option.value = lut.path;
        option.textContent = lut.name;
        ui.grade.append(option);
      }
    } catch {
      /* the select keeps its no-LUT option */
    }
  }

  ui.load?.addEventListener("click", () => void load());
  ui.trimIn?.addEventListener("click", () => void run("trim-in"));
  ui.trimOut?.addEventListener("click", () => void run("trim-out"));
  ui.split?.addEventListener("click", () => void run("split"));
  ui.moveLeft?.addEventListener("click", () => void run("move-left"));
  ui.moveRight?.addEventListener("click", () => void run("move-right"));
  ui.applyGain?.addEventListener("click", () => void run("gain"));
  ui.applySpeed?.addEventListener("click", () => void run("speed"));
  ui.applyFade?.addEventListener("click", () => void run("fade"));
  ui.applyCrop?.addEventListener("click", () => void run("crop"));
  ui.applyGrade?.addEventListener("click", () => void run("grade"));
  ui.captionsValidate?.addEventListener("click", () => void runCaptions(false));
  ui.captionsApply?.addEventListener("click", () => void runCaptions(true));
  ui.applyVo?.addEventListener("click", () => void runVoiceover());
  ui.importRun?.addEventListener("click", () => void runImport());
  ui.importFile?.addEventListener("change", () => {
    const file = ui.importFile.files && ui.importFile.files[0];
    if (!file) {
      setImportStatus("No import file chosen.");
    } else {
      const lower = file.name.toLowerCase();
      if (ui.importFormat && lower.endsWith(".edl")) ui.importFormat.value = "edl";
      else if (ui.importFormat && (lower.endsWith(".xml") || lower.endsWith(".fcpxml"))) ui.importFormat.value = "fcpxml";
      const format = ui.importFormat ? ui.importFormat.value : "edl";
      setImportStatus(`${file.name} ready to import as ${format}.`);
    }
    syncActions();
  });
  // Enter in a value field applies it, so the controls stay usable from the keyboard alone.
  for (const [input, action] of [
    [ui.gain, "gain"],
    [ui.speed, "speed"],
    [ui.fadeIn, "fade"],
    [ui.fadeOut, "fade"],
    [ui.cropX, "crop"],
    [ui.cropY, "crop"],
    [ui.cropW, "crop"],
    [ui.cropH, "crop"],
  ]) {
    input?.addEventListener("keydown", (event) => {
      if (event.key !== "Enter") return;
      event.preventDefault();
      void run(action);
    });
  }
  ui.voPath?.addEventListener("keydown", (event) => {
    if (event.key !== "Enter") return;
    event.preventDefault();
    void runVoiceover();
  });
  ui.scrubber?.addEventListener("input", () => {
    state.frame = clamp(Number.parseInt(ui.scrubber.value, 10) || 0, 0, duration());
    updatePlayhead();
  });
  ui.scrubber?.addEventListener("change", () => {
    state.frame = clamp(Number.parseInt(ui.scrubber.value, 10) || 0, 0, duration());
    updatePlayhead();
  });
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
  void loadGrades();
})();
