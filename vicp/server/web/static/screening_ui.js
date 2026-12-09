/* Screening page interactions (OpenFilm audit row 19): stretch handles on the
   timeline strip, a zoom control for that strip, and point / circle-region
   requests from the stage preview into the clip inspector.
   Vanilla JS, no build step: trims post to /api/edit/timeline/trim and regions
   to /api/editors/screening/point. Scenes and the transport stay in
   screening.js / editor_transport.js. */
(() => {
  "use strict";

  const strip = document.getElementById("strip");
  if (!strip) return;

  const ENDPOINTS = {
    point: "/api/editors/screening/point",
    trim: "/api/edit/timeline/trim",
  };
  const ZOOM_MIN = 1;
  const ZOOM_MAX = 8;
  const HUES = ["var(--color-primary)", "var(--color-secondary)", "var(--color-info)", "var(--color-accent)"];
  const COMMIT_DELAY_MS = 350;

  const el = (id) => document.getElementById(id);
  const ui = {
    html: el("html"),
    stage: el("stage"),
    overlay: el("stage-overlay"),
    pointMode: el("point-mode"),
    circleMode: el("circle-mode"),
    circleForm: el("circle-form"),
    circleX: el("circle-x"),
    circleY: el("circle-y"),
    circleR: el("circle-r"),
    zoom: el("strip-zoom"),
    zoomValue: el("strip-zoom-value"),
    inspectorPoint: el("inspector-point"),
    status: el("screening-ui-status"),
    scrubber: el("transport-scrubber"),
    positionOut: el("transport-position"),
  };

  const state = {
    timeline: null, // the working Timeline the strip stretches; trimmed in place
    width: 1920,
    height: 1080,
    zoom: ZOOM_MIN,
    pxPerFrame: 1,
    drag: null, // { layer, side, startX, startFrame, block, handle }
    circle: null, // { x0, y0, x, y } while alt-dragging the stage
    suppressClick: false,
  };
  const commitTimers = new WeakMap();

  function clamp(value, low, high) {
    return Math.max(low, Math.min(high, value));
  }

  function setStatus(message) {
    if (ui.status) ui.status.textContent = message;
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

  function filmHtml() {
    return ui.html ? ui.html.value : "";
  }

  function totalFrames() {
    return state.timeline ? Math.max(1, Number(state.timeline.duration_f) || 1) : 1;
  }

  function currentFrame() {
    return Math.max(0, Number.parseInt(ui.scrubber?.value || "0", 10) || 0);
  }

  // ---------------------------------------------------------------- strip
  function stripContent() {
    let content = el("strip-content");
    if (!content) {
      content = document.createElement("div");
      content.id = "strip-content";
      content.style.position = "relative";
      content.style.height = "100%";
      strip.append(content);
    }
    return content;
  }

  function scrollToPlayhead() {
    if (!state.timeline) return;
    const left = currentFrame() * state.pxPerFrame - strip.clientWidth / 2;
    strip.scrollLeft = Math.max(0, left);
  }

  function updatePlayhead() {
    const head = el("strip-playhead");
    if (!head) return;
    head.style.left = `${currentFrame() * state.pxPerFrame}px`;
  }

  function setHandleValue(handle, layer, side) {
    const value = side === "start" ? layer.start_f : layer.end_f;
    handle.setAttribute("aria-valuenow", String(value));
    handle.setAttribute(
      "aria-valuetext",
      `frame ${value} of ${totalFrames()}${side === "start" ? ", clip start" : ", clip end"}`,
    );
  }

  function placeBlock(block, layer) {
    block.style.left = `${layer.start_f * state.pxPerFrame}px`;
    block.style.width = `${Math.max(8, (layer.end_f - layer.start_f) * state.pxPerFrame)}px`;
  }

  function makeHandle(layer, side, block) {
    const handle = document.createElement("span");
    handle.className = "screening-handle";
    handle.tabIndex = 0;
    handle.setAttribute("role", "slider");
    handle.dataset.layerId = layer.id;
    handle.dataset.side = side;
    handle.setAttribute("aria-label", `${side === "start" ? "Start" : "End"} of clip ${layer.id}`);
    handle.setAttribute("aria-valuemin", "0");
    handle.setAttribute("aria-valuemax", String(side === "start" ? Math.max(0, layer.end_f - 1) : totalFrames()));
    setHandleValue(handle, layer, side);
    handle.style.cssText = [
      "position:absolute",
      "top:0",
      "bottom:0",
      "width:8px",
      side === "start" ? "left:-4px" : "right:-4px",
      "cursor:ew-resize",
      "touch-action:none",
      "background:color-mix(in oklab, white 82%, transparent)",
      "border-radius:2px",
    ].join(";");
    handle.addEventListener("pointerdown", (event) => startDrag(event, layer, side, block, handle));
    handle.addEventListener("keydown", (event) => keyHandle(event, layer, side, block, handle));
    return handle;
  }

  function renderStrip() {
    if (!state.timeline || state.drag) return;
    const content = stripContent();
    content.replaceChildren();
    const layers = Array.isArray(state.timeline.layers) ? state.timeline.layers : [];
    const total = totalFrames();
    state.pxPerFrame = (Math.max(1, strip.clientWidth) / total) * state.zoom;
    content.style.width = `${total * state.pxPerFrame}px`;
    const laneH = Math.max(18, Math.floor((Math.max(strip.clientHeight, 64) - 4) / Math.max(1, layers.length)));
    layers.forEach((layer, index) => {
      const block = document.createElement("div");
      block.className = "absolute rounded text-[10px] px-1 truncate text-black";
      block.dataset.layerId = layer.id;
      block.title = `${layer.id} · frames ${layer.start_f}–${layer.end_f}`;
      block.style.top = `${index * laneH + 2}px`;
      block.style.height = `${Math.max(14, laneH - 4)}px`;
      block.style.background = HUES[index % HUES.length];
      block.textContent = layer.id;
      placeBlock(block, layer);
      block.append(makeHandle(layer, "start", block), makeHandle(layer, "end", block));
      content.append(block);
    });
    const head = document.createElement("div");
    head.id = "strip-playhead";
    head.setAttribute("aria-hidden", "true");
    head.style.cssText =
      "position:absolute;top:0;bottom:0;width:2px;background:var(--color-primary);pointer-events:none;";
    content.append(head);
    updatePlayhead();
  }

  // ---------------------------------------------------------------- stretching
  function startDrag(event, layer, side, block, handle) {
    if (event.button !== 0) return;
    event.preventDefault();
    handle.setPointerCapture(event.pointerId);
    state.drag = {
      layer,
      side,
      startX: event.clientX,
      startFrame: side === "start" ? layer.start_f : layer.end_f,
      block,
      handle,
    };
  }

  function moveDrag(event) {
    const drag = state.drag;
    if (!drag) return;
    const delta = (event.clientX - drag.startX) / Math.max(0.001, state.pxPerFrame);
    const next = clamp(Math.round(drag.startFrame + delta), 0, totalFrames());
    if (drag.side === "start") {
      drag.layer.start_f = Math.min(next, drag.layer.end_f - 1);
    } else {
      drag.layer.end_f = Math.max(next, drag.layer.start_f + 1);
    }
    placeBlock(drag.block, drag.layer);
    setHandleValue(drag.handle, drag.layer, drag.side);
  }

  function endDrag() {
    const drag = state.drag;
    state.drag = null;
    if (!drag) return;
    void commitTrim(drag.layer);
  }

  function keyHandle(event, layer, side, block, handle) {
    const step = event.shiftKey ? 10 : 1;
    let delta = 0;
    if (event.key === "ArrowLeft" || event.key === "ArrowDown") delta = -step;
    else if (event.key === "ArrowRight" || event.key === "ArrowUp") delta = step;
    else if (event.key === "Home") delta = -totalFrames();
    else if (event.key === "End") delta = totalFrames();
    else if (event.key === "Enter") {
      event.preventDefault();
      window.clearTimeout(commitTimers.get(handle));
      void commitTrim(layer);
      return;
    } else {
      return;
    }
    event.preventDefault();
    if (side === "start") {
      layer.start_f = clamp(layer.start_f + delta, 0, layer.end_f - 1);
    } else {
      layer.end_f = clamp(layer.end_f + delta, layer.start_f + 1, totalFrames());
    }
    placeBlock(block, layer);
    setHandleValue(handle, layer, side);
    window.clearTimeout(commitTimers.get(handle));
    commitTimers.set(
      handle,
      window.setTimeout(() => void commitTrim(layer), COMMIT_DELAY_MS),
    );
  }

  async function commitTrim(layer) {
    if (!state.timeline) return;
    try {
      const data = await post(ENDPOINTS.trim, {
        timeline: state.timeline,
        layer_id: layer.id,
        start_f: layer.start_f,
        end_f: layer.end_f,
      });
      if (data && data.timeline) state.timeline = data.timeline;
      setStatus(`Trimmed ${layer.id} to frames ${layer.start_f}–${layer.end_f}.`);
    } catch (error) {
      setStatus(`Trim failed: ${error.message}`);
    }
    renderStrip();
  }

  strip.addEventListener("pointermove", moveDrag);
  strip.addEventListener("pointerup", endDrag);
  strip.addEventListener("pointercancel", endDrag);
  strip.addEventListener("pointerleave", (event) => {
    if (state.drag && event.buttons === 0) endDrag();
  });

  // ---------------------------------------------------------------- zoom
  if (ui.zoom) {
    ui.zoom.addEventListener("input", () => {
      state.zoom = clamp(Number(ui.zoom.value) || ZOOM_MIN, ZOOM_MIN, ZOOM_MAX);
      if (ui.zoomValue) ui.zoomValue.textContent = `${state.zoom}×`;
      renderStrip();
      scrollToPlayhead();
    });
  }

  ui.scrubber?.addEventListener("input", updatePlayhead);
  ui.scrubber?.addEventListener("change", updatePlayhead);
  if (ui.positionOut) {
    new MutationObserver(updatePlayhead).observe(ui.positionOut, {
      childList: true,
      characterData: true,
      subtree: true,
    });
  }

  // The inline loader dispatches its strip data here; the imported Timeline is
  // the working copy the stretch handles trim.
  document.addEventListener("screening:timeline", (event) => {
    const detail = event.detail || {};
    state.width = Number(detail.width) || state.width;
    state.height = Number(detail.height) || state.height;
    if (detail.timeline && Array.isArray(detail.timeline.layers)) {
      state.timeline = detail.timeline;
      renderStrip();
      scrollToPlayhead();
    }
  });

  // ---------------------------------------------------------------- stage
  function stageCoords(event) {
    const canvas = ui.stage;
    const rect = canvas.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return { x: 0, y: 0 };
    return {
      x: clamp(((event.clientX - rect.left) / rect.width) * state.width, 0, state.width),
      y: clamp(((event.clientY - rect.top) / rect.height) * state.height, 0, state.height),
    };
  }

  const SVG_NS = "http://www.w3.org/2000/svg";

  function drawRegion(x, y, r) {
    if (!ui.overlay) return;
    ui.overlay.replaceChildren();
    if (!(r > 0)) return;
    const vw = ui.stage.width || 640;
    const vh = ui.stage.height || 360;
    const ellipse = document.createElementNS(SVG_NS, "ellipse");
    ellipse.setAttribute("cx", String((x / state.width) * vw));
    ellipse.setAttribute("cy", String((y / state.height) * vh));
    ellipse.setAttribute("rx", String((r / state.width) * vw));
    ellipse.setAttribute("ry", String((r / state.height) * vh));
    ellipse.setAttribute("fill", "none");
    ellipse.setAttribute("stroke", "var(--color-primary)");
    ellipse.setAttribute("stroke-width", "2");
    ellipse.setAttribute("stroke-dasharray", "6 4");
    ui.overlay.append(ellipse);
  }

  function showFacts(data, label) {
    const facts = (data && data.facts) || {};
    const region = facts.region || {};
    const radius = region.r == null ? "" : ` · r ${region.r}`;
    const hit = facts.hit;
    const ids = (facts.overlapping || []).map((clip) => clip.clip_id || clip.tag).join(", ");
    const text = hit
      ? `${hit.clip_id || hit.tag} · ${hit.tag} · at ${hit.at}s${radius} · ${facts.count} clip(s)${ids ? `: ${ids}` : ""}`
      : `nothing at (${region.x}, ${region.y})${radius}`;
    if (ui.inspectorPoint) ui.inspectorPoint.textContent = `${label ? `${label}: ` : ""}${text}`;
    setStatus(text);
  }

  async function pointAt(body, label) {
    if (!filmHtml().trim()) {
      setStatus("Paste a film.html first.");
      return null;
    }
    try {
      const data = await post(ENDPOINTS.point, { html: filmHtml(), ...body });
      showFacts(data, label);
      return data;
    } catch (error) {
      setStatus(`Point failed: ${error.message}`);
      return null;
    }
  }

  ui.stage?.addEventListener("click", (event) => {
    if (state.suppressClick) {
      state.suppressClick = false;
      return;
    }
    if (!ui.pointMode?.checked) return;
    const { x, y } = stageCoords(event);
    void pointAt({ x: Math.round(x), y: Math.round(y) }, "Point");
  });

  ui.stage?.addEventListener("pointerdown", (event) => {
    if (event.button !== 0 || (!event.altKey && !ui.circleMode?.checked)) return;
    event.preventDefault();
    const { x, y } = stageCoords(event);
    state.circle = { x0: x, y0: y, x, y };
    ui.stage.setPointerCapture(event.pointerId);
  });

  ui.stage?.addEventListener("pointermove", (event) => {
    if (!state.circle) return;
    const { x, y } = stageCoords(event);
    state.circle.x = x;
    state.circle.y = y;
    const r = Math.hypot(x - state.circle.x0, y - state.circle.y0);
    drawRegion(state.circle.x0, state.circle.y0, r);
    if (ui.circleX) ui.circleX.value = String(Math.round(state.circle.x0));
    if (ui.circleY) ui.circleY.value = String(Math.round(state.circle.y0));
    if (ui.circleR) ui.circleR.value = String(Math.max(1, Math.round(r)));
  });

  ui.stage?.addEventListener("pointerup", () => {
    const circle = state.circle;
    state.circle = null;
    state.suppressClick = true;
    if (!circle) return;
    const r = Math.round(Math.hypot(circle.x - circle.x0, circle.y - circle.y0));
    if (r < 2) return;
    void pointAt({ x: Math.round(circle.x0), y: Math.round(circle.y0), r }, "Region");
  });

  ui.circleForm?.addEventListener("submit", (event) => {
    event.preventDefault();
    const x = Number(ui.circleX?.value);
    const y = Number(ui.circleY?.value);
    const r = Number(ui.circleR?.value);
    if (!Number.isFinite(x) || !Number.isFinite(y) || x < 0 || y < 0) {
      setStatus("X and Y must be zero or more.");
      return;
    }
    if (r > 0 && Number.isFinite(r)) {
      drawRegion(x, y, r);
      void pointAt({ x, y, r }, "Region");
    } else {
      void pointAt({ x, y }, "Point");
    }
  });
})();
