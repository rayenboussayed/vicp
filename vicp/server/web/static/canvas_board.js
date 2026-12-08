/* Canvas planning board: draggable nodes, port-to-port wires, a node palette and
   composition validation. Vanilla JS, no build step.

   The board lives in localStorage (positions, wires, text, in/out frames) and the
   Save button also writes a snapshot through the editors autosave endpoint.
   Validate posts the board to POST /api/editors/canvas/validate and shows every
   issue inline on the node it belongs to. */
(() => {
  "use strict";

  const board = document.getElementById("board");
  const wiresSvg = document.getElementById("wires");
  if (!board || !wiresSvg) return;

  const SVG_NS = "http://www.w3.org/2000/svg";
  const STORAGE_KEY = "vicp_canvas_board_v2";
  const SNAPSHOT_KIND = "vicp-canvas-board";
  const KINDS = ["note", "image", "clip", "voice"];
  const COLORS = { note: "#f2b33d", image: "#57b4ad", clip: "#7ba7e0", voice: "#e5566f" };
  const NODE_WIDTH = 200;
  const API_BASE = board.dataset.apiBase || "/api/editors";

  const statusEl = document.getElementById("board-status");
  const outputEl = document.getElementById("out");
  const validateBtn = document.getElementById("board-validate");
  const clearBtn = document.getElementById("board-clear");
  const saveBtn = document.getElementById("board-save");

  const nodes = [];
  const wires = [];
  let nodeSeq = 1;
  let wireSeq = 1;
  let pending = null; // the output port waiting for an input: { node }
  let saveTimer = 0;
  let loading = false;

  const findNode = (id) => nodes.find((node) => node.id === id) || null;

  function setStatus(message, tone = "") {
    if (!statusEl) return;
    statusEl.textContent = message;
    statusEl.dataset.tone = tone;
  }

  function boardMeta() {
    const int = (value, fallback) => Number.parseInt(value || "", 10) || fallback;
    return {
      width: int(board.dataset.width, 1920),
      height: int(board.dataset.height, 1080),
      fps: int(board.dataset.fps, 30),
    };
  }

  function nextPosition() {
    const step = (nodes.length % 6) * 24;
    return { x: 24 + step, y: 24 + step };
  }

  function clampPosition(node, x, y) {
    const maxX = Math.max(0, board.clientWidth - node.el.offsetWidth);
    const maxY = Math.max(0, board.clientHeight - node.el.offsetHeight);
    return {
      x: Math.round(Math.min(Math.max(0, x), maxX)),
      y: Math.round(Math.min(Math.max(0, y), maxY)),
    };
  }

  function moveNode(node, x, y) {
    const position = clampPosition(node, x, y);
    node.x = position.x;
    node.y = position.y;
    node.el.style.left = `${node.x}px`;
    node.el.style.top = `${node.y}px`;
    drawWires();
    schedulePersist();
  }

  // ------------------------------------------------------------------ nodes

  function addNode(kind, options = {}) {
    const safeKind = KINDS.includes(kind) ? kind : "note";
    const id = `n${nodeSeq++}`;
    const position = options.position || nextPosition();
    const card = document.createElement("div");
    card.className = "canvas-node absolute rounded-lg border border-base-300 bg-base-200 p-2 text-xs select-none";
    card.style.width = `${NODE_WIDTH}px`;
    card.style.left = `${position.x}px`;
    card.style.top = `${position.y}px`;
    card.style.borderLeft = `4px solid ${COLORS[safeKind]}`;
    card.dataset.nodeId = id;
    card.setAttribute("role", "button");
    card.setAttribute("tabindex", "0");
    card.setAttribute("aria-keyshortcuts", "ArrowUp ArrowDown ArrowLeft ArrowRight Delete");
    card.setAttribute("aria-label", `${safeKind} node ${id}. Drag to move, use the arrow keys, Delete removes it.`);
    card.innerHTML = `
      <div class="flex items-center justify-between gap-1">
        <b class="uppercase tracking-wide">${safeKind}</b>
        <button type="button" class="node-remove btn btn-ghost btn-xs px-1" aria-label="Remove ${safeKind} node ${id}">×</button>
      </div>
      <input type="text" class="node-text input input-xs input-bordered mt-1 w-full" placeholder="${safeKind}…" aria-label="${safeKind} text">
      <div class="mt-1 flex items-center gap-2 text-[10px] uppercase opacity-70">
        <label class="flex items-center gap-1">In
          <input type="number" class="node-start input input-xs input-bordered w-16" value="0" step="1" aria-label="Start frame">
        </label>
        <label class="flex items-center gap-1">Out
          <input type="number" class="node-end input input-xs input-bordered w-16" value="30" step="1" aria-label="End frame">
        </label>
      </div>
      <ul class="node-issues mt-1 space-y-0.5" aria-live="polite"></ul>
      <button type="button" class="port port-in" aria-label="Input port of ${safeKind} node ${id}" title="Input port"></button>
      <button type="button" class="port port-out" aria-label="Output port of ${safeKind} node ${id}" title="Output port"></button>
    `;

    const node = {
      id,
      kind: safeKind,
      x: position.x,
      y: position.y,
      el: card,
      textInput: card.querySelector(".node-text"),
      startInput: card.querySelector(".node-start"),
      endInput: card.querySelector(".node-end"),
      issuesEl: card.querySelector(".node-issues"),
      inPort: card.querySelector(".port-in"),
      outPort: card.querySelector(".port-out"),
    };

    card.querySelector(".node-remove").addEventListener("click", () => removeNode(node));
    node.inPort.addEventListener("click", () => activatePort(node, "in"));
    node.outPort.addEventListener("click", () => activatePort(node, "out"));
    for (const input of [node.textInput, node.startInput, node.endInput]) {
      input.addEventListener("input", schedulePersist);
    }

    board.append(card);
    nodes.push(node);
    makeDraggable(node);
    moveNode(node, position.x, position.y);
    return node;
  }

  function removeNode(node) {
    for (let i = wires.length - 1; i >= 0; i -= 1) {
      if (wires[i].source === node.id || wires[i].target === node.id) wires.splice(i, 1);
    }
    node.el.remove();
    const index = nodes.indexOf(node);
    if (index >= 0) nodes.splice(index, 1);
    if (pending && pending.node === node) clearPending();
    drawWires();
    persist();
  }

  function makeDraggable(node) {
    let dragging = false;
    let startX = 0;
    let startY = 0;
    let originX = 0;
    let originY = 0;

    node.el.addEventListener("pointerdown", (event) => {
      if (event.button !== 0 || event.target.closest("input, button, label, textarea, select")) return;
      dragging = true;
      startX = event.clientX;
      startY = event.clientY;
      originX = node.x;
      originY = node.y;
      node.el.setPointerCapture(event.pointerId);
      node.el.classList.add("dragging");
      node.el.focus();
      event.preventDefault();
    });

    node.el.addEventListener("pointermove", (event) => {
      if (!dragging) return;
      moveNode(node, originX + event.clientX - startX, originY + event.clientY - startY);
    });

    const endDrag = (event) => {
      if (!dragging) return;
      dragging = false;
      node.el.classList.remove("dragging");
      if (node.el.hasPointerCapture(event.pointerId)) node.el.releasePointerCapture(event.pointerId);
      persist();
    };
    node.el.addEventListener("pointerup", endDrag);
    node.el.addEventListener("pointercancel", endDrag);

    node.el.addEventListener("keydown", (event) => {
      if (event.target !== node.el) return;
      const step = event.shiftKey ? 1 : 10;
      const deltas = new Map([
        ["ArrowLeft", [-step, 0]],
        ["ArrowRight", [step, 0]],
        ["ArrowUp", [0, -step]],
        ["ArrowDown", [0, step]],
      ]);
      const delta = deltas.get(event.key);
      if (delta) {
        event.preventDefault();
        moveNode(node, node.x + delta[0], node.y + delta[1]);
        persist();
        return;
      }
      if (event.key === "Delete" || event.key === "Backspace") {
        event.preventDefault();
        removeNode(node);
        return;
      }
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        activatePort(node, "out");
      }
    });
  }

  // ------------------------------------------------------------------ wires

  function activatePort(node, direction) {
    if (direction === "out") {
      if (pending && pending.node === node) {
        clearPending();
        setStatus("Connection cancelled.");
        return;
      }
      setPending(node);
      return;
    }
    if (!pending) {
      setStatus("Pick an output port first, then an input port.", "warning");
      return;
    }
    if (pending.node === node) {
      setStatus("A node cannot connect to itself.", "warning");
      return;
    }
    const source = pending.node;
    const created = addWire(source, node);
    clearPending();
    setStatus(
      created ? `Connected ${source.id} → ${node.id}.` : `That connection already exists (${source.id} → ${node.id}).`,
      created ? "success" : "warning",
    );
  }

  function setPending(node) {
    clearPending();
    pending = { node };
    node.outPort.classList.add("port-pending");
    node.el.classList.add("port-source");
    setStatus(`Connecting from ${node.id}: pick an input port (Esc cancels).`, "info");
  }

  function clearPending() {
    if (!pending) return;
    pending.node.outPort.classList.remove("port-pending");
    pending.node.el.classList.remove("port-source");
    pending = null;
  }

  function addWire(source, target) {
    if (source.id === target.id) return null;
    if (wires.some((wire) => wire.source === source.id && wire.target === target.id)) return null;
    const wire = { id: `w${wireSeq++}`, source: source.id, target: target.id };
    wires.push(wire);
    drawWires();
    persist();
    return wire;
  }

  function removeWire(id) {
    const index = wires.findIndex((wire) => wire.id === id);
    if (index < 0) return;
    wires.splice(index, 1);
    drawWires();
    persist();
    setStatus("Connection deleted.");
  }

  function portCenter(port) {
    const boardRect = board.getBoundingClientRect();
    const portRect = port.getBoundingClientRect();
    return {
      x: portRect.left - boardRect.left + portRect.width / 2,
      y: portRect.top - boardRect.top + portRect.height / 2,
    };
  }

  function pathFor(a, b) {
    const bend = Math.max(40, Math.abs(b.x - a.x) / 2);
    return `M ${a.x} ${a.y} C ${a.x + bend} ${a.y}, ${b.x - bend} ${b.y}, ${b.x} ${b.y}`;
  }

  function drawWires() {
    const fragment = document.createDocumentFragment();
    for (const wire of wires) {
      const source = findNode(wire.source);
      const target = findNode(wire.target);
      if (!source || !target) continue;
      const d = pathFor(portCenter(source.outPort), portCenter(target.inPort));

      const group = document.createElementNS(SVG_NS, "g");
      group.dataset.wireId = wire.id;

      const hit = document.createElementNS(SVG_NS, "path");
      hit.setAttribute("d", d);
      hit.setAttribute("class", "wire-hit");
      hit.setAttribute("tabindex", "0");
      hit.setAttribute("role", "button");
      hit.setAttribute("aria-label", `Connection ${source.id} to ${target.id}. Click or press Enter to delete.`);

      const line = document.createElementNS(SVG_NS, "path");
      line.setAttribute("d", d);
      line.setAttribute("class", "wire-line");

      group.append(hit, line);
      fragment.append(group);
    }
    wiresSvg.replaceChildren(fragment);
  }

  wiresSvg.addEventListener("click", (event) => {
    const group = event.target.closest("g[data-wire-id]");
    if (group) removeWire(group.dataset.wireId);
  });

  wiresSvg.addEventListener("keydown", (event) => {
    if (event.key !== "Enter" && event.key !== " ") return;
    const group = event.target.closest("g[data-wire-id]");
    if (!group) return;
    event.preventDefault();
    removeWire(group.dataset.wireId);
  });

  // ------------------------------------------------------------- persistence

  function boardData() {
    return {
      version: 2,
      nodes: nodes.map((node) => ({
        id: node.id,
        kind: node.kind,
        x: node.x,
        y: node.y,
        text: node.textInput.value,
        start: node.startInput.value,
        end: node.endInput.value,
      })),
      wires: wires.map((wire) => ({ id: wire.id, source: wire.source, target: wire.target })),
    };
  }

  function persist() {
    window.clearTimeout(saveTimer);
    if (loading) return;
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(boardData()));
    } catch {
      /* storage can be full or disabled; the board still works in memory */
    }
  }

  function schedulePersist() {
    if (loading) return;
    window.clearTimeout(saveTimer);
    saveTimer = window.setTimeout(persist, 150);
  }

  function clearBoard() {
    for (const node of nodes.splice(0)) node.el.remove();
    wires.splice(0);
    clearPending();
    drawWires();
  }

  function loadData(data) {
    if (!data || typeof data !== "object" || !Array.isArray(data.nodes)) return false;
    clearBoard();
    const idMap = new Map();
    for (const saved of data.nodes) {
      const node = addNode(String(saved.kind || "note"), {
        position: { x: Number(saved.x) || 0, y: Number(saved.y) || 0 },
      });
      idMap.set(saved.id, node.id);
      node.textInput.value = typeof saved.text === "string" ? saved.text : "";
      if (saved.start !== undefined && saved.start !== null) node.startInput.value = saved.start;
      if (saved.end !== undefined && saved.end !== null) node.endInput.value = saved.end;
    }
    for (const saved of Array.isArray(data.wires) ? data.wires : []) {
      const source = findNode(idMap.get(saved.source));
      const target = findNode(idMap.get(saved.target));
      if (source && target) addWire(source, target);
    }
    drawWires();
    return true;
  }

  async function loadBoard() {
    loading = true;
    try {
      const raw = localStorage.getItem(STORAGE_KEY);
      if (raw) {
        try {
          if (loadData(JSON.parse(raw))) {
            setStatus("Board restored from this browser.");
            return;
          }
        } catch {
          /* malformed local state: fall through to the server snapshot */
        }
      }
      if (loadData(await restoreSnapshot())) setStatus("Board restored from the server snapshot.");
    } finally {
      loading = false;
    }
  }

  async function saveBoard() {
    const data = boardData();
    persist();
    if (outputEl) outputEl.textContent = JSON.stringify(data, null, 2);
    const snapshot = await saveSnapshot(data);
    setStatus(
      snapshot ? `Board saved (${snapshot.path}).` : "Board saved in this browser; the server snapshot was unavailable.",
      snapshot ? "success" : "warning",
    );
  }

  async function saveSnapshot(data) {
    try {
      const response = await fetch(`${API_BASE}/autosave/save`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ payload: { kind: SNAPSHOT_KIND, board: data }, label: "canvas-board" }),
      });
      return response.ok ? await response.json() : null;
    } catch {
      return null;
    }
  }

  async function restoreSnapshot() {
    try {
      const response = await fetch(`${API_BASE}/autosave/restore`, { method: "POST" });
      if (!response.ok) return null;
      const data = await response.json();
      const payload = data && data.payload ? data.payload : {};
      return payload.kind === SNAPSHOT_KIND && payload.board ? payload.board : null;
    } catch {
      return null;
    }
  }

  // -------------------------------------------------------------- validation

  function numberOrNull(value) {
    const trimmed = String(value).trim();
    if (!trimmed) return null;
    const number = Number(trimmed);
    return Number.isFinite(number) ? number : null;
  }

  function payloadForValidation() {
    const meta = boardMeta();
    return {
      width: meta.width,
      height: meta.height,
      fps: meta.fps,
      nodes: nodes.map((node) => ({
        id: node.id,
        kind: node.kind,
        start: numberOrNull(node.startInput.value),
        end: numberOrNull(node.endInput.value),
      })),
      wires: wires.map((wire) => ({ source: wire.source, target: wire.target })),
    };
  }

  function clearIssues() {
    for (const node of nodes) {
      node.el.classList.remove("node-invalid", "node-warning");
      node.issuesEl.replaceChildren();
    }
  }

  async function validateBoard() {
    clearIssues();
    if (validateBtn) validateBtn.disabled = true;
    setStatus("Validating…");
    try {
      const response = await fetch(`${API_BASE}/canvas/validate`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payloadForValidation()),
      });
      if (!response.ok) throw new Error(`${response.status} ${response.statusText}`);
      showIssues(await response.json());
    } catch (error) {
      setStatus(`Validation failed: ${error instanceof Error ? error.message : String(error)}`, "error");
    } finally {
      if (validateBtn) validateBtn.disabled = false;
    }
  }

  function showIssues(result) {
    const issues = Array.isArray(result.issues) ? result.issues : [];
    const boardLevel = [];
    let errors = 0;
    let warnings = 0;
    for (const issue of issues) {
      if (issue.severity === "error") errors += 1;
      else warnings += 1;
      const node = issue.node_id ? findNode(issue.node_id) : null;
      if (node) markIssue(node, issue);
      else boardLevel.push(issue);
    }
    const count = (n, word) => `${n} ${word}${n === 1 ? "" : "s"}`;
    let summary;
    if (!result.ok) summary = `${count(errors, "error")}, ${count(warnings, "warning")}.`;
    else if (warnings) summary = `Valid with ${count(warnings, "warning")}.`;
    else summary = "Board is valid.";
    const detail = boardLevel.map((issue) => `${issue.severity}: ${issue.message}`).join(" · ");
    setStatus(detail ? `${summary} ${detail}` : summary, result.ok ? (warnings ? "warning" : "success") : "error");
  }

  function markIssue(node, issue) {
    const isError = issue.severity === "error";
    node.el.classList.toggle("node-invalid", isError);
    node.el.classList.toggle("node-warning", !isError);
    const item = document.createElement("li");
    item.className = isError ? "issue-error" : "issue-warning";
    item.textContent = `${issue.severity}: ${issue.message}`;
    node.issuesEl.append(item);
  }

  // -------------------------------------------------------------------- init

  for (const button of document.querySelectorAll("[data-add-node]")) {
    button.addEventListener("click", () => addNode(button.dataset.addNode).textInput.focus());
  }
  validateBtn?.addEventListener("click", validateBoard);
  clearBtn?.addEventListener("click", () => {
    if (nodes.length && !window.confirm("Clear every node and connection on the board?")) return;
    clearBoard();
    persist();
    setStatus("Board cleared.");
  });
  saveBtn?.addEventListener("click", saveBoard);

  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && pending) {
      clearPending();
      setStatus("Connection cancelled.");
    }
  });

  document.addEventListener("click", (event) => {
    const target = event.target;
    if (pending && !(target instanceof Element && target.closest(".port"))) clearPending();
  });

  window.addEventListener("resize", () => {
    for (const node of nodes) moveNode(node, node.x, node.y);
    drawWires();
  });

  window.addEventListener("beforeunload", persist);

  loadBoard();
})();
