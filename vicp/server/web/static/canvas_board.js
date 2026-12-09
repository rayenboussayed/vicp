/* Canvas planning board: draggable nodes, port-to-port wires, a node palette,
   composition validation, per-node version snapshots, groups, a generate
   action that renders text/number/data nodes to a PNG and an apply action that
   turns the board into a timeline. Vanilla JS, no build step.

   The board lives in localStorage (positions, wires, text, in/out frames) and the
   Save button also writes a snapshot through the editors autosave endpoint.
   Validate posts the board to POST /api/editors/canvas/validate and shows every
   issue inline on the node it belongs to. Versions, groups and generation call the
   canvas endpoints in vicp/server/web/editors.py; that store is process-local.
   Apply to timeline posts the board to POST /api/editors/canvas/to-timeline (the
   canvas router in canvas_editor.py) and shows the resulting layer count. */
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
  const timelineBtn = document.getElementById("board-to-timeline");
  const clearBtn = document.getElementById("board-clear");
  const saveBtn = document.getElementById("board-save");
  const groupsLayer = document.getElementById("groups");
  const groupNameInput = document.getElementById("group-name");
  const groupBtn = document.getElementById("board-group");
  const detailsEmpty = document.getElementById("node-details-empty");
  const detailsBody = document.getElementById("node-details-body");
  const detailsId = document.getElementById("node-details-id");
  const detailsKind = document.getElementById("node-details-kind");
  const detailsVersions = document.getElementById("node-details-versions");
  const detailsAsset = document.getElementById("node-details-asset");
  const detailsImage = document.getElementById("node-details-image");
  const detailsStatus = document.getElementById("node-details-status");
  const detailsTimeline = document.getElementById("node-details-timeline");
  const versionsDrawer = document.getElementById("versions-drawer");
  const versionsClose = document.getElementById("versions-close");
  const versionsNodeEl = document.getElementById("versions-node");
  const versionsList = document.getElementById("versions-list");
  const versionsEmpty = document.getElementById("versions-empty");
  const versionsStatus = document.getElementById("versions-status");

  const nodes = [];
  const wires = [];
  const versionCounts = new Map(); // node id -> versions the server has saved
  let groups = []; // [{ name, node_ids }] from /canvas/groups
  let drawerNode = null; // the node whose versions the drawer lists
  let detailsNodeId = null; // the node the details panel is showing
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
    drawGroups();
    schedulePersist();
  }

  // ------------------------------------------------------------------ nodes

  function addNode(kind, options = {}) {
    const safeKind = KINDS.includes(kind) ? kind : "note";
    let id;
    if (options.id) {
      id = String(options.id);
      const match = /^n(\d+)$/.exec(id);
      if (match) nodeSeq = Math.max(nodeSeq, Number(match[1]) + 1);
    } else {
      id = `n${nodeSeq}`;
      nodeSeq += 1;
    }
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
        <span class="node-version-badge badge badge-xs badge-ghost" aria-label="Saved versions of ${safeKind} node ${id}">v0</span>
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
      <div class="mt-1 flex flex-wrap items-center gap-1">
        <button type="button" class="node-save btn btn-xs" aria-label="Save a version of ${safeKind} node ${id}">Save version</button>
        <button type="button" class="node-versions btn btn-xs" aria-label="Open versions of ${safeKind} node ${id}" aria-haspopup="dialog">Versions</button>
        <button type="button" class="node-generate btn btn-xs" aria-label="Generate an asset for ${safeKind} node ${id}">Generate</button>
        <label class="flex items-center gap-1 text-[10px] uppercase opacity-70">
          <input type="checkbox" class="node-group-check checkbox checkbox-xs" aria-label="Select ${safeKind} node ${id} for grouping">
          Group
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
      versionBadge: card.querySelector(".node-version-badge"),
      groupCheck: card.querySelector(".node-group-check"),
    };

    card.querySelector(".node-remove").addEventListener("click", () => removeNode(node));
    card.querySelector(".node-save").addEventListener("click", () => void saveVersion(node));
    card.querySelector(".node-versions").addEventListener("click", () => openVersions(node));
    card.querySelector(".node-generate").addEventListener("click", () => void generateNode(node));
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
    if (drawerNode === node) closeVersions();
    drawWires();
    drawGroups();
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

  function nodeData(node) {
    return {
      id: node.id,
      kind: node.kind,
      x: node.x,
      y: node.y,
      text: node.textInput.value,
      start: node.startInput.value,
      end: node.endInput.value,
    };
  }

  function boardData() {
    return {
      version: 2,
      nodes: nodes.map(nodeData),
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
    closeVersions();
    drawWires();
    drawGroups();
  }

  function loadData(data) {
    if (!data || typeof data !== "object" || !Array.isArray(data.nodes)) return false;
    clearBoard();
    const idMap = new Map();
    for (const saved of data.nodes) {
      const node = addNode(String(saved.kind || "note"), {
        id: saved.id,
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
    drawGroups();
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

  // -------------------------------------------- versions, groups and generate

  function messageOf(error) {
    return error instanceof Error ? error.message : String(error);
  }

  async function requestJSON(url, options) {
    const response = await fetch(url, options);
    if (!response.ok) throw new Error(`${response.status} ${response.statusText}`);
    return response.json();
  }

  // Only a PNG data URI from the generate endpoint ever reaches the <img>; anything else is dropped.
  function pngDataUri(value) {
    return typeof value === "string" && value.startsWith("data:image/png;base64,") ? value : "";
  }

  function showDetails(node, asset, message, imageUri = null) {
    if (detailsEmpty) detailsEmpty.hidden = true;
    if (detailsBody) detailsBody.hidden = false;
    if (detailsId) detailsId.textContent = node.id;
    if (detailsKind) detailsKind.textContent = node.kind;
    if (detailsVersions) detailsVersions.textContent = String(versionCounts.get(node.id) || 0);
    if (detailsAsset && (asset || detailsNodeId !== node.id)) detailsAsset.textContent = asset || "–";
    if (detailsImage) {
      const uri = pngDataUri(imageUri);
      if (uri) {
        detailsImage.src = uri;
        detailsImage.alt = `Generated ${node.kind} asset for node ${node.id}`;
        detailsImage.hidden = false;
      } else if (imageUri === "" || detailsNodeId !== node.id) {
        detailsImage.hidden = true;
        detailsImage.removeAttribute("src");
        detailsImage.alt = "";
      }
    }
    if (detailsStatus) detailsStatus.textContent = message || "";
    detailsNodeId = node.id;
  }

  function setVersionBadge(node, count) {
    versionCounts.set(node.id, count);
    if (!node.versionBadge) return;
    node.versionBadge.textContent = `v${count}`;
    node.versionBadge.setAttribute("aria-label", `Node ${node.id}: ${count} saved version${count === 1 ? "" : "s"}`);
  }

  async function saveVersion(node) {
    try {
      const saved = await requestJSON(`${API_BASE}/canvas/nodes/version`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ node_id: node.id, nodes: [nodeData(node)] }),
      });
      setVersionBadge(node, Number(saved.count) || 1);
      showDetails(node, undefined, `Saved version v${saved.version}.`);
      setStatus(`Saved version v${saved.version} of ${node.id}.`, "success");
    } catch (error) {
      setStatus(`Saving the version failed: ${messageOf(error)}`, "error");
    }
  }

  function openVersions(node) {
    drawerNode = node;
    if (versionsNodeEl) versionsNodeEl.textContent = `${node.kind} node ${node.id}`;
    if (versionsStatus) versionsStatus.textContent = "";
    if (versionsDrawer && !versionsDrawer.open) {
      if (typeof versionsDrawer.showModal === "function") versionsDrawer.showModal();
      else versionsDrawer.setAttribute("open", "");
    }
    void loadVersions(node);
  }

  function closeVersions() {
    drawerNode = null;
    if (!versionsDrawer) return;
    if (typeof versionsDrawer.close === "function") versionsDrawer.close();
    else versionsDrawer.removeAttribute("open");
  }

  async function loadVersions(node) {
    try {
      const data = await requestJSON(`${API_BASE}/canvas/nodes/versions?node_id=${encodeURIComponent(node.id)}`);
      const versions = Array.isArray(data.versions) ? data.versions : [];
      setVersionBadge(node, versions.length);
      renderVersions(node, versions);
    } catch (error) {
      if (versionsStatus) versionsStatus.textContent = `Loading versions failed: ${messageOf(error)}`;
    }
  }

  function renderVersions(node, versions) {
    if (versionsList) versionsList.replaceChildren(...versions.map((version) => versionRow(node, version)));
    if (versionsEmpty) versionsEmpty.hidden = versions.length > 0;
  }

  function versionRow(node, version) {
    const item = document.createElement("li");
    item.className = "flex items-center justify-between gap-2 rounded border border-base-300 p-2";
    const saved = Array.isArray(version.nodes) ? version.nodes : [];
    const label = document.createElement("span");
    label.textContent = `v${version.version} · ${saved.length} node${saved.length === 1 ? "" : "s"}`;
    const restore = document.createElement("button");
    restore.type = "button";
    restore.className = "btn btn-xs";
    restore.textContent = "Restore";
    restore.setAttribute("aria-label", `Restore version ${version.version} of node ${node.id}`);
    restore.addEventListener("click", () => restoreVersion(node, version));
    item.append(label, restore);
    return item;
  }

  function restoreVersion(node, version) {
    const saved = Array.isArray(version.nodes) ? version.nodes : [];
    if (!saved.length) {
      if (versionsStatus) versionsStatus.textContent = "That version has no node data.";
      return;
    }
    for (const data of saved) {
      const target = findNode(String(data.id)) || (String(data.id) === node.id ? node : null);
      if (!target) continue;
      if (typeof data.text === "string") target.textInput.value = data.text;
      if (data.start !== undefined && data.start !== null) target.startInput.value = data.start;
      if (data.end !== undefined && data.end !== null) target.endInput.value = data.end;
      const x = Number(data.x);
      const y = Number(data.y);
      if (Number.isFinite(x) && Number.isFinite(y)) moveNode(target, x, y);
    }
    persist();
    if (versionsStatus) versionsStatus.textContent = `Restored v${version.version}.`;
    setStatus(`Restored version v${version.version} of ${node.id}.`, "success");
  }

  async function refreshVersionBadges() {
    await Promise.all(
      nodes.map(async (node) => {
        try {
          const data = await requestJSON(`${API_BASE}/canvas/nodes/versions?node_id=${encodeURIComponent(node.id)}`);
          setVersionBadge(node, Array.isArray(data.versions) ? data.versions.length : 0);
        } catch {
          /* keep the badge at its last value */
        }
      }),
    );
  }

  function drawGroups() {
    if (!groupsLayer) return;
    const fragment = document.createDocumentFragment();
    for (const group of groups) {
      const members = (Array.isArray(group.node_ids) ? group.node_ids : [])
        .map((id) => findNode(String(id)))
        .filter(Boolean);
      if (!members.length) continue;
      const pad = 12;
      const top = Math.max(0, Math.min(...members.map((member) => member.y)) - pad - 16);
      const left = Math.min(...members.map((member) => member.x)) - pad;
      const right = Math.max(...members.map((member) => member.x + member.el.offsetWidth)) + pad;
      const bottom = Math.max(...members.map((member) => member.y + member.el.offsetHeight)) + pad;
      const box = document.createElement("div");
      box.className = "group-box";
      box.style.left = `${left}px`;
      box.style.top = `${top}px`;
      box.style.width = `${right - left}px`;
      box.style.height = `${bottom - top}px`;
      box.setAttribute("role", "note");
      box.setAttribute("aria-label", `Group ${group.name}: ${members.map((member) => member.id).join(", ")}`);
      const label = document.createElement("span");
      label.className = "group-label";
      label.textContent = group.name;
      box.append(label);
      fragment.append(box);
    }
    groupsLayer.replaceChildren(fragment);
  }

  async function refreshGroups() {
    try {
      const data = await requestJSON(`${API_BASE}/canvas/groups`);
      groups = Array.isArray(data.groups) ? data.groups : [];
    } catch {
      groups = [];
    }
    drawGroups();
  }

  async function groupSelected() {
    const name = (groupNameInput ? groupNameInput.value : "").trim();
    const selected = nodes.filter((node) => node.groupCheck && node.groupCheck.checked).map((node) => node.id);
    if (!name) {
      setStatus("Name the group first.", "warning");
      if (groupNameInput) groupNameInput.focus();
      return;
    }
    if (!selected.length) {
      setStatus("Tick at least one node to group.", "warning");
      return;
    }
    try {
      await requestJSON(`${API_BASE}/canvas/groups`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name, node_ids: selected }),
      });
      if (groupNameInput) groupNameInput.value = "";
      for (const node of nodes) if (node.groupCheck) node.groupCheck.checked = false;
      await refreshGroups();
      setStatus(`Grouped ${selected.length} node${selected.length === 1 ? "" : "s"} as "${name}".`, "success");
    } catch (error) {
      setStatus(`Grouping failed: ${messageOf(error)}`, "error");
    }
  }

  async function generateNode(node) {
    try {
      const result = await requestJSON(`${API_BASE}/canvas/generate`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ node_id: node.id, kind: node.kind, nodes: [nodeData(node)] }),
      });
      const note = result.dry_run ? `Dry run: ${result.error || "this node kind has no renderer yet."}` : "";
      showDetails(node, String(result.asset || ""), note, result.dry_run ? "" : result.data_uri);
      setStatus(`Generated ${result.asset} for ${node.id}${result.dry_run ? " (dry run)" : ""}.`, "success");
    } catch (error) {
      setStatus(`Generation failed: ${messageOf(error)}`, "error");
    }
  }

  // -------------------------------------------------------- board to timeline

  function payloadForTimeline() {
    const meta = boardMeta();
    return {
      width: meta.width,
      height: meta.height,
      fps: meta.fps,
      nodes: nodes.map(nodeData),
      wires: wires.map((wire) => ({ source: wire.source, target: wire.target })),
    };
  }

  async function applyToTimeline() {
    if (timelineBtn) timelineBtn.disabled = true;
    setStatus("Applying the board to a timeline…");
    try {
      const result = await requestJSON(`${API_BASE}/canvas/to-timeline`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payloadForTimeline()),
      });
      const layers =
        result && result.timeline && Array.isArray(result.timeline.layers) ? result.timeline.layers.length : 0;
      const errors = result && Array.isArray(result.errors) ? result.errors : [];
      const count = (n, word) => `${n} ${word}${n === 1 ? "" : "s"}`;
      const summary = `Timeline: ${count(layers, "layer")}${errors.length ? `, ${count(errors, "error")}` : ""}.`;
      if (detailsTimeline) detailsTimeline.textContent = summary;
      if (outputEl) outputEl.textContent = JSON.stringify(result, null, 2);
      setStatus(errors.length ? `${summary} ${errors.join(" · ")}` : summary, errors.length ? "warning" : "success");
    } catch (error) {
      setStatus(`Applying the board to a timeline failed: ${messageOf(error)}`, "error");
    } finally {
      if (timelineBtn) timelineBtn.disabled = false;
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
      const options = {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payloadForValidation()),
      };
      showIssues(await requestJSON(`${API_BASE}/canvas/validate`, options));
    } catch (error) {
      setStatus(`Validation failed: ${messageOf(error)}`, "error");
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
  timelineBtn?.addEventListener("click", () => void applyToTimeline());
  clearBtn?.addEventListener("click", () => {
    if (nodes.length && !window.confirm("Clear every node and connection on the board?")) return;
    clearBoard();
    persist();
    setStatus("Board cleared.");
  });
  saveBtn?.addEventListener("click", saveBoard);
  groupBtn?.addEventListener("click", () => void groupSelected());
  versionsClose?.addEventListener("click", closeVersions);
  versionsDrawer?.addEventListener("close", () => {
    drawerNode = null;
  });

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
    drawGroups();
  });

  window.addEventListener("beforeunload", persist);

  loadBoard().then(() => {
    void refreshGroups();
    void refreshVersionBadges();
  });
})();
