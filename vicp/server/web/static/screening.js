/* Scenes panel + clip inspector for the Screening editor page.
   Vanilla JS, no build step: talks to /api/editors/state/scenes and /api/editors/state/select,
   and follows the shared transport bar (editor_transport.js) without modifying it. */
(() => {
  const bar = document.getElementById("transport-bar");
  if (!bar) return;

  const api = bar.dataset.apiBase || "/api/editors";
  const sceneList = document.getElementById("scene-list");
  const scenesEmpty = document.getElementById("scenes-empty");
  const refreshBtn = document.getElementById("scenes-refresh");
  const statusEl = document.getElementById("screening-status");
  const fields = {
    scene: document.getElementById("inspector-scene"),
    clips: document.getElementById("inspector-clips"),
    layers: document.getElementById("inspector-layers"),
    position: document.getElementById("inspector-position"),
    rate: document.getElementById("inspector-rate"),
    playing: document.getElementById("inspector-playing"),
  };
  const scrubber = document.getElementById("transport-scrubber");
  const positionOut = document.getElementById("transport-position");
  const rateSelect = document.getElementById("transport-rate");

  let scenes = [];
  let selection = { scene_id: null, clip_ids: [], layer_ids: [] };
  let statusTimer = 0;

  function status(message) {
    if (!statusEl) return;
    statusEl.textContent = message;
    window.clearTimeout(statusTimer);
    statusTimer = window.setTimeout(() => {
      statusEl.textContent = "";
    }, 4000);
  }

  function durationF() {
    return Math.max(0, Number.parseInt(scrubber?.max || "0", 10) || 0);
  }

  function transportSnapshot() {
    const state = window.vicpTransport?.state?.() || {};
    return {
      position_f: Math.max(0, Number.parseInt(scrubber?.value || "0", 10) || 0),
      duration_f: durationF(),
      rate: Number(state.rate) || Number(rateSelect?.value) || 1,
      playing: Boolean(state.playing),
    };
  }

  function renderInspector() {
    const { position_f, duration_f, rate, playing } = transportSnapshot();
    if (fields.scene) fields.scene.textContent = selection.scene_id || "–";
    if (fields.clips) fields.clips.textContent = selection.clip_ids.length ? selection.clip_ids.join(", ") : "–";
    if (fields.layers) fields.layers.textContent = selection.layer_ids.length ? selection.layer_ids.join(", ") : "–";
    if (fields.position) fields.position.textContent = `${position_f} / ${duration_f} frames`;
    if (fields.rate) fields.rate.textContent = `${rate}×`;
    if (fields.playing) fields.playing.textContent = playing ? "yes" : "no";
  }

  function renderScenes() {
    if (!sceneList) return;
    sceneList.replaceChildren();
    if (scenesEmpty) scenesEmpty.hidden = scenes.length > 0;
    const focusIndex = Math.max(
      0,
      scenes.findIndex((scene) => scene.scene_id === selection.scene_id),
    );
    scenes.forEach((scene, index) => {
      const option = document.createElement("li");
      option.setAttribute("role", "option");
      option.tabIndex = index === focusIndex ? 0 : -1;
      option.dataset.sceneId = scene.scene_id;
      const selected = scene.scene_id === selection.scene_id;
      option.setAttribute("aria-selected", String(selected));
      option.className = selected
        ? "rounded px-2 py-1 cursor-pointer text-sm bg-primary text-primary-content"
        : "rounded px-2 py-1 cursor-pointer text-sm hover:bg-base-200";
      const name = document.createElement("span");
      name.textContent = scene.label || scene.scene_id;
      option.append(name);
      const count = Array.isArray(scene.clip_ids) ? scene.clip_ids.length : 0;
      const meta = document.createElement("span");
      meta.className = "ml-2 text-xs opacity-70";
      meta.textContent = `${count} clip${count === 1 ? "" : "s"}`;
      option.append(meta);
      option.addEventListener("click", () => void selectScene(scene));
      sceneList.append(option);
    });
  }

  function clearStaleSelection() {
    if (scenes.some((scene) => scene.scene_id === selection.scene_id)) return;
    selection = { scene_id: null, clip_ids: [], layer_ids: [] };
  }

  async function loadScenes() {
    try {
      const response = await fetch(`${api}/state/scenes`);
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const data = await response.json();
      scenes = Array.isArray(data.scenes) ? data.scenes : [];
    } catch (error) {
      scenes = [];
      status(`Could not load scenes (${error}).`);
    }
    clearStaleSelection();
    renderScenes();
    renderInspector();
  }

  async function selectScene(scene) {
    const body = { duration_f: durationF(), scene_id: scene.scene_id };
    if (Array.isArray(scene.clip_ids) && scene.clip_ids.length) body.clip_ids = scene.clip_ids;
    try {
      const response = await fetch(`${api}/state/select`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const data = await response.json();
      selection = data.selection || { scene_id: scene.scene_id, clip_ids: scene.clip_ids || [], layer_ids: [] };
      status(`Selected ${scene.label || scene.scene_id}.`);
    } catch (error) {
      selection = { scene_id: scene.scene_id, clip_ids: scene.clip_ids || [], layer_ids: [] };
      status(`Could not select ${scene.scene_id} (${error}); showing the local pick.`);
    }
    renderScenes();
    renderInspector();
  }

  function scenesFromTimeline(timeline) {
    const byTrack = new Map();
    for (const clip of timeline?.clips || []) {
      const track = Number(clip.track) || 0;
      if (!byTrack.has(track)) byTrack.set(track, []);
      byTrack.get(track).push(clip);
    }
    return [...byTrack.entries()].map(([track, clips]) => {
      const times = clips.map((clip) => Number(clip.at) || 0);
      return {
        scene_id: `track-${track}`,
        label: `Track ${track + 1}`,
        start_s: Math.min(...times),
        end_s: Math.max(...times),
        clip_ids: clips.map((clip) => clip.clip_id).filter((id) => typeof id === "string" && id),
      };
    });
  }

  async function syncTimelineScenes(timeline) {
    const next = scenesFromTimeline(timeline);
    try {
      const response = await fetch(`${api}/state/scenes`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ scenes: next }),
      });
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const data = await response.json();
      scenes = Array.isArray(data.scenes) ? data.scenes : next;
      status(`Mirrored ${scenes.length} timeline track${scenes.length === 1 ? "" : "s"} as scenes.`);
    } catch (error) {
      scenes = next;
      status(`Could not save scenes (${error}).`);
    }
    clearStaleSelection();
    renderScenes();
    renderInspector();
  }

  sceneList?.addEventListener("keydown", (event) => {
    const options = [...sceneList.querySelectorAll("[role='option']")];
    const index = options.indexOf(document.activeElement);
    if (event.key === "ArrowDown" || event.key === "ArrowUp") {
      event.preventDefault();
      const step = event.key === "ArrowDown" ? 1 : -1;
      const next = options[(index + step + options.length) % options.length];
      if (next) {
        for (const option of options) option.tabIndex = -1;
        next.tabIndex = 0;
        next.focus();
      }
    } else if ((event.key === "Enter" || event.key === " ") && index >= 0) {
      event.preventDefault();
      const scene = scenes[index];
      if (scene) void selectScene(scene);
    }
  });

  refreshBtn?.addEventListener("click", () => void loadScenes());
  document.addEventListener("screening:timeline", (event) => {
    void syncTimelineScenes(event.detail);
  });

  // The transport bar is the source of truth for the playhead: follow it live while
  // scrubbing, and through its rendered position whenever a server response lands.
  scrubber?.addEventListener("input", renderInspector);
  scrubber?.addEventListener("change", renderInspector);
  rateSelect?.addEventListener("change", renderInspector);
  if (positionOut) {
    new MutationObserver(renderInspector).observe(positionOut, {
      childList: true,
      characterData: true,
      subtree: true,
    });
  }

  void loadScenes();
  renderInspector();
})();
