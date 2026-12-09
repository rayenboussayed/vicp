/* Preview player for the Screening editor page.
   Steps a stored timeline frame by frame through /api/editors/preview/frame
   while playing, at the page fps (data-fps) times the transport's rate. Frames
   are fetched one at a time: a slow route shows the buffering chip instead of
   stacking requests, and a missing frame draws a placeholder, never an error. */
(() => {
  const root = document.getElementById("preview-player");
  if (!root) return;

  const sessionInput = document.getElementById("player-session");
  const timelineInput = document.getElementById("player-timeline");
  const canvas = document.getElementById("player-canvas");
  const playBtn = document.getElementById("player-play");
  const bufferingEl = document.getElementById("player-buffering");
  const statusEl = document.getElementById("player-status");
  const ctx = canvas instanceof HTMLCanvasElement ? canvas.getContext("2d") : null;
  if (!sessionInput || !canvas || !ctx || !playBtn) return;

  const api = root.dataset.apiBase || "/api/editors";
  const fps = Math.max(1, Number(root.dataset.fps) || 30);
  const frameWidth = Math.max(64, Math.min(3840, Number(root.dataset.width) || canvas.width || 640));

  let frame = 0;
  let playing = false;
  let rafId = 0;
  let lastTick = 0;
  let busy = false;
  let queued = null;

  // Prefill the session from ?session_id= so the page can be opened from a link.
  const fromUrl = new URLSearchParams(window.location.search).get("session_id");
  if (fromUrl && !sessionInput.value) sessionInput.value = fromUrl;

  function rate() {
    const state = window.vicpTransport?.state?.() || {};
    return Math.max(0.25, Number(state.rate) || 1);
  }

  function status(message) {
    if (statusEl) statusEl.textContent = message;
  }

  function setBuffering(on) {
    if (bufferingEl) bufferingEl.hidden = !on;
  }

  function setPlaying(on) {
    playing = Boolean(on);
    playBtn.setAttribute("aria-pressed", String(playing));
    playBtn.setAttribute("aria-label", playing ? "Pause preview" : "Play preview");
    playBtn.textContent = playing ? "Pause" : "Play";
    if (playing) {
      lastTick = 0;
      rafId = window.requestAnimationFrame(loop);
    } else if (rafId) {
      window.cancelAnimationFrame(rafId);
      rafId = 0;
    }
  }

  function placeholder(message) {
    ctx.fillStyle = "#000";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.fillStyle = "#9aa4b2";
    ctx.font = "14px sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(message, canvas.width / 2, canvas.height / 2);
    ctx.textAlign = "start";
    ctx.textBaseline = "alphabetic";
  }

  function draw(image) {
    ctx.fillStyle = "#000";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    const scale = Math.min(canvas.width / image.width, canvas.height / image.height);
    const w = image.width * scale;
    const h = image.height * scale;
    ctx.drawImage(image, (canvas.width - w) / 2, (canvas.height - h) / 2, w, h);
  }

  function loadImage(blob) {
    return new Promise((resolve, reject) => {
      const url = URL.createObjectURL(blob);
      const image = new Image();
      image.onload = () => {
        URL.revokeObjectURL(url);
        resolve(image);
      };
      image.onerror = () => {
        URL.revokeObjectURL(url);
        reject(new Error("unreadable frame"));
      };
      image.src = url;
    });
  }

  async function showFrame(target) {
    if (busy) {
      queued = target;
      return;
    }
    busy = true;
    setBuffering(true);
    try {
      const url = new URL(`${api}/preview/frame`, window.location.origin);
      url.searchParams.set("session_id", sessionInput.value.trim());
      url.searchParams.set("timeline", timelineInput?.value.trim() || "main");
      url.searchParams.set("frame", String(target));
      url.searchParams.set("width", String(frameWidth));
      const response = await fetch(url);
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const blob = await response.blob();
      if (!blob.size) throw new Error("empty frame");
      draw(await loadImage(blob));
      frame = target;
      status(`Frame ${frame}`);
    } catch (error) {
      placeholder("No preview frame");
      status(`No preview frame (${error.message})`);
      setPlaying(false);
    } finally {
      busy = false;
      setBuffering(false);
      const next = queued;
      queued = null;
      if (next !== null && playing) void showFrame(next);
    }
  }

  function loop(now) {
    if (!playing) return;
    const interval = 1000 / (fps * rate());
    if (!lastTick) lastTick = now;
    if (now - lastTick >= interval) {
      lastTick += interval * Math.floor((now - lastTick) / interval);
      void showFrame(frame + 1);
    }
    rafId = window.requestAnimationFrame(loop);
  }

  function step(delta) {
    setPlaying(false);
    void showFrame(Math.max(0, frame + delta));
  }

  playBtn.addEventListener("click", () => {
    if (playing) {
      setPlaying(false);
      return;
    }
    if (!sessionInput.value.trim()) {
      status("Paste a session id to preview its timeline.");
      sessionInput.focus();
      return;
    }
    setPlaying(true);
  });

  canvas.addEventListener("keydown", (event) => {
    if (event.key === " " || event.key === "Spacebar") {
      event.preventDefault();
      playBtn.click();
    } else if (event.key === "ArrowRight") {
      event.preventDefault();
      step(1);
    } else if (event.key === "ArrowLeft") {
      event.preventDefault();
      step(-1);
    }
  });

  for (const input of [sessionInput, timelineInput]) {
    input?.addEventListener("change", () => {
      setPlaying(false);
      frame = 0;
      void showFrame(0);
    });
  }

  placeholder("No frame loaded");
  status(`Frame 0 · ${fps} fps`);
})();
