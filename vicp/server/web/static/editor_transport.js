/* Transport bar + command palette shared by the Screening and Edit editor pages.
   Vanilla JS, no build step: talks to /api/editors/state/transport and /api/editors/commands/search. */
(() => {
  const bar = document.getElementById("transport-bar");
  if (!bar) return;

  const api = bar.dataset.apiBase || "/api/editors";
  const playBtn = document.getElementById("transport-play");
  const pauseBtn = document.getElementById("transport-pause");
  const scrubber = document.getElementById("transport-scrubber");
  const positionOut = document.getElementById("transport-position");
  const rateSelect = document.getElementById("transport-rate");
  const toastEl = document.getElementById("transport-toast");
  const palette = document.getElementById("command-palette");
  const paletteOpen = document.getElementById("command-palette-open");
  const paletteInput = document.getElementById("command-palette-input");
  const paletteResults = document.getElementById("command-palette-results");

  let durationF = Number.parseInt(bar.dataset.durationF || "300", 10) || 300;
  let state = { playing: false, position_f: 0, duration_f: durationF, rate: 1 };
  let toastTimer = 0;
  let searchTimer = 0;
  let lastFocus = null;
  let commands = [];

  function toast(message) {
    if (!toastEl) return;
    toastEl.textContent = message;
    window.clearTimeout(toastTimer);
    toastTimer = window.setTimeout(() => {
      toastEl.textContent = "";
    }, 4000);
  }

  function setExpanded(expanded) {
    paletteOpen?.setAttribute("aria-expanded", String(expanded));
    paletteInput?.setAttribute("aria-expanded", String(expanded));
  }

  function applyState(next) {
    if (!next || !next.transport) return;
    state = next.transport;
    durationF = state.duration_f;
    if (scrubber) {
      scrubber.max = String(durationF);
      scrubber.value = String(state.position_f);
    }
    if (positionOut) positionOut.textContent = `${state.position_f} / ${durationF}`;
    if (rateSelect) rateSelect.value = String(state.rate);
    toast(`${state.playing ? "Playing" : "Paused"} · frame ${state.position_f} / ${durationF} · ${state.rate}×`);
  }

  async function transport(action, extra) {
    const body = { duration_f: durationF, ...extra };
    try {
      const response = await fetch(`${api}/state/transport?action=${encodeURIComponent(action)}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      if (!response.ok) {
        toast(`Transport error: HTTP ${response.status}`);
        return null;
      }
      const next = await response.json();
      applyState(next);
      return next;
    } catch (error) {
      toast(`Transport error: ${error}`);
      return null;
    }
  }

  function render() {
    if (!paletteResults) return;
    paletteResults.replaceChildren();
    if (!commands.length) {
      const empty = document.createElement("p");
      empty.className = "text-sm opacity-60 px-2 py-1";
      empty.textContent = "No commands match.";
      paletteResults.append(empty);
      return;
    }
    const groups = new Map();
    for (const command of commands) {
      if (!groups.has(command.category)) groups.set(command.category, []);
      groups.get(command.category).push(command);
    }
    for (const [category, items] of groups) {
      const group = document.createElement("div");
      group.setAttribute("role", "group");
      group.setAttribute("aria-label", category);
      const heading = document.createElement("h3");
      heading.className = "text-[10px] uppercase tracking-wide opacity-60 px-2 py-1";
      heading.textContent = category;
      group.append(heading);
      for (const command of items) {
        const option = document.createElement("button");
        option.type = "button";
        option.setAttribute("role", "option");
        option.className =
          "w-full rounded px-2 py-1 text-sm text-left flex justify-between gap-2 hover:bg-base-200 focus:bg-base-200";
        const label = document.createElement("span");
        label.textContent = command.label;
        option.append(label);
        if (command.shortcut) {
          const shortcut = document.createElement("kbd");
          shortcut.className = "kbd kbd-xs";
          shortcut.textContent = command.shortcut;
          option.append(shortcut);
        }
        option.addEventListener("click", () => run(command));
        group.append(option);
      }
      paletteResults.append(group);
    }
  }

  async function loadCommands(query) {
    try {
      const response = await fetch(`${api}/commands/search?q=${encodeURIComponent(query)}`);
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const data = await response.json();
      commands = data.commands || [];
    } catch {
      commands = [];
    }
    render();
  }

  function openPalette() {
    if (!palette) return;
    lastFocus = document.activeElement;
    palette.hidden = false;
    palette.classList.remove("hidden");
    setExpanded(true);
    if (paletteInput) {
      paletteInput.value = "";
      paletteInput.focus();
    }
    void loadCommands("");
  }

  function closePalette() {
    if (!palette || palette.hidden) return;
    palette.hidden = true;
    palette.classList.add("hidden");
    setExpanded(false);
    if (lastFocus instanceof HTMLElement) lastFocus.focus();
  }

  function run(command) {
    if (command.id === "play" || command.id === "pause") void transport(command.id);
    else if (command.id === "seek") scrubber?.focus();
    else toast(`${command.label}: not wired on this page yet`);
    closePalette();
  }

  playBtn?.addEventListener("click", () => void transport("play"));
  pauseBtn?.addEventListener("click", () => void transport("pause"));
  scrubber?.addEventListener("input", () => {
    if (positionOut) positionOut.textContent = `${scrubber.value} / ${durationF}`;
  });
  scrubber?.addEventListener("change", () =>
    void transport("seek", { frame: Number.parseInt(scrubber.value, 10) }),
  );
  rateSelect?.addEventListener("change", () => void transport("rate", { rate: Number.parseFloat(rateSelect.value) }));

  paletteOpen?.addEventListener("click", openPalette);
  paletteInput?.addEventListener("input", () => {
    window.clearTimeout(searchTimer);
    searchTimer = window.setTimeout(() => void loadCommands(paletteInput.value), 120);
  });
  paletteInput?.addEventListener("keydown", (event) => {
    if (event.key === "Escape") {
      event.preventDefault();
      closePalette();
    } else if (event.key === "Enter" && commands.length) {
      event.preventDefault();
      run(commands[0]);
    } else if (event.key === "ArrowDown") {
      event.preventDefault();
      paletteResults?.querySelector("button")?.focus();
    }
  });
  paletteResults?.addEventListener("keydown", (event) => {
    const options = [...paletteResults.querySelectorAll("button[role='option']")];
    const index = options.indexOf(document.activeElement);
    if (event.key === "ArrowDown") {
      event.preventDefault();
      (options[index + 1] || options[0])?.focus();
    } else if (event.key === "ArrowUp") {
      event.preventDefault();
      (index <= 0 ? paletteInput : options[index - 1])?.focus();
    } else if (event.key === "Escape") {
      event.preventDefault();
      closePalette();
    }
  });
  palette?.addEventListener("click", (event) => {
    if (event.target === palette) closePalette();
  });
  document.addEventListener("keydown", (event) => {
    if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "k") {
      event.preventDefault();
      if (palette?.hidden) openPalette();
      else closePalette();
    } else if (event.key === "Escape") {
      closePalette();
    }
  });

  // Hook for the surrounding page once it has a real timeline to drive.
  window.vicpTransport = {
    setDuration(frames) {
      durationF = Math.max(0, Number(frames) || 0);
      if (scrubber) scrubber.max = String(durationF);
    },
    seek(frame) {
      return transport("seek", { frame: Math.max(0, Number(frame) || 0) });
    },
    state() {
      return { ...state };
    },
  };
})();
