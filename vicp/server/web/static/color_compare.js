/* Color compare: a before/after split view over two stacked images and the
   LUT library panel. The split is controlled by the labelled range input (so
   it is keyboard operable) and by dragging the divider; the library comes from
   /api/editors/color/luts and each row is applied through the existing
   /api/editors/lut/load grading endpoint.
   Vanilla JS, no build step. */
(() => {
  "use strict";

  const stage = document.getElementById("compare-stage");
  const split = document.getElementById("compare-split");
  const divider = document.getElementById("compare-divider");
  const before = document.getElementById("compare-before");
  const after = document.getElementById("compare-after");
  const compareStatus = document.getElementById("compare-status");
  const lutList = document.getElementById("lut-list");
  const lutEmpty = document.getElementById("lut-empty");
  const lutStatus = document.getElementById("lut-status");
  const lutRefresh = document.getElementById("lut-refresh");
  const lutInput = document.getElementById("lut");

  function setStatus(element, message, tone = "") {
    if (!element) return;
    element.textContent = message;
    element.dataset.tone = tone;
  }

  /* ---- before/after split ---- */

  function setSplit(percent) {
    const value = Math.min(100, Math.max(0, Number(percent) || 0));
    const rounded = Math.round(value);
    if (split) {
      split.value = String(rounded);
      split.setAttribute("aria-valuetext", `${rounded} percent`);
    }
    // The original sits on top, clipped to the left of the divider, so the
    // graded frame shows through on the right.
    if (before) before.style.clipPath = `inset(0 ${100 - value}% 0 0)`;
    if (divider) {
      divider.style.left = `${value}%`;
      const badge = divider.querySelector("[data-split-badge]");
      if (badge) badge.textContent = `${rounded}%`;
    }
  }

  split?.addEventListener("input", () => setSplit(split.value));

  if (stage) {
    let dragging = false;
    const moveTo = (event) => {
      const box = stage.getBoundingClientRect();
      if (!box.width) return;
      setSplit(((event.clientX - box.left) / box.width) * 100);
    };
    stage.addEventListener("pointerdown", (event) => {
      event.preventDefault();
      dragging = true;
      stage.setPointerCapture?.(event.pointerId);
      moveTo(event);
    });
    stage.addEventListener("pointermove", (event) => {
      if (dragging) moveTo(event);
    });
    const stop = (event) => {
      dragging = false;
      if (stage.hasPointerCapture?.(event.pointerId)) stage.releasePointerCapture(event.pointerId);
    };
    stage.addEventListener("pointerup", stop);
    stage.addEventListener("pointercancel", stop);
  }

  function wireImage(inputId, img, label) {
    const input = document.getElementById(inputId);
    if (!input || !img) return;
    input.addEventListener("change", () => {
      const file = input.files?.[0];
      if (!file) return;
      if (img.dataset.url) URL.revokeObjectURL(img.dataset.url);
      const url = URL.createObjectURL(file);
      img.dataset.url = url;
      img.src = url;
      img.hidden = false;
      setStatus(compareStatus, `Loaded ${label}: ${file.name}.`, "success");
    });
  }

  wireImage("compare-before-file", before, "the original");
  wireImage("compare-after-file", after, "the graded export");
  setSplit(split?.value ?? 50);

  /* ---- LUT library ---- */

  function formatSize(bytes) {
    const value = Number(bytes);
    if (!Number.isFinite(value) || value <= 0) return "0 B";
    const units = ["B", "KiB", "MiB", "GiB"];
    let size = value;
    let unit = 0;
    while (size >= 1024 && unit < units.length - 1) {
      size /= 1024;
      unit += 1;
    }
    return `${unit === 0 ? size.toFixed(0) : size.toFixed(1)} ${units[unit]}`;
  }

  async function applyLut(entry, button) {
    button.disabled = true;
    try {
      const response = await fetch("/api/editors/lut/load", {
        method: "POST",
        headers: { "Content-Type": "application/json", "HX-Request": "true" },
        body: JSON.stringify({ path: entry.path }),
      });
      const data = await response.json();
      if (!response.ok) throw new Error(typeof data.detail === "string" ? data.detail : `HTTP ${response.status}`);
      if (lutInput) lutInput.value = entry.path;
      setStatus(lutStatus, `Loaded ${entry.name} (${data.size}³ grid).`, "success");
    } catch (error) {
      setStatus(
        lutStatus,
        `Could not load ${entry.name} (${error instanceof Error ? error.message : error}).`,
        "error",
      );
    } finally {
      button.disabled = false;
    }
  }

  function renderLuts(entries) {
    if (!lutList) return;
    lutList.replaceChildren();
    if (lutEmpty) lutEmpty.hidden = entries.length > 0;
    for (const entry of entries) {
      const item = document.createElement("li");
      const row = document.createElement("div");
      row.className = "flex items-center justify-between gap-2";

      const name = document.createElement("code");
      name.className = "truncate text-xs";
      name.textContent = entry.name;
      name.title = entry.path;

      const meta = document.createElement("span");
      meta.className = "text-[10px] opacity-60";
      meta.textContent = formatSize(entry.size_bytes);

      const apply = document.createElement("button");
      apply.type = "button";
      apply.className = "btn btn-xs btn-primary";
      apply.textContent = "Apply";
      apply.setAttribute("aria-label", `Apply ${entry.name}`);
      apply.addEventListener("click", () => void applyLut(entry, apply));

      row.append(name, meta, apply);
      item.append(row);
      lutList.append(item);
    }
  }

  async function refreshLuts() {
    if (!lutList) return;
    lutList.setAttribute("aria-busy", "true");
    try {
      const response = await fetch("/api/editors/color/luts");
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const data = await response.json();
      const entries = Array.isArray(data) ? data : [];
      renderLuts(entries);
      setStatus(
        lutStatus,
        entries.length ? `${entries.length} LUT${entries.length === 1 ? "" : "s"} available.` : "No LUT files found.",
        entries.length ? "success" : "warning",
      );
    } catch (error) {
      renderLuts([]);
      setStatus(lutStatus, `Could not list LUTs (${error instanceof Error ? error.message : error}).`, "error");
    } finally {
      lutList.removeAttribute("aria-busy");
    }
  }

  lutRefresh?.addEventListener("click", () => void refreshLuts());
  if (lutList) void refreshLuts();
})();
