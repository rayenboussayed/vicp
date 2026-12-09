/* Colour wheels for the Color editor: three HSV wheels (lift / gamma / gain).
   Each wheel is a canvas with role="slider": drag it with a pointer, or focus
   it and use the arrow keys (left/right hue, up/down saturation, Home/End
   saturation 0/100%). Apply posts all three wheels to
   /api/editors/color/wheels and shows the graded PNG it returns.
   Vanilla JS, no build step. */
(() => {
  "use strict";

  const WHEELS = ["lift", "gamma", "gain"];
  const state = {
    lift: { hue: 0, saturation: 0, lift: 0 },
    gamma: { hue: 0, saturation: 0, lift: 0 },
    gain: { hue: 0, saturation: 0, lift: 0 },
  };

  const elements = {};
  for (const name of WHEELS) {
    elements[name] = {
      canvas: document.getElementById(`wheel-${name}`),
      value: document.getElementById(`wheel-${name}-value`),
      swatch: document.getElementById(`wheel-${name}-swatch`),
    };
  }
  const applyButton = document.getElementById("wheels-apply");
  const statusLine = document.getElementById("wheels-status");
  const resultImage = document.getElementById("wheels-result");
  const pathInput = document.getElementById("path");

  /* HSV (value 1) to a CSS colour: the puck's own tint. */
  function hsvToCss(hue, saturation) {
    const sector = (((hue % 360) + 360) % 360) / 60;
    const x = 1 - Math.abs((sector % 2) - 1);
    const table = [
      [1, x, 0],
      [x, 1, 0],
      [0, 1, x],
      [0, x, 1],
      [x, 0, 1],
      [1, 0, x],
    ][Math.floor(sector) % 6];
    const floor = 1 - saturation; // v = 1, so the unlit part is 1 - s
    const [r, g, b] = table.map((channel) => Math.round((channel * saturation + floor) * 255));
    return `rgb(${r} ${g} ${b})`;
  }

  function drawWheel(name) {
    const { canvas } = elements[name];
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    const wheel = state[name];
    const cx = canvas.width / 2;
    const cy = canvas.height / 2;
    const radius = Math.min(cx, cy) - 3;
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    // Hue goes around the disc, starting at the 3 o'clock position.
    const conic = ctx.createConicGradient(0, cx, cy);
    for (let degrees = 0; degrees <= 360; degrees += 30) {
      conic.addColorStop(degrees / 360, `hsl(${degrees} 100% 50%)`);
    }
    ctx.fillStyle = conic;
    ctx.beginPath();
    ctx.arc(cx, cy, radius, 0, Math.PI * 2);
    ctx.fill();

    // White in the centre fades out to the rim, so distance reads as saturation.
    const radial = ctx.createRadialGradient(cx, cy, 0, cx, cy, radius);
    radial.addColorStop(0, "rgba(255, 255, 255, 1)");
    radial.addColorStop(1, "rgba(255, 255, 255, 0)");
    ctx.fillStyle = radial;
    ctx.beginPath();
    ctx.arc(cx, cy, radius, 0, Math.PI * 2);
    ctx.fill();

    const angle = (wheel.hue * Math.PI) / 180;
    const px = cx + Math.cos(angle) * radius * wheel.saturation;
    const py = cy + Math.sin(angle) * radius * wheel.saturation;
    ctx.beginPath();
    ctx.arc(px, py, 8, 0, Math.PI * 2);
    ctx.fillStyle = hsvToCss(wheel.hue, wheel.saturation);
    ctx.fill();
    ctx.lineWidth = 2;
    ctx.strokeStyle = "#fff";
    ctx.stroke();
    ctx.beginPath();
    ctx.arc(px, py, 9.5, 0, Math.PI * 2);
    ctx.lineWidth = 1;
    ctx.strokeStyle = "rgba(0, 0, 0, 0.45)";
    ctx.stroke();
  }

  function setWheel(name, hue, saturation) {
    const wheel = state[name];
    wheel.hue = ((hue % 360) + 360) % 360;
    wheel.saturation = Math.min(1, Math.max(0, saturation));
    const { canvas, value, swatch } = elements[name];
    const css = hsvToCss(wheel.hue, wheel.saturation);
    const spoken = `hue ${Math.round(wheel.hue)} degrees, saturation ${Math.round(wheel.saturation * 100)} percent`;
    if (value) value.textContent = `hue ${Math.round(wheel.hue)}° · sat ${Math.round(wheel.saturation * 100)}%`;
    if (swatch) swatch.style.background = css;
    if (canvas) {
      canvas.setAttribute("aria-valuenow", String(Math.round(wheel.hue)));
      canvas.setAttribute("aria-valuetext", spoken);
    }
    drawWheel(name);
  }

  function pickFromPointer(name, event) {
    const { canvas } = elements[name];
    if (!canvas) return;
    const box = canvas.getBoundingClientRect();
    if (!box.width || !box.height) return;
    const x = ((event.clientX - box.left) / box.width) * canvas.width - canvas.width / 2;
    const y = ((event.clientY - box.top) / box.height) * canvas.height - canvas.height / 2;
    const radius = Math.min(canvas.width, canvas.height) / 2 - 3;
    let hue = (Math.atan2(y, x) * 180) / Math.PI;
    if (hue < 0) hue += 360;
    setWheel(name, hue, Math.hypot(x, y) / radius);
  }

  for (const name of WHEELS) {
    const { canvas } = elements[name];
    if (!canvas) continue;
    let dragging = false;
    canvas.addEventListener("pointerdown", (event) => {
      event.preventDefault();
      dragging = true;
      canvas.setPointerCapture?.(event.pointerId);
      pickFromPointer(name, event);
    });
    canvas.addEventListener("pointermove", (event) => {
      if (dragging) pickFromPointer(name, event);
    });
    const stop = (event) => {
      dragging = false;
      if (canvas.hasPointerCapture?.(event.pointerId)) canvas.releasePointerCapture(event.pointerId);
    };
    canvas.addEventListener("pointerup", stop);
    canvas.addEventListener("pointercancel", stop);
    canvas.addEventListener("keydown", (event) => {
      const wheel = state[name];
      const hueStep = event.shiftKey ? 10 : 1;
      let handled = true;
      switch (event.key) {
        case "ArrowLeft":
          setWheel(name, wheel.hue - hueStep, wheel.saturation);
          break;
        case "ArrowRight":
          setWheel(name, wheel.hue + hueStep, wheel.saturation);
          break;
        case "ArrowUp":
          setWheel(name, wheel.hue, wheel.saturation + 0.05);
          break;
        case "ArrowDown":
          setWheel(name, wheel.hue, wheel.saturation - 0.05);
          break;
        case "Home":
          setWheel(name, wheel.hue, 0);
          break;
        case "End":
          setWheel(name, wheel.hue, 1);
          break;
        default:
          handled = false;
      }
      if (handled) event.preventDefault();
    });
    setWheel(name, 0, 0);
  }

  function setStatus(message, tone = "") {
    if (!statusLine) return;
    statusLine.textContent = message;
    statusLine.dataset.tone = tone;
  }

  async function applyWheels() {
    const path = pathInput?.value?.trim() ?? "";
    if (!path) {
      setStatus("Enter an image path first.", "error");
      return;
    }
    if (applyButton) applyButton.disabled = true;
    setStatus("Grading…");
    try {
      const response = await fetch("/api/editors/color/wheels", {
        method: "POST",
        headers: { "Content-Type": "application/json", "HX-Request": "true" },
        body: JSON.stringify({
          path,
          lift: { ...state.lift },
          gamma: { ...state.gamma },
          gain: { ...state.gain },
        }),
      });
      if (!response.ok) {
        let detail = `HTTP ${response.status}`;
        try {
          const data = await response.json();
          if (typeof data.detail === "string") detail = data.detail;
        } catch {
          // Not a JSON error body: keep the HTTP status.
        }
        throw new Error(detail);
      }
      const blob = await response.blob();
      if (!resultImage) return;
      if (resultImage.dataset.url) URL.revokeObjectURL(resultImage.dataset.url);
      const url = URL.createObjectURL(blob);
      resultImage.dataset.url = url;
      resultImage.src = url;
      resultImage.hidden = false;
      setStatus("Wheels applied.", "success");
    } catch (error) {
      setStatus(`Could not apply the wheels (${error instanceof Error ? error.message : error}).`, "error");
    } finally {
      if (applyButton) applyButton.disabled = false;
    }
  }

  applyButton?.addEventListener("click", () => void applyWheels());
})();
