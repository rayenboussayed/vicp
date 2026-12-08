/* Storyboard approval gate panel for the Screening editor page.
   Vanilla JS, no build step: lists /api/editors/storyboard/gates and approves or
   rejects each scene through /api/editors/storyboard/gates/{approve,reject}. */
(() => {
  const panel = document.getElementById("storyboard-gates");
  if (!panel) return;

  const api = panel.dataset.apiBase || "/api/editors";
  const list = document.getElementById("gates-list");
  const empty = document.getElementById("gates-empty");
  const statusEl = document.getElementById("gates-status");
  const refreshBtn = document.getElementById("gates-refresh");
  let statusTimer = 0;

  function status(message) {
    if (!statusEl) return;
    statusEl.textContent = message;
    window.clearTimeout(statusTimer);
    statusTimer = window.setTimeout(() => {
      statusEl.textContent = "";
    }, 4000);
  }

  function badgeClass(state) {
    if (state === "approved") return "badge badge-success badge-sm";
    if (state === "rejected") return "badge badge-error badge-sm";
    return "badge badge-warning badge-sm";
  }

  function money(costs) {
    const total = Object.values(costs || {})
      .map(Number)
      .filter(Number.isFinite)
      .reduce((sum, value) => sum + value, 0);
    return `$${total.toFixed(2)}`;
  }

  function scoreText(scores) {
    const parts = Object.entries(scores || {}).map(([name, value]) => `${name} ${Number(value).toFixed(2)}`);
    return parts.length ? parts.join(" · ") : "–";
  }

  function gateCard(gate) {
    const item = document.createElement("li");
    item.className = "rounded border border-base-300 p-2 space-y-1";
    item.dataset.sceneId = gate.scene_id;

    const head = document.createElement("div");
    head.className = "flex items-center gap-2 flex-wrap";
    const name = document.createElement("span");
    name.className = "font-semibold text-sm";
    name.textContent = gate.scene_id;
    const badge = document.createElement("span");
    badge.className = badgeClass(gate.status);
    badge.textContent = gate.status;
    const cost = document.createElement("span");
    cost.className = "text-xs opacity-70";
    cost.textContent = `cost ${money(gate.per_asset_cost)}`;
    head.append(name, badge, cost);
    item.append(head);

    if (gate.contact_sheet_path) {
      const sheet = document.createElement("a");
      sheet.className = "link link-hover text-xs";
      sheet.href = gate.contact_sheet_path;
      sheet.target = "_blank";
      sheet.rel = "noopener";
      sheet.textContent = "Contact sheet";
      item.append(sheet);
    }

    const takes = Array.isArray(gate.takes) ? gate.takes : [];
    const takeRow = document.createElement("p");
    takeRow.className = "text-xs opacity-80";
    takeRow.textContent = `Takes (${takes.length}): ${takes.join(", ") || "–"}`;
    item.append(takeRow);

    const scoreRow = document.createElement("p");
    scoreRow.className = "text-xs opacity-80";
    scoreRow.textContent = `Quality: ${scoreText(gate.quality_scores)}`;
    item.append(scoreRow);

    const actions = document.createElement("div");
    actions.className = "flex gap-2 pt-1";
    const approveBtn = document.createElement("button");
    approveBtn.type = "button";
    approveBtn.className = "btn btn-xs btn-success";
    approveBtn.textContent = "Approve";
    approveBtn.addEventListener("click", () => void decide("approve", gate.scene_id));
    const rejectBtn = document.createElement("button");
    rejectBtn.type = "button";
    rejectBtn.className = "btn btn-xs btn-error";
    rejectBtn.textContent = "Reject";
    rejectBtn.addEventListener("click", () => void decide("reject", gate.scene_id));
    actions.append(approveBtn, rejectBtn);
    item.append(actions);
    return item;
  }

  function render(gates) {
    if (!list) return;
    list.replaceChildren(...gates.map(gateCard));
    if (empty) empty.hidden = gates.length > 0;
  }

  async function load() {
    try {
      const response = await fetch(`${api}/storyboard/gates`);
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const data = await response.json();
      render(Array.isArray(data.gates) ? data.gates : []);
    } catch (error) {
      status(`Could not load gates (${error}).`);
    }
  }

  async function decide(action, sceneId) {
    let reason = "";
    if (action === "reject") {
      reason = window.prompt(`Why reject ${sceneId}?`, "") || "";
      if (!reason) return;
    }
    try {
      const response = await fetch(`${api}/storyboard/gates/${action}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ scene_id: sceneId, reason }),
      });
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      status(`Scene ${sceneId} ${action === "approve" ? "approved" : "rejected"}.`);
    } catch (error) {
      status(`Could not ${action} ${sceneId} (${error}).`);
    }
    await load();
  }

  refreshBtn?.addEventListener("click", () => void load());
  void load();
})();
