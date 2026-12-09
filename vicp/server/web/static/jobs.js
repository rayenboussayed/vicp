/*
 * Jobs page: every 2 s, fetch the recent job events and refill each job row's
 * event list. Everything from the server goes in through textContent (never
 * as raw markup), and the #jobs-live region (role="status", aria-live="polite")
 * announces changes. The job rows themselves are the server-rendered
 * snapshot; only the events update live.
 */
(() => {
  "use strict";

  const POLL_MS = 2000;
  const EVENTS_URL = "/api/jobs/events?limit=200";
  const PER_JOB = 6;

  const live = document.getElementById("jobs-live");
  const kindClass = {
    started: "badge-info",
    progress: "badge-primary",
    log: "badge-ghost",
    completed: "badge-secondary",
    failed: "badge-error",
    cancelled: "badge-neutral",
  };
  let lastSignature = "";

  function announce(text) {
    if (live && live.textContent !== text) live.textContent = text;
  }

  function itemFor(event) {
    const li = document.createElement("li");
    li.dataset.kind = event.kind;
    const badge = document.createElement("span");
    const cls = typeof event.kind === "string" && Object.hasOwn(kindClass, event.kind) ? kindClass[event.kind] : "badge-ghost";
    badge.className = `badge badge-xs ${cls}`;
    badge.textContent = String(event.kind);
    const message = document.createElement("span");
    message.className = "opacity-70";
    message.textContent = typeof event.message === "string" ? event.message : "";
    const when = document.createElement("span");
    when.className = "opacity-40";
    when.textContent =
      typeof event.at === "number" && Number.isFinite(event.at) ? new Date(event.at * 1000).toLocaleTimeString() : "";
    li.append(badge, " ", message, " ", when);
    return li;
  }

  function render(events) {
    const byJob = new Map();
    for (const event of events) {
      if (!event || typeof event.job_id !== "string") continue;
      if (!byJob.has(event.job_id)) byJob.set(event.job_id, []);
      byJob.get(event.job_id).push(event);
    }
    for (const list of document.querySelectorAll("[data-job-events]")) {
      const recent = (byJob.get(list.dataset.jobEvents) || []).slice(-PER_JOB).reverse();
      const items = recent.map(itemFor);
      if (!items.length) {
        const empty = document.createElement("li");
        empty.className = "opacity-50";
        empty.textContent = "No events yet.";
        items.push(empty);
      }
      list.replaceChildren(...items);
    }
  }

  async function poll() {
    try {
      const response = await fetch(EVENTS_URL, { headers: { Accept: "application/json" } });
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const events = await response.json();
      if (!Array.isArray(events)) throw new Error("unexpected payload");
      render(events);
      const signature = events.map((event) => `${event.job_id}:${event.kind}:${event.at}`).join("|");
      if (signature !== lastSignature) {
        lastSignature = signature;
        announce(`${events.length} job events, refreshed ${new Date().toLocaleTimeString()}`);
      }
    } catch (error) {
      announce(`Could not load job events: ${error.message}. Retrying every 2 seconds.`);
    }
  }

  poll();
  setInterval(poll, POLL_MS);
})();
