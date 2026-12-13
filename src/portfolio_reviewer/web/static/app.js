// Portfolio Reviewer: the only script. No dependencies.
// Job panel: while a job runs, poll /jobs/state.json, redraw the stage list,
// and reload the page when the job ends so the result shows everywhere.
// Foot bar: the same, for the bar every page has.
// Status fill-in: replace "checking…" blocks once a slow status check is done.
(function () {
  "use strict";

  var TONES = { ok: "ok", partial: "warn", failed: "bad", running: "accent", skipped: "muted" };
  var POLL_MS = 1500;

  function badge(text, status) {
    var span = document.createElement("span");
    span.className = "badge tone-" + (TONES[status] || "muted");
    span.textContent = text;
    return span;
  }

  function renderStages(list, stages) {
    while (list.firstChild) list.removeChild(list.firstChild);
    stages.forEach(function (stage) {
      var li = document.createElement("li");
      li.className = "stage";
      var label = document.createElement("span");
      label.className = "stage-label";
      label.textContent = stage.label;
      var message = document.createElement("span");
      message.className = "stage-msg";
      message.textContent = stage.message || "";
      li.appendChild(label);
      li.appendChild(badge(stage.status_label, stage.status));
      li.appendChild(message);
      list.appendChild(li);
    });
  }

  function update(panel, view) {
    var job = view.job;
    if (!job) return;
    var summary = panel.querySelector("[data-job-summary]");
    if (summary) summary.textContent = job.summary;
    var status = panel.querySelector("[data-job-status]");
    if (status) {
      status.textContent = job.status_label;
      status.className = "badge tone-" + (TONES[job.status] || "muted");
    }
    var list = panel.querySelector("[data-job-stages]");
    if (list) renderStages(list, job.stages || []);
  }

  function poll(panel) {
    var url = panel.getAttribute("data-state-url");
    fetch(url, { headers: { Accept: "application/json" }, credentials: "same-origin" })
      .then(function (response) {
        if (!response.ok) throw new Error(String(response.status));
        return response.json();
      })
      .then(function (view) {
        update(panel, view);
        if (view.running) {
          window.setTimeout(function () { poll(panel); }, POLL_MS);
        } else {
          window.location.reload();
        }
      })
      .catch(function () {
        // The server may be restarting; keep trying at a slower pace.
        window.setTimeout(function () { poll(panel); }, POLL_MS * 4);
      });
  }

  // Status fill-in: while a slow status check runs, the setup and settings
  // pages show "checking…" in their [data-status-block] elements. Poll the
  // check, then fetch the page again and swap in those blocks only, so form
  // fields the user is editing keep their contents.
  function fillStatus(marker) {
    var url = marker.getAttribute("data-status-url");
    fetch(url, { headers: { Accept: "application/json" }, credentials: "same-origin" })
      .then(function (response) {
        if (!response.ok) throw new Error(String(response.status));
        return response.json();
      })
      .then(function (state) {
        if (state.pending) {
          window.setTimeout(function () { fillStatus(marker); }, POLL_MS);
          return null;
        }
        return fetch(window.location.pathname + window.location.search, {
          headers: { Accept: "text/html" }, credentials: "same-origin"
        }).then(function (response) {
          if (!response.ok) { window.location.reload(); return; }
          return response.text().then(function (html) {
            var fresh = new DOMParser().parseFromString(html, "text/html");
            var blocks = document.querySelectorAll("[data-status-block]");
            Array.prototype.forEach.call(blocks, function (block) {
              var next = block.id && fresh.getElementById(block.id);
              if (next) block.replaceWith(document.importNode(next, true));
            });
            if (fresh.querySelector("[data-status-pending]")) {
              window.setTimeout(function () { fillStatus(marker); }, POLL_MS);
            } else {
              marker.remove();
            }
          });
        });
      })
      .catch(function () {
        window.setTimeout(function () { fillStatus(marker); }, POLL_MS * 4);
      });
  }

  // The bar along the foot of every page. While a job runs it follows the job;
  // when the job ends the page reloads to show the result, unless the user has
  // typed into a form on the page: then only the bar changes.
  var dirty = false;

  function pollBar(bar) {
    var url = bar.getAttribute("data-state-url");
    fetch(url, { headers: { Accept: "application/json" }, credentials: "same-origin" })
      .then(function (response) {
        if (!response.ok) throw new Error(String(response.status));
        return response.json();
      })
      .then(function (view) {
        update(bar, view);
        if (view.running) {
          window.setTimeout(function () { pollBar(bar); }, POLL_MS);
          return;
        }
        if (!dirty) { window.location.reload(); return; }
        var pulse = bar.querySelector("[data-job-pulse]");
        if (pulse) pulse.hidden = true;
        var start = bar.querySelector("[data-job-start]");
        if (start) start.disabled = false;
      })
      .catch(function () {
        window.setTimeout(function () { pollBar(bar); }, POLL_MS * 4);
      });
  }

  document.addEventListener("DOMContentLoaded", function () {
    var panels = document.querySelectorAll("[data-job-panel]");
    Array.prototype.forEach.call(panels, function (panel) {
      if (panel.getAttribute("data-running") === "true") {
        window.setTimeout(function () { poll(panel); }, POLL_MS);
      }
    });
    var main = document.getElementById("main");
    if (main) main.addEventListener("input", function () { dirty = true; });
    var bar = document.querySelector("[data-job-bar]");
    if (bar && !panels.length && bar.getAttribute("data-running") === "true") {
      window.setTimeout(function () { pollBar(bar); }, POLL_MS);
    }
    var marker = document.querySelector("[data-status-pending]");
    if (marker) window.setTimeout(function () { fillStatus(marker); }, POLL_MS);
  });
})();
