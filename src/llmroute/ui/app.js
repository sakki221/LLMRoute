"use strict";

const view = document.getElementById("view");
const titleEl = document.getElementById("page-title");
const PAGES = {
  overview: { title: "Overview", render: renderOverview },
  models: { title: "Models", render: renderModels },
  tasks: { title: "Tasks", render: renderTasks, live: true },
  support: { title: "Support chat", render: renderSupport, live: true },
  inbox: { title: "Inbox", render: renderInbox, live: true },
  activity: { title: "Activity", render: renderActivity },
  try: { title: "Try a prompt", render: renderTry, live: true },
  settings: { title: "Settings", render: renderSettings },
};
let timer = null;
let cleanup = null; // pages with live connections close them here

/* ---------- helpers ---------- */
function h(tag, attrs, ...kids) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === false || v == null) continue;
    if (k === "class") el.className = v;
    else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else el.setAttribute(k, v === true ? "" : v);
  }
  for (const kid of kids.flat(Infinity)) {
    if (kid == null || kid === false) continue;
    el.append(kid.nodeType ? kid : document.createTextNode(String(kid)));
  }
  return el;
}

async function api(path, opts) {
  const r = await fetch(path, opts);
  if (r.status === 401) throw new Error("This router requires an API key, which the dashboard cannot send.");
  return r;
}
async function getJSON(path) {
  const r = await api(path);
  if (!r.ok) throw new Error(`Request failed (${r.status})`);
  return r.json();
}

const fmtInt = (n) => (n == null ? "–" : Number(n).toLocaleString());
const fmtMs = (n) => (n == null ? "–" : n >= 1000 ? (n / 1000).toFixed(1) + " s" : n + " ms");
function fmtTime(ts) {
  const d = new Date(ts * 1000);
  const same = d.toDateString() === new Date().toDateString();
  return same
    ? d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" })
    : d.toLocaleString([], { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" });
}
function fmtCost(m) {
  if (m.local) return "Free";
  if (m.cost_known === false) return "Not set";
  return m.cost_in || m.cost_out ? `$${m.cost_in} / $${m.cost_out}` : "Free";
}
const fmtUsd = (n) => (n == null ? "–" : n === 0 ? "$0" : n < 0.01 ? "$" + n.toFixed(4) : "$" + n.toFixed(2));
const pill = (text, kind) => h("span", { class: `pill ${kind}` }, text);
const tierLabel = (t) => (t ? t[0].toUpperCase() + t.slice(1) : "–");

function statusPill(s) {
  if (s === "ok") return pill("OK", "local");
  if (s === "no_route") return pill("Blocked", "warn");
  return pill(s.replace(/_/g, " "), "bad");
}

function card(title, body, extra) {
  return h(
    "section",
    { class: "card" },
    title ? h("div", { class: "card-head" }, h("h2", null, title), extra) : null,
    h("div", { class: "card-body" }, body)
  );
}

function empty(title, text, code) {
  return h("div", { class: "empty" }, h("h3", null, title), h("p", null, text), code ? h("pre", null, code) : null);
}

function table(cols, rows, emptyEl) {
  if (!rows.length) return emptyEl;
  // On phones the table turns into stacked cards; each cell carries its column name.
  for (const tr of rows) [...tr.children].forEach((td, i) => td.setAttribute("data-label", cols[i]?.label || ""));
  return h(
    "div",
    { class: "table-wrap" },
    h(
      "table",
      { class: "stack" },
      h("thead", null, h("tr", null, cols.map((c) => h("th", { class: c.right ? "r" : "" }, c.label)))),
      h("tbody", null, rows)
    )
  );
}

/* ---------- pages ---------- */
async function renderOverview() {
  const [stats, decisions] = await Promise.all([getJSON("/router/stats"), getJSON("/router/decisions?limit=6")]);
  const ok = stats.ok || 0;
  const localPct = ok ? Math.round((stats.local_answered / ok) * 100) + "%" : "–";

  const statCard = (label, value, hint) =>
    h("div", { class: "card stat" }, h("div", { class: "label" }, label), h("div", { class: "value num" }, value), h("div", { class: "hint" }, hint));

  const max = Math.max(1, ...Object.values(stats.by_model));
  const bars = Object.entries(stats.by_model).map(([id, n]) =>
    h(
      "div",
      { class: "bar-row" },
      h("div", { class: "bar-top" }, h("span", { class: "mono" }, id), h("span", { class: "num muted" }, fmtInt(n))),
      h("div", { class: "bar-track" }, h("div", { class: "bar-fill", style: `width:${(n / max) * 100}%` }))
    )
  );

  const rows = decisions.map(decisionRow);
  return [
    stats.models === 0
      ? h("div", { class: "notice" }, "No models found yet. Start Ollama, or add hosted models in your settings file, then check Models.")
      : null,
    h(
      "div",
      { class: "stats" },
      statCard("Requests routed", fmtInt(stats.total), `${fmtInt(stats.failed)} failed or blocked`),
      statCard("Handled locally", localPct, "Share of answered requests"),
      statCard("Average speed", fmtMs(stats.avg_latency_ms), "Time to first response"),
      statCard("Used a fallback", fmtInt(stats.with_fallback), "First choice was unavailable")
    ),
    h(
      "div",
      { class: "two" },
      card("Requests by model", bars.length ? h("div", { class: "bars" }, bars) : empty("Nothing yet", "Send a request through the router, or use Try a prompt, and it will appear here.")),
      card(
        "Models available",
        h(
          "dl",
          { class: "kv" },
          h("dt", null, "Local"), h("dd", { class: "num" }, fmtInt(stats.local_models)),
          h("dt", null, "Hosted"), h("dd", { class: "num" }, fmtInt(stats.hosted_models)),
          h("dt", null, "Private requests"), h("dd", { class: "num" }, `${fmtInt(stats.private)} kept on this computer`)
        )
      )
    ),
    h(
      "section",
      { class: "card" },
      h("div", { class: "card-head" }, h("h2", null, "Recent decisions"), h("a", { href: "#/activity", class: "small" }, "View all")),
      table(
        [{ label: "Time" }, { label: "Sent to" }, { label: "Difficulty" }, { label: "Why" }, { label: "Speed", right: true }],
        rows,
        empty("No requests yet", "Decisions appear here, each with the reason it was made.")
      )
    ),
  ];
}

function whyCell(d) {
  const plain = d.summary || d.reason || "";
  const technical = d.summary && d.reason && d.reason !== d.summary;
  return h(
    "td",
    { class: "reason" },
    plain,
    technical ? h("details", null, h("summary", null, "Details"), h("p", null, d.reason)) : null
  );
}

function decisionRow(d) {
  return h(
    "tr",
    null,
    h("td", { class: "num muted" }, fmtTime(d.ts)),
    h("td", null, d.chosen ? h("span", { class: "mono" }, d.chosen) : statusPill(d.status)),
    h("td", null, tierLabel(d.tier)),
    whyCell(d),
    h("td", { class: "r num" }, d.chosen ? fmtMs(d.latency_ms) : "–")
  );
}

async function renderModels() {
  const models = await getJSON("/router/models");
  const rows = models.map((m) => {
    const hl = m.health;
    const health = !hl ? pill("Ready", "neutral") : hl.available ? pill("Healthy", "local") : pill("Cooling down", "warn");
    return h(
      "tr",
      null,
      h("td", { class: "mono" }, m.id),
      h("td", null, pill(m.local ? "Local" : "Hosted", m.local ? "local" : "hosted")),
      h("td", { class: "r num" }, fmtInt(m.context), m.local ? h("span", { class: "est" }, "est.") : null),
      h("td", { class: "r num" }, "≈" + m.capability + "B"),
      h("td", null, m.vision ? "Yes" : "–"),
      h("td", null, m.tools ? "Yes" : "–"),
      h("td", { class: "num" }, fmtCost(m)),
      h("td", null, health)
    );
  });
  return h(
    "section",
    { class: "card" },
    table(
      [{ label: "Model" }, { label: "Where" }, { label: "Context", right: true }, { label: "Strength (est.)", right: true }, { label: "Images" }, { label: "Tools" }, { label: "Cost per 1M tokens (in / out)" }, { label: "Status" }],
      rows,
      empty(
        "No models found",
        "Start a local model server such as Ollama, or declare hosted models in your settings file. The list refreshes every minute.",
        "ollama pull llama3.2:3b"
      )
    ),
    models.length
      ? h("div", { class: "table-note" },
          "Strength is a rough guess from the model's size, used only to rank models against each other. Local context sizes are estimates until the model server reports them. \"Not set\" means no price is in your settings file, so the budget limit cannot count that model.")
      : null
  );
}

async function renderActivity() {
  const decisions = await getJSON("/router/decisions?limit=200");
  const rows = decisions.map((d) =>
    h(
      "tr",
      null,
      h("td", { class: "num muted" }, fmtTime(d.ts)),
      h("td", null, d.chosen ? h("span", { class: "mono" }, d.chosen) : "–"),
      h("td", null, tierLabel(d.tier)),
      h("td", null, d.private ? pill("Private", "warn") : null),
      whyCell(d),
      h("td", { class: "r num" }, d.fallbacks || 0),
      h("td", { class: "r num" }, d.chosen ? fmtMs(d.latency_ms) : "–"),
      h("td", null, statusPill(d.status))
    )
  );
  return card(
    null,
    table(
      [{ label: "Time" }, { label: "Sent to" }, { label: "Difficulty" }, { label: "" }, { label: "Why" }, { label: "Fallbacks", right: true }, { label: "Speed", right: true }, { label: "Result" }],
      rows,
      empty("No activity yet", "Prompt text is never stored. Only which model was chosen, and why.")
    )
  );
}

function renderTry() {
  const prompt = h("textarea", { id: "prompt", placeholder: "Type a prompt, for example: What is the capital of France?" });
  const prefer = h(
    "select",
    { id: "prefer" },
    h("option", { value: "" }, "Use my default"),
    h("option", { value: "local" }, "Prefer local"),
    h("option", { value: "cheapest" }, "Prefer cheapest"),
    h("option", { value: "fastest" }, "Prefer fastest"),
    h("option", { value: "best" }, "Prefer best")
  );
  const localOnly = h("input", { type: "checkbox", id: "local-only" });
  const out = h("div", null);
  const previewBtn = h("button", { class: "btn", type: "button" }, "Preview routing");
  const sendBtn = h("button", { class: "btn btn-primary", type: "button" }, "Send");

  const opts = () => ({ prompt: prompt.value.trim(), prefer: prefer.value || null, local_only: localOnly.checked });
  const busy = (b) => { previewBtn.disabled = sendBtn.disabled = b; };

  previewBtn.addEventListener("click", async () => {
    const o = opts();
    if (!o.prompt) return;
    busy(true);
    try {
      const r = await api("/router/explain", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(o) });
      const j = await r.json();
      out.replaceChildren(explainView(j));
    } catch (e) {
      out.replaceChildren(h("div", { class: "error" }, e.message));
    }
    busy(false);
  });

  sendBtn.addEventListener("click", async () => {
    const o = opts();
    if (!o.prompt) return;
    busy(true);
    out.replaceChildren(h("p", { class: "muted" }, "Waiting for the model…"));
    try {
      const headers = { "Content-Type": "application/json" };
      if (o.prefer) headers["X-Route-Prefer"] = o.prefer;
      if (o.local_only) headers["X-Route-Privacy"] = "local-only";
      const r = await api("/v1/chat/completions", { method: "POST", headers, body: JSON.stringify({ model: "auto", messages: [{ role: "user", content: o.prompt }] }) });
      const j = await r.json();
      if (!r.ok) throw new Error(j.error?.message || `Request failed (${r.status})`);
      const text = j.choices?.[0]?.message?.content ?? "";
      out.replaceChildren(
        h("div", { class: "result" },
          h("dl", { class: "kv" },
            h("dt", null, "Answered by"), h("dd", { class: "mono" }, r.headers.get("x-route-model")),
            h("dt", null, "Why"), h("dd", null, r.headers.get("x-route-reason")),
            h("dt", null, "Fallbacks"), h("dd", { class: "num" }, r.headers.get("x-route-fallbacks"))),
          h("div", { class: "reply" }, text))
      );
    } catch (e) {
      out.replaceChildren(h("div", { class: "error" }, e.message));
    }
    busy(false);
  });

  return card(
    null,
    h(
      "div",
      null,
      h("div", { class: "field" }, h("label", { for: "prompt" }, "Prompt"), prompt),
      h(
        "div",
        { class: "controls" },
        h("div", { class: "field" }, h("label", { for: "prefer" }, "Preference"), prefer),
        h("label", { class: "check" }, localOnly, "Keep on this computer"),
        h("span", { class: "spacer" }),
        previewBtn,
        sendBtn
      ),
      h("p", { class: "muted small" }, "Preview shows where the prompt would go without sending it. Send runs it for real."),
      out
    )
  );
}

function explainView(j) {
  const rows = [
    ["Difficulty", `${tierLabel(j.tier)} (score ${j.score}, about ${j.tokens} tokens)`],
    j.private ? ["Private", `Detected ${j.private_reasons.join(", ")}. Stays on this computer.`] : null,
    j.error ? null : ["Would go to", h("span", { class: "mono" }, j.candidates[0])],
    j.error ? null : ["Why", j.reason],
    j.error || j.candidates.length < 2 ? null : ["Then falls back to", h("span", { class: "mono" }, j.candidates.slice(1).join(", "))],
  ].filter(Boolean);
  return h(
    "div",
    { class: "result" },
    j.error ? h("div", { class: "notice" }, j.error) : null,
    h("dl", { class: "kv" }, rows.map(([k, v]) => [h("dt", null, k), h("dd", null, v)]))
  );
}

function describeWhen(when) {
  const parts = Object.entries(when || {}).map(([k, v]) => `${k.replace(/_/g, " ")} is ${Array.isArray(v) ? v.join(" or ") : v}`);
  return parts.length ? "When " + parts.join(" and ") : "Always";
}

async function renderSettings() {
  const c = await getJSON("/router/config");
  const kv = (pairs) => h("dl", { class: "kv" }, pairs.map(([k, v]) => [h("dt", null, k), h("dd", null, v)]));
  const tiers = Object.entries(c.tiers);
  return [
    card("Settings file", [
      kv([["Location", c.config_file ? h("code", null, c.config_file) : "None found. Using built-in defaults."]]),
      h("p", { class: "muted small" }, "Edit this file in any text editor, then restart LLMRoute. The dashboard shows what is currently loaded."),
    ]),
    h(
      "div",
      { class: "two" },
      card("Routing", kv([
        ["Preference", tierLabel(c.prefer)],
        ["Privacy default", c.privacy.default === "local-only" ? "Local only" : "Allow hosted"],
        ["Private if it contains", c.privacy.local_only_if.join(", ") || "Nothing"],
        ["Budget per request", c.budget.max_cost_per_request_usd == null ? "No limit" : "$" + c.budget.max_cost_per_request_usd],
      ])),
      card("API keys", c.keys.length
        ? kv(c.keys.map((k) => [h("code", null, k.env), k.set ? pill("Set", "local") : pill("Missing", "warn")]))
        : h("p", { class: "muted" }, "No hosted models use a key right now."))
    ),
    h(
      "div",
      { class: "two" },
      card("If the first choice fails", c.fallback.length
        ? h("ol", { class: "plain-list" }, c.fallback.map((id) => h("li", { class: "mono" }, id)))
        : h("p", { class: "muted" }, "No extra fallbacks. The router still tries the next best model for each request.")),
      card("Rules", c.rules.length
        ? kv(c.rules.map((r) => [describeWhen(r.when), h("span", { class: "mono" }, r.use.join(", "))]))
        : h("p", { class: "muted" }, "No rules. Rules let you say things like \"code questions go to this model\"."))
    ),
    card("Tier mapping", tiers.length
      ? kv(tiers.map(([t, ids]) => [tierLabel(t), h("span", { class: "mono" }, ids.join(", "))]))
      : h("p", { class: "muted" }, "Not set. Models are ranked automatically for each difficulty.")),
    card("Server", kv([["Address", h("code", null, `http://${c.server.host}:${c.server.port}/v1`)], ["Version", c.version]])),
  ];
}

/* ---------- tasks: split a job, route each step, follow it as a log ---------- */
const REDUCED = window.matchMedia("(prefers-reduced-motion: reduce)");
const EXAMPLES = [
  "Compare SQLite and Postgres for a small side project and recommend one",
  "Plan a 4-week study schedule to learn SQL from zero",
  "Write a polite email declining a job offer, and explain the tone you chose",
  "Explain overfitting to a beginner, with one example and one way to fix it",
];
let freshRun = null; // the run this browser just started, so its answer streams in
const shortModel = (id) => (id ? id.split("/").slice(1).join("/") || id : "");
const where = (local) => (local == null ? "" : local ? "local" : "hosted");
const ICON_OK = '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><circle cx="8" cy="8" r="6.5" stroke-width="1.3"/><path d="M5.3 8.2l1.8 1.8 3.6-3.8"/></svg>';
const ICON_X = '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"><circle cx="8" cy="8" r="6.5" stroke-width="1.3"/><path d="M6 6l4 4M10 6l-4 4"/></svg>';
function statusIcon(status) {
  const s = status === "ok" ? "done" : ["planning", "merging"].includes(status) ? "running" : status || "pending";
  const el = h("span", { class: `si ${s}`, "aria-label": s });
  if (s === "done") el.innerHTML = ICON_OK;
  if (s === "failed") el.innerHTML = ICON_X;
  return el;
}

function renderTasks() {
  const id = new URLSearchParams(location.hash.split("?")[1] || "").get("id");
  return id ? taskDetail(id) : taskHome();
}

function taskHome() {
  const box = h("textarea", { id: "task", rows: 3, "aria-label": "Task", placeholder: "Describe a job for your models…" });
  const prefer = h("select", { "aria-label": "Preference" },
    h("option", { value: "" }, "Default routing"), h("option", { value: "local" }, "Prefer local"),
    h("option", { value: "cheapest" }, "Prefer cheapest"), h("option", { value: "best" }, "Prefer best"));
  const localOnly = h("input", { type: "checkbox" });
  const runBtn = h("button", { class: "btn btn-primary send", type: "button", title: "Run task", "aria-label": "Run task" });
  runBtn.innerHTML = '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M8 13V3M3.5 7.5L8 3l4.5 4.5"/></svg>';
  const err = h("div");
  const run = async () => {
    const task = box.value.trim();
    if (!task) { box.focus(); return; }
    runBtn.disabled = true;
    try {
      const r = await api("/router/tasks", { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ task, prefer: prefer.value || null, local_only: localOnly.checked }) });
      const j = await r.json();
      if (!r.ok) throw new Error(j.error?.message || `Request failed (${r.status})`);
      freshRun = j.id;
      location.hash = `#/tasks?id=${j.id}`;
    } catch (e) {
      err.replaceChildren(h("div", { class: "error", style: "margin-top:10px" }, e.message));
      runBtn.disabled = false;
    }
  };
  runBtn.addEventListener("click", run);
  box.addEventListener("keydown", (e) => { if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) run(); });

  const composer = h("div", null,
    h("div", { class: "composer" }, box,
      h("div", { class: "composer-bar" }, prefer, h("label", { class: "check" }, localOnly, "Keep on this computer"), h("span", { class: "spacer" }), runBtn)),
    h("div", { class: "examples" }, EXAMPLES.map((t) => h("button", { class: "chip", type: "button", onclick: () => { box.value = t; box.focus(); } }, t))),
    h("p", { class: "composer-hint" }, "A planner splits the job into steps, each step goes to the model that fits it, independent steps run at the same time, and one model writes the final answer."),
    err);

  const list = h("div", { class: "task-list" });
  const load = async () => {
    try {
      const runs = await getJSON("/router/tasks");
      list.replaceChildren(...(runs.length ? runs.slice(0, 20).map((r) =>
        h("button", { class: "task-item", type: "button", onclick: () => { location.hash = `#/tasks?id=${r.id}`; } },
          statusIcon(r.status),
          h("span", { class: "t" }, r.task,
            h("span", { class: "sub num" }, [`${r.steps} steps`, fmtUsd(r.cost_usd), r.local_share != null ? `${Math.round(r.local_share * 100)}% on this computer` : null].filter(Boolean).join(" · "))),
          h("span", { class: "when num" }, fmtTime(r.created)))) :
        [h("div", { class: "empty" }, h("p", null, "No tasks yet. Pick an example above to see one run."))]));
    } catch { /* keep the last list */ }
  };
  load();
  const poll = setInterval(load, 3000);
  cleanup = () => clearInterval(poll);
  return [composer, h("div", { class: "section-title" }, "Recent tasks"), list];
}

function taskDetail(id) {
  const fresh = freshRun === id;
  const st = { id, status: "planning", steps: [], planner: { status: "pending" }, merger: { status: "pending" } };
  const title = h("h2", null, "Loading…");
  const meta = h("div", { class: "task-meta" });
  const flow = h("div", { class: "flow" });
  const log = h("div", { class: "log" });
  const answer = h("div", { class: "answer-block", hidden: true }, h("h3", null, "Answer"));
  const answerText = h("div", { class: "answer-text" });
  answer.append(answerText);
  const summary = h("div", { class: "summary-row", hidden: true });

  const source = new EventSource(`/router/tasks/${id}/events`);
  const tick = setInterval(paintMeta, 100);
  cleanup = () => { source.close(); clearInterval(tick); };
  source.onmessage = (m) => apply(JSON.parse(m.data));
  source.onerror = () => {
    if (!st.created) { title.textContent = "This task is no longer available."; meta.replaceChildren(h("a", { href: "#/tasks" }, "Back to tasks")); }
    source.close(); clearInterval(tick);
  };

  function apply(e) {
    const step = e.step && st.steps.find((x) => x.id === e.step);
    switch (e.type) {
      case "created": st.task = e.task; st.private = e.private; st.created = e.ts; break;
      case "planner_started": case "merger_started":
        Object.assign(st[e.type.split("_")[0]], { status: "running", model: e.model, local: e.local, summary: e.summary });
        if (e.type === "merger_started") st.status = "merging";
        break;
      case "planner_done": case "merger_done":
        Object.assign(st[e.type.split("_")[0]], { status: "done", model: e.model, local: e.local, latency_ms: e.latency_ms, tokens: e.tokens, cost_usd: e.cost_usd });
        break;
      case "plan": st.steps = e.steps.map((x) => ({ ...x })); st.status = "running"; break;
      case "step_started": Object.assign(step, { status: "running", model: e.model, local: e.local, summary: e.summary || step.summary }); break;
      case "step_done": Object.assign(step, { status: "done", model: e.model, local: e.local, latency_ms: e.latency_ms, tokens: e.tokens, cost_usd: e.cost_usd, fallbacks: e.fallbacks, preview: e.preview }); break;
      case "step_failed": Object.assign(step, { status: "failed", error: e.error }); break;
      case "finished":
        Object.assign(st, { status: e.status, error: e.error, final: e.final, finished: e.ts, cost: e.cost_usd, tokens: e.tokens, local_share: e.local_share,
          stepsS: e.steps_seconds, oneByOneS: e.steps_one_by_one_seconds, providers: e.providers || [] });
        source.close(); clearInterval(tick);
        showAnswer();
        break;
    }
    paint();
  }

  const parts = () => [st.planner, ...st.steps, st.merger].filter((p) => p.model);

  function paintMeta() {
    if (!st.created) return;
    const end = st.finished || Date.now() / 1000;
    const p = parts();
    const cost = st.cost ?? p.reduce((a, x) => a + (x.cost_usd || 0), 0);
    const label = { planning: "Planning", running: "Working", merging: "Writing the answer", done: "Done", failed: "Failed" }[st.status] || st.status;
    meta.replaceChildren(...[
      h("span", { class: "state" }, statusIcon(st.status), label),
      h("span", { class: "num" }, `${Math.max(0, end - st.created).toFixed(1)} s`),
      st.steps.length ? h("span", { class: "num" }, `${st.steps.filter((x) => x.status === "done").length} of ${st.steps.length} steps`) : null,
      h("span", { class: "num" }, fmtUsd(cost)),
      st.private ? h("span", null, "Private, kept on this computer") : null].filter(Boolean));
  }

  function flowNode(label, part) {
    return h("div", { class: `flow-node ${part.status}`, title: part.model || "" }, statusIcon(part.status), h("span", { class: "fn-t" }, label));
  }

  function paintFlow() {
    // columns: plan, steps grouped by how many steps they wait on, join, answer
    const byId = Object.fromEntries(st.steps.map((x) => [x.id, x]));
    const depth = {};
    const d = (x) => depth[x.id] ?? (depth[x.id] = x.depends_on.length ? 1 + Math.max(...x.depends_on.map((q) => (byId[q] ? d(byId[q]) : 0))) : 0);
    st.steps.forEach(d);
    const cols = [[flowNode("Plan", st.planner)]];
    const n = st.steps.length ? Math.max(...Object.values(depth)) + 1 : 0;
    for (let c = 0; c < n; c++) cols.push(st.steps.filter((x) => depth[x.id] === c).map((x) => flowNode(x.title, x)));
    if (!n) cols.push([h("div", { class: "flow-node pending" }, statusIcon("pending"), h("span", { class: "fn-t muted" }, "Steps"))]);
    if (st.steps.length !== 1) cols.push([flowNode("Join", st.merger)]);
    cols.push([flowNode("Answer", { status: st.finished ? (st.status === "done" ? "done" : "failed") : "pending" })]);
    const sep = () => h("div", { class: "flow-sep", "aria-hidden": "true" }, "›");
    flow.replaceChildren(...cols.flatMap((c, i) => [i ? sep() : null, h("div", { class: "flow-col" }, c)]).filter(Boolean));
  }

  function logRow(label, part, extra) {
    const right = part.status === "running" ? "working…" : part.latency_ms != null
      ? `${fmtMs(part.latency_ms)} · ${part.local || !part.cost_usd ? "free" : fmtUsd(part.cost_usd)}` : part.status === "pending" ? "waiting" : "";
    return h("div", { class: "log-row" },
      h("div", { class: "log-line" }, statusIcon(part.status),
        h("div", { class: "log-title" }, h("strong", null, label), part.model ? h("span", { class: "mono" }, shortModel(part.model) + (part.local ? " · this computer" : part.local === false ? " · hosted" : "")) : null),
        h("span", { class: "log-right num" }, right)),
      part.summary ? h("div", { class: "log-why" }, part.summary) : null,
      extra,
      part.error ? h("div", { class: "log-why err" }, part.error) : null,
      part.fallbacks ? h("div", { class: "log-why" }, `First choice was unavailable, used a fallback (${part.fallbacks}).`) : null,
      part.preview ? h("details", null, h("summary", null, "Output"), h("div", { class: "out" }, part.preview + (part.preview.length >= 280 ? "…" : ""))) : null);
  }

  function paintLog() {
    const rows = [logRow(st.steps.length ? `Planned ${st.steps.length} step${st.steps.length > 1 ? "s" : ""}` : "Planning the steps", st.planner)];
    for (const x of st.steps) {
      const waits = x.depends_on.length ? h("div", { class: "log-why" }, "After " + x.depends_on.map((q) => `step ${q.replace(/^s/, "")}`).join(", ")) : null;
      rows.push(logRow(`${x.id.replace(/^s/, "")}. ${x.title}`, x, waits));
    }
    if (st.merger.model) rows.push(logRow("Joined the results", st.merger));
    log.replaceChildren(...rows);
  }

  function paintSummary() {
    if (!st.finished || st.status !== "done") return;
    const used = new Set(parts().map((p) => p.model));
    const pct = st.local_share == null ? null : Math.round(st.local_share * 100);
    summary.hidden = false;
    const saved = st.stepsS != null && st.oneByOneS != null && st.steps.length > 1 ? st.oneByOneS - st.stepsS : null;
    summary.replaceChildren(
      h("span", null, h("b", null, used.size), ` models on ${st.providers.length} provider${st.providers.length === 1 ? "" : "s"}`),
      saved != null && saved > 0.05 ? h("span", { class: "num", title: `Steps took ${st.stepsS.toFixed(1)} s side by side, about ${st.oneByOneS.toFixed(1)} s one after another` },
        h("b", null, saved.toFixed(1) + " s"), " saved by running steps side by side") : "",
      h("span", { class: "num" }, h("b", null, fmtInt(st.tokens)), " tokens"),
      h("span", { class: "num" }, h("b", null, fmtUsd(st.cost)), " total cost"),
      pct == null ? "" : h("span", { class: "num", title: "Share of tokens handled by local models" },
        h("b", null, pct + "%"), " on this computer", h("span", { class: "split" }, h("i", { style: `width:${pct}%` }))));
  }

  let lastOpen = new Set();
  function paint() {
    title.textContent = st.task || "";
    document.title = `${st.task || "Task"} · LLMRoute`;
    // keep any output the reader has opened open across repaints
    lastOpen = new Set([...log.querySelectorAll("details[open]")].map((dd) => dd.closest(".log-row") && [...log.children].indexOf(dd.closest(".log-row"))));
    paintMeta(); paintFlow(); paintLog(); paintSummary();
    [...log.children].forEach((r, i) => { if (lastOpen.has(i)) r.querySelector("details")?.setAttribute("open", ""); });
  }

  function showAnswer() {
    answer.hidden = false;
    if (st.status !== "done") { answerText.replaceChildren(h("div", { class: "error" }, st.error || "The task failed.")); return; }
    const text = st.final || "";
    if (!fresh || REDUCED.matches) { answerText.textContent = text; return; }
    answerText.classList.add("caret");
    const per = Math.max(1, Math.ceil(text.length / 120));
    let i = 0;
    const stepFn = () => {
      if (!answerText.isConnected) return;
      i = Math.min(text.length, i + per);
      answerText.textContent = text.slice(0, i);
      if (i < text.length) requestAnimationFrame(stepFn); else answerText.classList.remove("caret");
    };
    requestAnimationFrame(stepFn);
  }

  return [
    h("a", { class: "back", href: "#/tasks" }, "‹ All tasks"),
    h("div", { class: "task-head" }, title, meta),
    h("div", { class: "card" }, flow),
    log,
    answer,
    summary,
  ];
}

/* ---------- support: the customer's chat, and the team's inbox ---------- */
const SUPPORT_EXAMPLES = [
  "How many days do I have to return an item?",
  "Where is my order TG-1002? I'm maya@example.com",
  "Please refund TG-1001, my email is maya@example.com",
  "Do you offer student discounts?",
];
let supportChat = null; // the conversation open in this browser

async function postJSON(path, body) {
  const r = await api(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  const j = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(j.error?.message || (typeof j.detail === "string" ? j.detail : `Request failed (${r.status})`));
  return j;
}

const SPEAKER = { customer: "Customer", agent: "Support agent", person: "Team" };
function bubble(m, mine) {
  const sources = m.data?.sources || [];
  return h("div", { class: `msg ${m.role === mine ? "mine" : ""} ${m.role}` },
    m.role === mine ? null : h("div", { class: "msg-who" }, SPEAKER[m.role]),
    h("div", { class: "msg-text" }, m.text),
    sources.length ? h("details", { class: "msg-src" }, h("summary", null, sources.length === 1 ? `Source: ${sources[0].title}` : `${sources.length} sources`),
      sources.map((s) => h("blockquote", null, `“${s.quote}”`, h("cite", null, s.title)))) : null);
}

function traceView(m) {
  const d = m?.data;
  if (!d?.trace?.length) return h("p", { class: "muted small" }, "Send a message to see how the agent decides what to say.");
  return [
    h("ol", { class: "trace" }, d.trace.map((t) => h("li", { class: t.kind === "check" ? (t.ok ? "ok" : "no") : t.kind },
      h("div", null, t.text),
      t.model ? h("div", { class: "muted small num" }, [shortModel(t.model), where(t.local), fmtMs(t.latency_ms), t.local ? "free" : fmtUsd(t.cost_usd)].join(" · ")) : null,
      t.sources?.length ? h("div", { class: "muted small" }, t.sources.join(" · ")) : null))),
    h("p", { class: "muted small num trace-total" }, `${fmtInt(d.tokens)} tokens · ${fmtUsd(d.cost_usd)}`),
  ];
}

// Redraw a scrolling list only when it changed, so an open source or a scroll position stays put.
function paintMessages(box, convo, mine, extra) {
  const key = `${convo.id}:${convo.messages.length}:${extra ? 1 : 0}`;
  if (box.dataset.key === key) return;
  box.dataset.key = key;
  box.replaceChildren(...convo.messages.map((m) => bubble(m, mine)), ...(extra ? [extra] : []));
  box.scrollTop = box.scrollHeight;
}

function messageBox(label, placeholder, onSend) {
  const box = h("textarea", { rows: 1, "aria-label": label, placeholder, maxlength: 4000 });
  const btn = h("button", { class: "btn btn-primary", type: "submit" }, "Send");
  const err = h("div", { role: "alert" });
  const send = async () => {
    const text = box.value.trim();
    if (!text || btn.disabled) return;
    btn.disabled = true; box.value = ""; err.replaceChildren();
    try { await onSend(text); }
    catch (e) { box.value = text; err.replaceChildren(h("div", { class: "error" }, e.message)); }
    btn.disabled = false; box.focus();
  };
  box.addEventListener("keydown", (e) => { if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); send(); } });
  const form = h("form", { class: "chat-input", onsubmit: (e) => { e.preventDefault(); send(); } }, box, btn);
  return { el: h("div", null, form, err), send: (t) => { box.value = t; return send(); } };
}

async function renderSupport() {
  const { shop } = await getJSON("/support/stats");
  const msgs = h("div", { class: "chat-msgs", "aria-live": "polite" });
  const note = h("div", { class: "chat-note", hidden: true });
  const trace = h("div");
  let convo = null, busy = false;

  const starters = () => h("div", { class: "chat-start" }, h("h3", null, "Hi! How can we help?"),
    h("div", { class: "examples" }, SUPPORT_EXAMPLES.map((t) => h("button", { class: "chip", type: "button", onclick: () => input.send(t) }, t))));
  const paint = () => {
    if (!convo) { delete msgs.dataset.key; msgs.replaceChildren(starters()); note.hidden = true; trace.replaceChildren(...[].concat(traceView())); return; }
    note.hidden = convo.status === "agent"; // before painting: it changes the space for messages
    paintMessages(msgs, convo, "customer", busy ? h("div", { class: "msg agent typing", "aria-label": "Writing a reply" }, h("i"), h("i"), h("i")) : null);
    note.textContent = convo.status === "waiting" ? "A person on the team has this conversation. Reply as them from the Inbox." : "This conversation is closed. Write again to reopen it.";
    trace.replaceChildren(...[].concat(traceView([...convo.messages].reverse().find((m) => m.role === "agent"))));
  };
  const input = messageBox("Message to support", "Ask about shipping, returns, an order…", async (text) => {
    const before = convo;
    busy = true;
    convo = { id: "new", status: "agent", ...before, messages: [...(before?.messages || []), { role: "customer", text }] };
    paint();
    try {
      convo = await postJSON("/support/messages", { text, conversation_id: before?.id || null });
      supportChat = convo.id;
    } catch (e) { convo = before; throw e; }
    finally { busy = false; delete msgs.dataset.key; paint(); }
  });
  const load = async () => {
    if (!supportChat || busy) return;
    try {
      const c = await getJSON(`/support/conversations/${supportChat}`);
      if (!busy && supportChat === c.id) { convo = c; paint(); }
    } catch { /* try again on the next tick */ }
  };
  const fresh = h("button", { class: "btn btn-ghost", type: "button", onclick: () => { if (!busy) { supportChat = null; convo = null; paint(); } } }, "New chat");
  await load();
  paint();
  const poll = setInterval(load, 2500);
  cleanup = () => clearInterval(poll);
  return h("div", { class: "support" },
    h("section", { class: "card chat" }, h("div", { class: "card-head" }, h("h2", null, `${shop} support`), fresh), msgs, note, input.el),
    card("How the last reply was made", trace));
}

const inboxId = () => new URLSearchParams(location.hash.split("?")[1] || "").get("id");
const CONVO_PILL = { waiting: () => pill("Needs a person", "warn"), agent: () => pill("With the agent", "neutral"), closed: () => pill("Closed", "neutral") };

async function renderInbox() {
  const list = h("div", { class: "task-list" });
  const pane = h("section", { class: "card chat" });
  const id = inboxId();
  let shown = "";

  const drawList = async () => {
    const rows = await getJSON("/support/conversations");
    setInboxCount(rows.filter((c) => c.status === "waiting").length);
    const key = JSON.stringify(rows);
    if (list.dataset.key === key) return;
    list.dataset.key = key;
    list.replaceChildren(...(rows.length ? rows.map((c) =>
      h("a", { class: `inbox-item ${c.id === id ? "active" : ""}`, href: `#/inbox?id=${c.id}` },
        h("span", { class: "t" }, c.preview || "New conversation"),
        h("span", { class: "inbox-meta" }, CONVO_PILL[c.status](), h("span", { class: "num" }, fmtTime(c.updated))))) :
      [empty("No conversations yet", "Start one in Support chat, and it will show up here.")]));
  };

  const msgs = h("div", { class: "chat-msgs" });
  const head = h("div");
  const drawPane = (c) => {
    if (shown !== c.status + c.reason) {
      shown = c.status + c.reason;
      const set = (status) => async () => { try { drawPane(await postJSON(`/support/conversations/${id}/status`, { status })); drawList(); } catch { /* the next refresh shows the real state */ } };
      head.replaceChildren(
        h("div", { class: "card-head" }, h("h2", null, "Conversation"), h("div", { class: "inbox-actions" },
          c.status === "waiting" ? h("button", { class: "btn", type: "button", onclick: set("agent") }, "Hand back to agent") : null,
          c.status !== "closed" ? h("button", { class: "btn", type: "button", onclick: set("closed") }, "Close") : null)),
        c.status === "waiting" && c.reason ? h("div", { class: "notice inbox-why" }, c.reason) : "");
    }
    paintMessages(msgs, c, "person");
  };
  if (id) {
    const input = messageBox("Reply to the customer", "Reply as the team…", async (text) => {
      drawPane(await postJSON(`/support/conversations/${id}/reply`, { text }));
      drawList();
    });
    pane.append(head, msgs, input.el);
    drawPane(await getJSON(`/support/conversations/${encodeURIComponent(id)}`));
  } else {
    pane.append(empty("Choose a conversation", "Conversations that need a person are at the top, with the reason the agent passed them on."));
  }
  await drawList();
  const poll = setInterval(async () => {
    try { await drawList(); if (id) drawPane(await getJSON(`/support/conversations/${encodeURIComponent(id)}`)); } catch { /* keep the last view */ }
  }, 2500);
  cleanup = () => clearInterval(poll);
  setTimeout(() => { msgs.scrollTop = msgs.scrollHeight; });
  return h("div", { class: "support inbox" }, list, pane);
}

function setInboxCount(n) {
  const el = document.getElementById("inbox-count");
  el.hidden = !n;
  el.textContent = n || "";
  el.setAttribute("aria-label", `${n} waiting for a person`);
}

/* ---------- shell ---------- */
async function show() {
  clearInterval(timer);
  if (cleanup) { cleanup(); cleanup = null; }
  const key = (location.hash.replace(/^#\//, "") || "overview").split("?")[0];
  const page = PAGES[key] || PAGES.overview;
  titleEl.textContent = page.title;
  document.title = `${page.title} · LLMRoute`;
  document.querySelectorAll("#nav a").forEach((a) => a.classList.toggle("active", a.dataset.page === (PAGES[key] ? key : "overview")));

  const hash = location.hash;
  const draw = async (first) => {
    try {
      const out = await page.render();
      if (location.hash !== hash) return; // the reader moved on while this page loaded
      if (page.live && !first) return; // do not wipe what the user is typing or watching
      view.replaceChildren(...[].concat(out).filter(Boolean));
    } catch (e) {
      view.replaceChildren(h("div", { class: "error" }, e.message));
    }
  };
  await draw(true);
  if (!page.live) timer = setInterval(() => draw(false), 5000);
}

async function heartbeat() {
  const s = document.getElementById("status");
  try {
    const j = await getJSON("/health");
    s.className = "status ok";
    document.getElementById("status-text").textContent = "Router running";
    document.getElementById("version").textContent = `Version ${j.version}`;
    getJSON("/support/stats").then((x) => setInboxCount(x.waiting)).catch(() => {});
  } catch {
    s.className = "status bad";
    document.getElementById("status-text").textContent = "Not reachable";
  }
}

const endpoint = location.origin + "/v1";
document.getElementById("endpoint").textContent = endpoint;
document.getElementById("copy-endpoint").addEventListener("click", async (e) => {
  try { await navigator.clipboard.writeText(endpoint); e.target.textContent = "Copied"; }
  catch { e.target.textContent = "Select and copy"; }
  setTimeout(() => (e.target.textContent = "Copy"), 1500);
});
window.addEventListener("hashchange", show);
heartbeat();
setInterval(heartbeat, 10000);
getJSON("/router/config").then((c) => {
  if (String(c.config_file || "").includes("demo")) {
    document.querySelector(".sidebar-foot").append(h("span", { class: "demo-badge", title: "Models are simulated. Nothing is sent anywhere." }, "DEMO MODE"));
  }
}).catch(() => {});
show();
