"use strict";

const view = document.getElementById("view");
const titleEl = document.getElementById("page-title");
const PAGES = {
  overview: { title: "Overview", render: renderOverview },
  models: { title: "Models", render: renderModels },
  tasks: { title: "Tasks", render: renderTasks, live: true },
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

/* ---------- tasks: split a job, route each step, watch it run ---------- */
const SVG_NS = "http://www.w3.org/2000/svg";
const REDUCED = window.matchMedia("(prefers-reduced-motion: reduce)");
const EXAMPLES = [
  "Compare SQLite and Postgres for a small side project and recommend one",
  "Plan a 4-week study schedule to learn SQL from zero",
  "Write a polite email declining a job offer, and explain the tone you chose",
  "Explain overfitting to a beginner, with one example and one way to fix it",
];
const NODE_H = 104;

function svg(tag, attrs) {
  const el = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs || {})) el.setAttribute(k, v);
  return el;
}
const shortModel = (id) => (id ? id.split("/").slice(1).join("/") || id : "");
const where = (local) => (local == null ? "" : local ? "local" : "hosted");

function renderTasks() {
  const ui = {};
  let source = null;
  let st = null; // the run being shown
  let tick = null;
  let models = [];
  cleanup = () => { if (source) source.close(); clearInterval(tick); };

  /* form */
  const box = h("textarea", { id: "task", placeholder: "Describe a job, for example: compare two databases for my side project and recommend one." });
  const prefer = h("select", { id: "t-prefer" },
    h("option", { value: "" }, "Use my default"), h("option", { value: "local" }, "Prefer local"),
    h("option", { value: "cheapest" }, "Prefer cheapest"), h("option", { value: "best" }, "Prefer best"));
  const localOnly = h("input", { type: "checkbox" });
  const runBtn = h("button", { class: "btn btn-primary", type: "button" }, "Run task");
  const chips = EXAMPLES.map((t) => h("button", { class: "chip", type: "button", onclick: () => { box.value = t; box.focus(); } }, t.length > 48 ? t.slice(0, 46) + "…" : t));
  const formErr = h("div");

  runBtn.addEventListener("click", async () => {
    const task = box.value.trim();
    if (!task) { box.focus(); return; }
    runBtn.disabled = true;
    formErr.replaceChildren();
    try {
      const r = await api("/router/tasks", { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ task, prefer: prefer.value || null, local_only: localOnly.checked }) });
      const j = await r.json();
      if (!r.ok) throw new Error(j.error?.message || `Request failed (${r.status})`);
      open(j.id, true);
    } catch (e) {
      formErr.replaceChildren(h("div", { class: "error", style: "margin-top:12px" }, e.message));
      runBtn.disabled = false;
    }
  });

  const form = h("section", { class: "card task-form" },
    h("div", { class: "card-head" }, h("h2", null, "Give LLMRoute a job"),
      h("span", { class: "muted small" }, "It splits the job into steps, sends each step to the model that fits, runs them side by side, then joins the answers.")),
    h("div", { class: "card-body" },
      box,
      h("div", { class: "examples" }, h("span", { class: "muted small" }, "Try:"), chips),
      h("div", { class: "controls" },
        h("div", { class: "field" }, h("label", { for: "t-prefer" }, "Preference"), prefer),
        h("label", { class: "check" }, localOnly, "Keep everything on this computer"),
        h("span", { class: "spacer" }), runBtn),
      formErr));

  /* live stage */
  ui.state = h("span", { class: "run-state" }, h("span", { class: "rs-dot" }), h("span", null, "Idle"));
  ui.taskText = h("span", { class: "task-text" }, "");
  ui.graph = h("div", { class: "graph" });
  ui.dock = h("div", { class: "dock" });
  ui.metrics = h("div", { class: "metrics" });
  ui.stage = h("section", { class: "stage", hidden: true },
    h("div", { class: "stage-head" }, h("h2", null, "Live run"), ui.taskText, ui.state),
    h("div", { class: "graph-scroll" }, ui.graph), ui.dock, ui.metrics);
  ui.reply = h("div", { class: "reply" });
  ui.answer = h("section", { class: "card", hidden: true },
    h("div", { class: "card-head" }, h("h2", null, "Final answer")), h("div", { class: "answer" }, ui.reply));
  ui.steps = h("div", { class: "steps-detail" });
  ui.stepsCard = h("section", { class: "card", hidden: true },
    h("div", { class: "card-head" }, h("h2", null, "Who did what, and why")), h("div", { class: "card-body" }, ui.steps));
  ui.list = h("div", { class: "task-list" });
  const recent = h("section", { class: "card" },
    h("div", { class: "card-head", style: "padding-bottom:12px" }, h("h2", null, "Recent tasks"), h("span", { class: "muted small" }, "Kept until the router restarts")),
    ui.list);

  async function loadList() {
    try {
      const runs = await getJSON("/router/tasks");
      ui.list.replaceChildren(...(runs.length ? runs.slice(0, 8).map((r) =>
        h("button", { class: "task-item", type: "button", onclick: () => open(r.id, false) },
          h("span", { class: "t" }, r.task),
          h("span", { class: "muted small num" }, `${r.steps} steps · ${fmtUsd(r.cost_usd)}${r.local_share != null ? ` · ${Math.round(r.local_share * 100)}% local` : ""}`),
          statusPill(r.status === "done" ? "ok" : r.status === "failed" ? "failed" : r.status))) :
        [h("div", { class: "empty" }, h("p", null, "No tasks yet. Pick an example above to watch one run."))]));
    } catch { /* the list is a nice-to-have */ }
  }

  getJSON("/router/models").then((m) => { models = m; }).catch(() => {});
  loadList();

  /* open a run and follow its events */
  function open(id, fresh) {
    if (source) source.close();
    clearInterval(tick);
    st = { id, fresh, status: "planning", steps: [], planner: { status: "pending" }, merger: { status: "pending" }, nodes: {}, edges: [] };
    ui.stage.hidden = false;
    ui.answer.hidden = true;
    ui.stepsCard.hidden = true;
    ui.reply.textContent = "";
    layout();
    ui.stage.scrollIntoView({ behavior: REDUCED.matches ? "auto" : "smooth", block: "start" });
    source = new EventSource(`/router/tasks/${id}/events`);
    source.onmessage = (m) => apply(JSON.parse(m.data));
    source.onerror = () => { if (st && st.finished) source.close(); };
    tick = setInterval(paintMetrics, 100);
  }

  function apply(e) {
    const s = st;
    if (!s || e.run !== s.id) return;
    const step = e.step && s.steps.find((x) => x.id === e.step);
    switch (e.type) {
      case "created": s.task = e.task; s.private = e.private; s.created = e.ts; break;
      case "planner_started": case "merger_started": {
        const stg = s[e.type.split("_")[0]];
        Object.assign(stg, { status: "running", model: e.model, local: e.local, summary: e.summary, started: e.ts });
        if (e.type === "merger_started") s.status = "merging";
        break;
      }
      case "planner_done": case "merger_done":
        Object.assign(s[e.type.split("_")[0]], { status: "done", model: e.model, local: e.local, latency_ms: e.latency_ms, tokens: e.tokens, cost_usd: e.cost_usd });
        break;
      case "plan":
        s.steps = e.steps.map((x) => ({ ...x }));
        s.status = "running";
        layout();
        break;
      case "step_started": Object.assign(step, { status: "running", model: e.model, local: e.local, started: e.ts }); break;
      case "step_done":
        Object.assign(step, { status: "done", model: e.model, local: e.local, latency_ms: e.latency_ms, tokens: e.tokens, cost_usd: e.cost_usd, fallbacks: e.fallbacks, preview: e.preview });
        break;
      case "step_failed": Object.assign(step, { status: "failed", error: e.error }); break;
      case "finished":
        Object.assign(s, { status: e.status, error: e.error, final: e.final, finished: e.ts, cost: e.cost_usd, tokens: e.tokens, local_share: e.local_share });
        source.close();
        clearInterval(tick);
        runBtn.disabled = false;
        showAnswer();
        loadList();
        break;
    }
    paint();
  }

  /* layout: planner, then steps by how many steps they wait on, then merger, then answer */
  function layout() {
    const s = st;
    const depth = {};
    const byId = Object.fromEntries(s.steps.map((x) => [x.id, x]));
    const d = (x) => depth[x.id] ?? (depth[x.id] = x.depends_on.length ? 1 + Math.max(...x.depends_on.map((p) => (byId[p] ? d(byId[p]) : 0))) : 0);
    s.steps.forEach(d);
    const stepCols = s.steps.length ? Math.max(...Object.values(depth)) + 1 : 1;
    const cols = [[{ key: "planner", kind: "Planner" }]];
    if (!s.steps.length) cols.push([{ key: "ghost", kind: "Steps" }]);
    else for (let c = 0; c < stepCols; c++) cols.push(s.steps.filter((x) => depth[x.id] === c).map((x) => ({ key: x.id, kind: "Step", step: x })));
    if (s.steps.length !== 1) cols.push([{ key: "merger", kind: "Merger" }]);
    cols.push([{ key: "answer", kind: "Answer" }]);

    const width = Math.max(ui.graph.parentElement.clientWidth || 1100, cols.length * 172);
    const colW = width / cols.length;
    const nodeW = Math.min(196, colW - 34);
    const rows = Math.max(...cols.map((c) => c.length));
    const height = rows * (NODE_H + 22) + 40;
    ui.graph.style.width = width + "px";
    ui.graph.style.height = height + "px";

    const old = s.nodes;
    s.nodes = {};
    const pos = {};
    const kids = [];
    cols.forEach((col, ci) => {
      const top = (height - col.length * (NODE_H + 22) + 22) / 2;
      col.forEach((n, ri) => {
        const x = ci * colW + (colW - nodeW) / 2;
        const y = top + ri * (NODE_H + 22);
        pos[n.key] = { x, y, w: nodeW };
        const el = old[n.key] && old[n.key].isConnected && n.key !== "ghost" ? old[n.key] : buildNode(n);
        if (!old[n.key] && n.key !== "planner" && !REDUCED.matches) {
          el.classList.add("appear");
          el.style.animationDelay = `${ri * 70 + (ci - 1) * 90}ms`;
        }
        el.style.cssText += `;left:${x}px;top:${y}px;width:${nodeW}px`;
        s.nodes[n.key] = el;
        kids.push(el);
      });
    });

    // edges
    const edges = [];
    const add = (from, to) => edges.push({ from, to });
    if (!s.steps.length) { add("planner", "ghost"); add("ghost", "merger"); }
    for (const x of s.steps) {
      if (!x.depends_on.length) add("planner", x.id);
      for (const p of x.depends_on) add(p, x.id);
      if (!s.steps.some((y) => y.depends_on.includes(x.id))) add(x.id, pos.merger ? "merger" : "answer");
    }
    if (pos.merger) add("merger", "answer");

    const g = svg("svg", { class: "edges", width, height, viewBox: `0 0 ${width} ${height}` });
    const defs = svg("defs");
    const grad = svg("linearGradient", { id: "flow-grad", x1: "0", x2: "1", y1: "0", y2: "0" });
    grad.append(svg("stop", { offset: "0", "stop-color": "#22d3ee" }), svg("stop", { offset: "1", "stop-color": "#a78bfa" }));
    const glow = svg("filter", { id: "glow", x: "-50%", y: "-50%", width: "200%", height: "200%" });
    glow.append(svg("feGaussianBlur", { stdDeviation: "2.2", result: "b" }));
    const merge = svg("feMerge");
    merge.append(svg("feMergeNode", { in: "b" }), svg("feMergeNode", { in: "SourceGraphic" }));
    glow.append(merge);
    defs.append(grad, glow);
    g.append(defs);
    s.edges = edges.map((e, i) => {
      const a = pos[e.from], b = pos[e.to];
      const x1 = a.x + a.w, y1 = a.y + NODE_H / 2, x2 = b.x, y2 = b.y + NODE_H / 2;
      const mid = (x2 - x1) / 2;
      const path = svg("path", { id: `edge-${i}`, class: "edge", d: `M${x1},${y1} C${x1 + mid},${y1} ${x2 - mid},${y2} ${x2},${y2}` });
      g.append(path);
      return { ...e, path, id: `edge-${i}`, particles: null };
    });
    ui.graph.replaceChildren(g, ...kids);
  }

  function buildNode(n) {
    const meta = h("span", { class: "n-meta" });
    const model = h("div", { class: "n-model" });
    const check = svg("svg", { class: "n-check", viewBox: "0 0 16 16" });
    check.append(svg("path", { d: "M3 8.5l3.2 3L13 4.5", "stroke-linecap": "round", "stroke-linejoin": "round" }));
    const title = {
      planner: "Planning the steps",
      ghost: "Waiting for the plan",
      merger: "Joining results",
      answer: "Final answer",
    }[n.key] || n.step.title;
    const el = h("div", { class: `node ${n.key === "answer" || n.key === "planner" ? "terminal" : ""} pending` },
      h("div", { class: "n-kind" }, n.step ? `Step ${n.step.id.replace(/^s/, "")}` : n.kind),
      h("div", { class: "n-title", title }, title),
      model,
      h("div", { class: "n-foot" }, meta, check));
    el._meta = meta; el._model = model;
    return el;
  }

  function nodeState(key) {
    const s = st;
    if (key === "planner" || key === "merger") return s[key];
    if (key === "ghost") return { status: "pending" };
    if (key === "answer") return { status: s.finished ? (s.status === "done" ? "done" : "failed") : "pending" };
    return s.steps.find((x) => x.id === key) || { status: "pending" };
  }

  function paint() {
    const s = st;
    for (const [key, el] of Object.entries(s.nodes)) {
      const n = nodeState(key);
      const was = el.dataset.status;
      const kind = where(n.local);
      el.classList.remove("pending", "running", "done", "failed", "skipped", "local", "hosted");
      el.classList.add(n.status || "pending");
      if (kind) el.classList.add(kind);
      if (was !== "done" && n.status === "done" && !REDUCED.matches && s.fresh) {
        el.classList.add("flash");
        setTimeout(() => el.classList.remove("flash"), 800);
      }
      el.dataset.status = n.status;
      el.setAttribute("aria-label", `${el.querySelector(".n-title").textContent}: ${n.status}${n.model ? ", " + n.model : ""}`);
      if (key === "answer") {
        el._model.textContent = s.finished ? (s.status === "done" ? "Ready" : "Failed") : "";
        el._meta.textContent = s.finished && s.cost != null ? fmtUsd(s.cost) : "";
      } else if (n.model) {
        el._model.replaceChildren(h("span", { class: `pill ${kind}`, title: n.model }, h("span", { class: "pdot" }), shortModel(n.model)));
        el._meta.replaceChildren(n.status === "running"
          ? h("span", { class: "thinking", "aria-hidden": "true" }, h("i"), h("i"), h("i"))
          : n.latency_ms != null ? fmtMs(n.latency_ms) : n.status === "failed" ? "Failed" : "");
      } else if (key === "merger" && n.status === "skipped") {
        el._meta.textContent = "Not needed";
      }
    }
    for (const e of s.edges) {
      const to = nodeState(e.to);
      const from = nodeState(e.from);
      const active = to.status === "running" && (from.status === "done" || e.from === "planner");
      const flowing = active;
      e.path.classList.toggle("active", flowing);
      e.path.classList.toggle("done", to.status === "done" || (e.to === "answer" && from.status === "done"));
      e.path.classList.remove("local", "hosted");
      const kind = where(to.local ?? from.local);
      if (kind) e.path.classList.add(kind);
      particles(e, flowing);
    }
    ui.taskText.textContent = s.task || "";
    ui.taskText.title = s.task || "";
    const label = { planning: "Planning", running: "Working", merging: "Joining results", done: "Done", failed: "Failed" }[s.status] || s.status;
    ui.state.className = `run-state ${s.finished ? s.status : "live"}`;
    ui.state.lastChild.textContent = label;
    ui.stage.classList.toggle("live", !s.finished && !REDUCED.matches);
    paintDock();
    paintMetrics();
    paintSteps();
  }

  /* little lights that travel along an edge while work flows through it */
  function particles(e, on) {
    if (REDUCED.matches) return;
    if (on && !e.particles) {
      e.particles = [0, 1, 2].map((i) => {
        const c = svg("circle", { r: i === 0 ? 3.2 : 2.2, class: "particle", opacity: i === 0 ? 1 : 0.7 });
        const m = svg("animateMotion", { dur: "1.3s", repeatCount: "indefinite", begin: `${i * 0.43}s`, calcMode: "spline", keyTimes: "0;1", keySplines: "0.4 0 0.6 1" });
        const mp = svg("mpath");
        mp.setAttributeNS("http://www.w3.org/1999/xlink", "href", "#" + e.id);
        mp.setAttribute("href", "#" + e.id);
        m.append(mp);
        c.append(m);
        e.path.parentNode.append(c);
        return c;
      });
    } else if (!on && e.particles) {
      e.particles.forEach((c) => c.remove());
      e.particles = null;
    }
  }

  function parts() {
    const s = st;
    return [s.planner, ...s.steps, s.merger].filter((p) => p && p.model);
  }

  function paintDock() {
    const used = parts();
    const ids = [...new Set([...models.map((m) => m.id), ...used.map((p) => p.model)])];
    const total = used.length || 1;
    ui.dock.replaceChildren(...ids.map((id) => {
      const m = models.find((x) => x.id === id) || { id, local: used.find((p) => p.model === id)?.local };
      const mine = used.filter((p) => p.model === id);
      const busy = mine.some((p) => p.status === "running");
      const cost = mine.reduce((a, p) => a + (p.cost_usd || 0), 0);
      return h("div", { class: `bay ${m.local ? "local" : "hosted"} ${busy ? "busy" : ""}` },
        h("div", { class: "b-top" }, h("span", { class: "b-led" }), h("span", { class: "b-name", title: id }, shortModel(id))),
        h("div", { class: "b-sub" }, h("span", null, m.local ? "This computer" : "Hosted"),
          h("span", { class: "num" }, mine.length ? `${mine.length} job${mine.length > 1 ? "s" : ""} · ${m.local ? "free" : fmtUsd(cost)}` : "idle")),
        h("div", { class: "b-meter" }, h("i", { style: `width:${(mine.length / total) * 100}%` })));
    }));
  }

  function paintMetrics() {
    const s = st;
    if (!s) return;
    const p = parts();
    const done = s.steps.filter((x) => x.status === "done").length;
    const cost = s.cost ?? p.reduce((a, x) => a + (x.cost_usd || 0), 0);
    const tokens = s.tokens ?? p.reduce((a, x) => a + (x.tokens || 0), 0);
    const tl = p.reduce((a, x) => a + (x.local ? x.tokens || 0 : 0), 0);
    const share = s.local_share ?? (tokens ? tl / tokens : null);
    const end = s.finished || Date.now() / 1000;
    const secs = s.created ? Math.max(0, end - s.created) : 0;
    const metric = (label, value, extra) => h("div", { class: "metric" }, h("div", { class: "m-label" }, label), h("div", { class: "m-value num" }, value), extra);
    const pct = share == null ? 0 : Math.round(share * 100);
    ui.metrics.replaceChildren(
      metric("Steps done", s.steps.length ? `${done} / ${s.steps.length}` : "–"),
      metric("Time", secs.toFixed(1) + " s"),
      metric("Cost", fmtUsd(cost)),
      metric("On this computer", share == null ? "–" : pct + "%",
        h("div", { class: "split-bar", title: "Share of tokens: green is local, violet is hosted" },
          h("span", { class: "l", style: `width:${pct}%` }), h("span", { class: "h", style: `width:${share == null ? 0 : 100 - pct}%` }))),
      metric("Tokens", fmtInt(tokens)));
  }

  function paintSteps() {
    const s = st;
    if (!s.steps.length) return;
    ui.stepsCard.hidden = false;
    const all = [
      { idx: "P", title: "Plan the job", ...s.planner, summary: s.planner.summary },
      ...s.steps.map((x) => ({ idx: x.id.replace(/^s/, ""), ...x })),
      ...(s.merger.model ? [{ idx: "M", title: "Join the results", ...s.merger }] : []),
    ];
    ui.steps.replaceChildren(...all.map((x) =>
      h("div", { class: "step-row" },
        h("span", { class: "idx" }, x.idx),
        h("div", null,
          h("div", null, h("strong", null, x.title), " ", x.model ? pill(shortModel(x.model), where(x.local)) : null,
            x.fallbacks ? h("span", { class: "muted small" }, ` (after ${x.fallbacks} fallback${x.fallbacks > 1 ? "s" : ""})`) : null),
          x.summary ? h("div", { class: "why" }, x.summary) : null,
          x.error ? h("div", { class: "why", style: "color:var(--bad)" }, x.error) : null,
          x.preview ? h("details", { class: "why" }, h("summary", null, "Peek at the result"), h("div", { class: "reply" }, x.preview + (x.preview.length >= 280 ? "…" : ""))) : null),
        h("span", { class: "muted small num" }, x.status === "running" ? "working…" : x.latency_ms != null ? `${fmtMs(x.latency_ms)} · ${x.local ? "free" : fmtUsd(x.cost_usd)}` : x.status))));
  }

  function showAnswer() {
    const s = st;
    ui.answer.hidden = false;
    if (s.status !== "done") {
      ui.reply.replaceChildren(h("div", { class: "error" }, s.error || "The task failed."));
      return;
    }
    const text = s.final || "";
    if (!s.fresh || REDUCED.matches) { ui.reply.textContent = text; return; }
    // type the answer out, finishing in about 1.5 seconds whatever its length
    ui.reply.classList.add("caret");
    const per = Math.max(2, Math.ceil(text.length / 90));
    let i = 0;
    const step = () => {
      if (st !== s) return;
      i = Math.min(text.length, i + per);
      ui.reply.textContent = text.slice(0, i);
      if (i < text.length) requestAnimationFrame(step);
      else ui.reply.classList.remove("caret");
    };
    requestAnimationFrame(step);
  }

  // open a task straight from a link like #/tasks?id=abc
  const linked = new URLSearchParams(location.hash.split("?")[1] || "").get("id");
  if (linked) setTimeout(() => open(linked, false), 0);

  return [form, ui.stage, ui.stepsCard, ui.answer, recent];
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

  const draw = async (first) => {
    try {
      const out = await page.render();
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
