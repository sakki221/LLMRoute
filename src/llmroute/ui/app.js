"use strict";

const view = document.getElementById("view");
const titleEl = document.getElementById("page-title");
const PAGES = {
  overview: { title: "Overview", render: renderOverview },
  models: { title: "Models", render: renderModels },
  activity: { title: "Activity", render: renderActivity },
  try: { title: "Try a prompt", render: renderTry },
  settings: { title: "Settings", render: renderSettings },
};
let timer = null;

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
const fmtCost = (m) =>
  m.local ? "Free" : m.cost_in || m.cost_out ? `$${m.cost_in} / $${m.cost_out}` : "Not set";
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
  return h(
    "div",
    { class: "table-wrap" },
    h(
      "table",
      null,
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

function decisionRow(d) {
  return h(
    "tr",
    null,
    h("td", { class: "num muted" }, fmtTime(d.ts)),
    h("td", null, d.chosen ? h("span", { class: "mono" }, d.chosen) : statusPill(d.status)),
    h("td", null, tierLabel(d.tier)),
    h("td", { class: "reason" }, d.reason || ""),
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
      h("td", { class: "r num" }, fmtInt(m.context)),
      h("td", { class: "r num" }, m.capability + "B"),
      h("td", null, m.vision ? "Yes" : "–"),
      h("td", null, m.tools ? "Yes" : "–"),
      h("td", { class: "num" }, fmtCost(m)),
      h("td", null, health)
    );
  });
  return card(
    null,
    table(
      [{ label: "Model" }, { label: "Where" }, { label: "Context", right: true }, { label: "Strength", right: true }, { label: "Images" }, { label: "Tools" }, { label: "Cost per 1M tokens (in / out)" }, { label: "Status" }],
      rows,
      empty(
        "No models found",
        "Start a local model server such as Ollama, or declare hosted models in your settings file. The list refreshes every minute.",
        "ollama pull llama3.2:3b"
      )
    )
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
      h("td", { class: "reason" }, d.reason || ""),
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
    card("Tier mapping", tiers.length
      ? kv(tiers.map(([t, ids]) => [tierLabel(t), h("span", { class: "mono" }, ids.join(", "))]))
      : h("p", { class: "muted" }, "Not set. Models are ranked automatically for each difficulty.")),
    card("Server", kv([["Address", h("code", null, `http://${c.server.host}:${c.server.port}/v1`)], ["Version", c.version]])),
  ];
}

/* ---------- shell ---------- */
async function show() {
  clearInterval(timer);
  const key = (location.hash.replace(/^#\//, "") || "overview").split("?")[0];
  const page = PAGES[key] || PAGES.overview;
  titleEl.textContent = page.title;
  document.title = `${page.title} · LLMRoute`;
  document.querySelectorAll("#nav a").forEach((a) => a.classList.toggle("active", a.dataset.page === (PAGES[key] ? key : "overview")));

  const draw = async (first) => {
    try {
      const out = await page.render();
      if (key === "try" && !first) return; // do not wipe what the user is typing
      view.replaceChildren(...[].concat(out).filter(Boolean));
    } catch (e) {
      view.replaceChildren(h("div", { class: "error" }, e.message));
    }
  };
  await draw(true);
  if (key !== "try") timer = setInterval(() => draw(false), 5000);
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
show();
