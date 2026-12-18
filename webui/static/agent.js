/* Agent tab: the processing agent's tasks, their live chat (Server-Sent Events), settings, skills and notes */
const Agent = (() => {
  const A = {
    settings: null, omp: null, tasks: [], cur: null, es: null, entries: [], byKey: new Map(), status: {}, task: null,
    view: "empty", attach: [], pollT: 0, tick: 0, renderQ: new Set(), raf: 0, skills: [], skillCur: null, opened: false,
    stick: true, mode: "steer",
  };
  const STATE = { queued: "queued", starting: "starting", working: "working", waiting: "waiting for you", done: "done",
                  stopped: "stopped", cancelled: "cancelled", error: "error" };
  const ago = t => { if (!t) return ""; const s = Date.now() / 1000 - t; return s < 60 ? "just now" : s < 3600 ? `${Math.round(s / 60)} min ago` : s < 86400 ? `${Math.round(s / 3600)} h ago` : new Date(t * 1000).toLocaleDateString(); };
  const dur = ms => { const s = Math.round(ms / 1000); return s < 60 ? `${s} s` : s < 3600 ? `${Math.floor(s / 60)} min ${s % 60} s` : `${Math.floor(s / 3600)} h ${Math.floor(s % 3600 / 60)} min`; };
  const key = e => `${e.kind}:${e.id}`;
  const capUrl = n => `/api/agent/tasks/${A.cur}/captures/${encodeURIComponent(n)}`;
  const dl = (p, inline) => `/api/download?${inline ? "inline=1&" : ""}path=${encodeURIComponent(p)}`;

  /* ---------------------------------------------------------------- markdown (small, escaped first) */
  function md(src) {
    const blocks = [];
    let s = String(src || "").replace(/```([\w-]*)\n?([\s\S]*?)```/g, (_, lang, code) => { blocks.push(`<pre class="code">${esc(code.replace(/\n$/, ""))}</pre>`); return `\u0000${blocks.length - 1}\u0000`; });
    s = esc(s);
    const inline = t => t
      .replace(/`([^`\n]+)`/g, "<code>$1</code>")
      .replace(/\*\*([^*\n]+)\*\*/g, "<b>$1</b>")
      .replace(/(^|[\s(])\*([^*\n]+)\*(?=[\s).,;:!?]|$)/g, "$1<i>$2</i>")
      .replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g, '<a href="$2" target="_blank" rel="noopener">$1</a>');
    const out = [];
    let list = null, para = [];
    const flushPara = () => { if (para.length) { out.push(`<p>${inline(para.join("<br>"))}</p>`); para = []; } };
    const flushList = () => { if (list) { out.push(`<${list.t}>${list.items.map(i => `<li>${inline(i)}</li>`).join("")}</${list.t}>`); list = null; } };
    for (const line of s.split("\n")) {
      let m;
      if (/^\u0000\d+\u0000$/.test(line.trim())) { flushPara(); flushList(); out.push(line.trim()); continue; }
      if ((m = line.match(/^(#{1,4})\s+(.*)/))) { flushPara(); flushList(); out.push(`<h${m[1].length + 2}>${inline(m[2])}</h${m[1].length + 2}>`); continue; }
      if ((m = line.match(/^\s*[-*]\s+(.*)/))) { flushPara(); if (!list || list.t !== "ul") { flushList(); list = { t: "ul", items: [] }; } list.items.push(m[1]); continue; }
      if ((m = line.match(/^\s*\d+[.)]\s+(.*)/))) { flushPara(); if (!list || list.t !== "ol") { flushList(); list = { t: "ol", items: [] }; } list.items.push(m[1]); continue; }
      if (/^\s*\|.*\|\s*$/.test(line)) { flushList(); para.push(line); continue; }
      if (!line.trim()) { flushPara(); flushList(); continue; }
      flushList(); para.push(line);
    }
    flushPara(); flushList();
    return out.join("").replace(/\u0000(\d+)\u0000/g, (_, i) => blocks[+i]);
  }

  /* ---------------------------------------------------------------- init / polling */
  async function init() {
    await loadSettings();
    $("#agentNew").onclick = () => showNew();
    $("#agentSettingsBtn").onclick = () => showSettings();
    $("#agentSkillsBtn").onclick = () => showSkills();
    $("#agentGalleryBtn").onclick = () => showGallery();
    $("#agentProcess").onclick = () => { switchTab("agent"); showNew(S.folder); };
    poll();
    const q = new URLSearchParams(location.search).get("agent");
    if (q) { switchTab("agent"); open(q); }
  }

  async function loadSettings() {
    try {
      const r = await api("/api/agent/settings");
      A.settings = r.settings; A.omp = r.omp; A.levels = r.reasoning_levels; A.formats = r.thinking_formats;
    } catch (e) { A.settings = null; }
    const on = !!(A.settings && A.settings.enabled);
    $("#agentProcess").hidden = !on;
    $("#agentProcess").disabled = !(A.settings && A.settings.configured && A.omp && A.omp.ok);
    A.hint = !A.settings ? "" : A.settings.env_disabled ? "The agent is switched off by the server's AGENT_ENABLED setting."
      : !on ? "The agent is switched off: turn it on in Settings." : !A.settings.configured ? "Set the LLM endpoint and model in Settings to start."
      : !(A.omp && A.omp.ok) ? "Oh My Pi (omp) is not installed in this image." : "Start a task with + New task, or ✦ Process with the agent on a dataset.";
    const hint = $("#agentEmptyHint"); if (hint) hint.textContent = A.hint;          // only in the empty view
  }

  async function poll() {
    clearTimeout(A.pollT);
    try {
      const r = await api("/api/agent/tasks");
      A.tasks = r.tasks || [];
      A.queue = { working: r.working, max: r.max_working };
      renderList();
      const active = A.tasks.filter(t => ["working", "starting", "queued"].includes(t.state)).length;
      const pill = $("#agentCount"); pill.hidden = !active; pill.textContent = active;
    } catch (e) { /* the server restarts: try again */ }
    const visible = $("#tab-agent").classList.contains("active");
    A.pollT = setTimeout(poll, visible ? 4000 : 15000);
  }

  function show() { loadSettings(); poll(); if (A.view === "empty" && A.tasks.length && !A.opened) { /* keep empty: let the user pick */ } }

  /* ---------------------------------------------------------------- task list */
  function renderList() {
    const q = A.queue || {};
    const queued = A.tasks.filter(t => t.state === "queued").length;
    $("#agentQueueInfo").textContent = A.tasks.length ? `${q.working || 0} of ${q.max || 1} working${queued ? ` · ${queued} queued` : ""}` : "";
    $("#agentTasks").innerHTML = A.tasks.length ? A.tasks.map(t => {
      const fin = (t.outputs || []).find(o => o.final);
      return `<div class="atask ${t.id === A.cur ? "active" : ""}" data-id="${esc(t.id)}">
        ${fin ? `<img src="${dl(fin.jpg, true)}" alt="" loading="lazy">` : `<div class="athumb">✦</div>`}
        <div class="ameta"><b>${esc(t.title || t.object || "Task")}</b>
          <span class="small muted">${esc((t.goal || "").slice(0, 70))}</span>
          <span class="small"><span class="state ${esc(t.state)}">${STATE[t.state] || esc(t.state)}${t.state === "queued" && t.position ? ` #${t.position}` : ""}</span>
          <span class="muted">${t.origin && t.origin !== "ui" ? esc(t.origin) + " · " : ""}${ago(t.updated || t.created)}</span></span></div></div>`;
    }).join("") : `<div class="small muted" style="padding:12px">No tasks yet.</div>`;
    $$(".atask").forEach(el => el.onclick = () => open(el.dataset.id));
    if (A.cur) { const t = A.tasks.find(x => x.id === A.cur); if (t && A.view === "chat") { A.task = { ...A.task, ...t }; renderHeader(); } }
  }

  /* ---------------------------------------------------------------- views */
  function setView(v, html) {
    A.view = v;
    if (v !== "chat") closeStream();
    $("#agentMain").innerHTML = html;
  }

  function showNew(folder) {
    if (A.view === "chat") A.cur = null;
    const ds = (S.datasets || []);
    const cur = folder || S.folder || "";
    const opts = `<option value="">— no dataset (tell the agent what to do) —</option>` + (cur && !ds.some(d => d.path === cur) ? `<option value="${esc(cur)}" selected>${esc(cur)}</option>` : "") +
      ds.map(d => `<option value="${esc(d.path)}" ${d.path === cur ? "selected" : ""}>${esc(d.object || d.name)} — ${d.n_fits}× ${d.exptime || "?"}s ${esc(d.filter || "")} (${d.total_min || "?"} min)</option>`).join("");
    const disabled = !(A.settings && A.settings.enabled && A.settings.configured);
    setView("new", `<div class="agent-form card">
      <h3>New agent task</h3>
      ${disabled ? `<div class="warnbox">${!A.settings || !A.settings.enabled ? "The agent is switched off." : "Set the LLM endpoint and model first."} <a href="#" id="toSettings">Open settings</a></div>` : ""}
      <label>Dataset <select id="anFolder">${opts}</select></label>
      <label class="col">Goal and guidance <textarea id="anGoal" rows="6" placeholder="e.g. A natural-colour image of the nebula with small stars and a neutral background. Keep the faint outer dust. HOO palette for the dual-band data."></textarea></label>
      <label class="check"><input type="checkbox" id="anUnattended"> Work unattended (the agent decides everything itself and never stops to ask)</label>
      <label class="check"><input type="checkbox" id="anNow"> Start now even if other tasks are working (skip the agent queue)</label>
      <div class="row gap" style="justify-content:flex-end"><button class="btn ghost" id="anCancel">Cancel</button><button class="btn primary" id="anGo" ${disabled ? "disabled" : ""}>✦ Start</button></div>
    </div>`);
    const ts = $("#toSettings"); if (ts) ts.onclick = e => { e.preventDefault(); showSettings(); };
    $("#anCancel").onclick = () => { A.cur ? open(A.cur) : setView("empty", emptyHtml()); };
    $("#anGo").onclick = async () => {
      const body = { folder: $("#anFolder").value, goal: $("#anGoal").value, unattended: $("#anUnattended").checked, start_now: $("#anNow").checked };
      if (!body.folder && !body.goal.trim()) return toast("Pick a dataset or describe the task", true);
      $("#anGo").disabled = true;
      try {
        const t = await api("/api/agent/tasks", { method: "POST", body });
        toast(t.state === "queued" ? `Task queued (#${t.position || "?"})` : "The agent is starting");
        await poll(); open(t.id);
      } catch (e) { toast(e.message, true); $("#anGo").disabled = false; }
    };
  }

  function emptyHtml() {
    return `<div class="agent-empty"><div class="big">✦</div><p>Pick a task on the left, or start a new one.</p><p class="muted small">${esc(A.hint || "")}</p></div>`;
  }

  /* ---------------------------------------------------------------- chat */
  function open(id) {
    A.cur = id; A.opened = true; A.entries = []; A.byKey = new Map(); A.status = {}; A.attach = []; A.stick = true;
    setView("chat", `<div class="achat">
      <div class="achat-head" id="acHead"></div>
      <div class="achat-body">
        <div class="achat-log" id="acLog"></div>
        <aside class="achat-side" id="acSide"></aside>
      </div>
      <div class="achat-status small" id="acStatus"></div>
      <div class="achat-compose">
        <div class="attachments" id="acAttach"></div>
        <div class="row gap">
          <textarea id="acInput" rows="2" placeholder="Guide the agent… (Enter sends, Shift+Enter: new line; paste or attach images)"></textarea>
          <div class="col gap">
            <button class="btn primary" id="acSend">Send</button>
            <div class="row gap"><label class="btn tiny ghost" title="Attach images">📎<input type="file" id="acFile" accept="image/*" multiple hidden></label>
            <select id="acMode" class="tiny" title="While the agent works: steer = read at its next step; after this turn = queued until it ends its turn"><option value="steer">steer</option><option value="followUp">after turn</option></select></div>
          </div>
        </div>
      </div>
    </div>`);
    A.task = A.tasks.find(t => t.id === id) || { id };
    renderHeader(); renderSide(); renderList();
    const log = $("#acLog");
    log.onscroll = () => { A.stick = log.scrollHeight - log.scrollTop - log.clientHeight < 80; };
    const inp = $("#acInput");
    inp.onkeydown = e => { if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); send(); } };
    inp.onpaste = e => { for (const it of e.clipboardData.items) if (it.type.startsWith("image/")) { addFile(it.getAsFile()); e.preventDefault(); } };
    $("#acSend").onclick = send;
    $("#acFile").onchange = e => { for (const f of e.target.files) addFile(f); e.target.value = ""; };
    $("#acMode").onchange = e => A.mode = e.target.value;
    history.replaceState(null, "", location.pathname + `?agent=${id}`);
    connect(id);
    clearInterval(A.tick); A.tick = setInterval(renderStatus, 1000);
  }

  function closeStream() {
    if (A.es) { A.es.close(); A.es = null; }
    clearInterval(A.tick);
    if (location.search.includes("agent=")) history.replaceState(null, "", location.pathname);
  }

  function connect(id) {
    closeStream();
    const es = new EventSource(`/api/agent/tasks/${id}/events`);
    A.es = es;
    es.onmessage = ev => { if (A.cur !== id) return; try { handle(JSON.parse(ev.data)); } catch (e) { console.error(e); } };
    es.onerror = () => { if (A.cur === id) setStatusLine("Connection lost - reconnecting…"); };
  }

  function handle(ev) {
    switch (ev.kind) {
      case "reset":
        A.entries = ev.history || []; A.byKey = new Map(A.entries.map(e => [key(e), e]));
        if (ev.status) A.status = ev.status;
        if (ev.task) A.task = ev.task;
        renderAll(); renderHeader(); renderSide();
        if (ev.error) addNotice("error", ev.error);
        break;
      case "entry": {
        const e = ev.entry; const k = key(e);
        if (A.byKey.has(k)) Object.assign(A.byKey.get(k), e); else { A.entries.push(e); A.byKey.set(k, e); }
        queue(k); break;
      }
      case "remove": {
        const k = `${ev.entry_kind || "assistant"}:${ev.id}`; const e = A.byKey.get(k);
        if (e) { A.entries.splice(A.entries.indexOf(e), 1); A.byKey.delete(k); const el = document.getElementById("ae-" + cssId(k)); if (el) el.remove(); }
        break;
      }
      case "delta": {
        const k = `assistant:${ev.id}`;
        let e = A.byKey.get(k);
        if (!e) { e = { kind: "assistant", id: ev.id, text: "", thinking: "", at: Date.now(), streaming: true }; A.entries.push(e); A.byKey.set(k, e); }
        const ch = ev.channel === "text" ? "text" : "thinking";
        e[ch] = appendDelta(e[ch] || "", ev.delta, ev.at);
        e.streaming = true; queue(k); break;
      }
      case "status": A.status = ev.status || {}; renderStatus(); renderSide(); renderHeader(); break;
      case "task": A.task = { ...A.task, ...ev.task }; renderHeader(); renderSide(); poll(); break;
      case "outputs": A.task = { ...A.task, outputs: ev.outputs }; renderSide(); break;
      case "capture": break;
    }
  }

  /* A delta carries where it starts in the message ("at"). The message's first "entry" event and the snapshot of a newly opened chat are
     serialised on the server after some of the deltas that follow them were already added, so they can hold text a later delta brings
     again: only the part beyond what is here is appended (the first words of the thinking showed twice). */
  function appendDelta(cur, delta, at) {
    if (typeof at !== "number" || at > cur.length) return cur + delta;      // an older server, or a gap: append as before
    const have = cur.length - at;
    return have >= delta.length ? cur : cur + delta.slice(have);
  }
  const cssId = k => k.replace(/[^A-Za-z0-9_-]/g, "_");
  function queue(k) { A.renderQ.add(k); if (!A.raf) A.raf = requestAnimationFrame(flush); }
  function flush() {
    A.raf = 0;
    const log = $("#acLog"); if (!log) return;
    for (const k of A.renderQ) {
      const e = A.byKey.get(k); if (!e) continue;
      const id = "ae-" + cssId(k);
      let el = document.getElementById(id);
      if (el && e.kind === "assistant" && patchAssistant(el, e)) continue;     // a streaming message: updated in place
      const det = el && el.querySelector("details.thinking");
      const wasOpen = det ? det.open : null;                                   // the user's open / closed choice survives
      const html = entryHtml(e);
      if (!el) { el = document.createElement("div"); el.id = id; log.appendChild(el); }
      el.className = "aentry " + e.kind + (e.kind === "tool" ? " " + e.status : "") + (e.kind === "notice" ? " " + e.level : "");
      el.innerHTML = html; bindEntry(el, e);
      const det2 = el.querySelector("details.thinking");
      if (det2 && wasOpen !== null && det2.dataset.user === undefined) det2.open = wasOpen;
      bindThinking(el);
    }
    A.renderQ.clear();
    if (A.stick) log.scrollTop = log.scrollHeight;
  }

  // the thinking box follows the newest text while the agent thinks, unless the user scrolled up inside it
  function bindThinking(el) {
    const det = el.querySelector("details.thinking"); const box = el.querySelector(".thinktext");
    if (!det || !box) return;
    det.ontoggle = () => { det.dataset.user = "1"; };
    box.onscroll = () => { box.dataset.follow = (box.scrollHeight - box.scrollTop - box.clientHeight < 30) ? "1" : "0"; };
    if (box.dataset.follow !== "0") box.scrollTop = box.scrollHeight;
  }

  // update a streaming assistant message without rebuilding it (rebuilding reset the thinking box to its top and its open state)
  function patchAssistant(el, e) {
    const box = el.querySelector(".thinktext"); const det = el.querySelector("details.thinking");
    const hasText = !!el.querySelector(".atext");
    if (!e.streaming || (e.thinking && !box) || (e.text && !hasText)) return false;   // the structure changed: rebuild
    if (box) {
      const follow = box.dataset.follow !== "0";
      if (box.textContent.length !== e.thinking.length) box.textContent = e.thinking;
      if (follow) box.scrollTop = box.scrollHeight;
      const sum = det && det.querySelector("summary");
      if (sum) sum.textContent = e.text ? "Thinking" : "Thinking…";
      if (det && e.text && det.dataset.user === undefined) det.open = false;     // the answer started: fold the thinking away
    }
    if (hasText) {
      const t = el.querySelector(".atext");
      t.innerHTML = md(e.text) + '<span class="caret"></span>';
    }
    return true;
  }

  function renderAll() {
    const log = $("#acLog"); if (!log) return;
    log.innerHTML = "";
    A.entries.forEach(e => A.renderQ.add(key(e)));
    flush();
    if (!A.entries.length) log.innerHTML = `<div class="muted small" style="padding:20px">${A.task && A.task.state === "queued" ? "This task is waiting in the agent queue." : "Starting the agent…"}</div>`;
  }

  function addNotice(level, text) {
    const e = { kind: "notice", id: "local" + Date.now(), level, text, at: Date.now() };
    A.entries.push(e); A.byKey.set(key(e), e); queue(key(e));
  }

  function toolSummary(e) {
    const a = e.args || {};
    if (typeof a !== "object") return "";
    const p = a.path || a.input || a.folder || a.a || "";
    const base = String(p).split("/").filter(Boolean).slice(-1)[0] || "";
    if (e.name === "siril_run") return (a.label || String(a.script || "").split("\n").find(l => l.trim() && !l.startsWith("#")) || "").slice(0, 80);
    if (e.name === "run_pipeline") return `${a.kind || ""} ${base}`;
    if (e.name === "run_tool") return `${a.tool || ""} ${base}`;
    if (e.name === "bash") return String(a.command || "").slice(0, 90);
    if (e.name === "eval") return String(a.title || a.code || "").split("\n")[0].slice(0, 80);
    if (e.name === "read" || e.name === "write" || e.name === "edit") return String(a.path || a.file_path || "").split("/").slice(-2).join("/");
    if (e.name === "web_search") return a.query || "";
    if (e.name === "compare_images") return (a.paths || []).map(x => String(x).split("/").pop()).join(" vs ");
    if (e.name === "reference_image") return `${a.source || ""} ${a.survey || a.name || a.query || ""}`;
    if (e.name === "todo") return "plan";
    return [base, a.region && typeof a.region === "string" ? a.region : "", a.name || a.query || a.job_id || ""].filter(Boolean).join(" · ").slice(0, 90);
  }

  function entryHtml(e) {
    const t = new Date(e.at).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
    if (e.kind === "user") {
      const sys = /^\[studio\]/.test(e.text || "");
      return `<div class="bubble ${sys ? "sys" : ""}">${sys ? `<div class="small muted">studio</div>` : ""}${md(e.text)}${e.images ? `<div class="small muted">📎 ${e.images} image(s)</div>` : ""}</div><div class="when">${t}</div>`;
    }
    if (e.kind === "assistant") {
      const th = e.thinking ? `<details class="thinking" ${e.streaming && !e.text ? "open" : ""}><summary>Thinking${e.thinkingMs ? ` · ${dur(e.thinkingMs)}` : e.streaming && !e.text ? "…" : ""}</summary><div class="thinktext">${esc(e.thinking)}</div></details>` : "";
      return `${th}${e.text ? `<div class="atext">${md(e.text)}${e.streaming ? '<span class="caret"></span>' : ""}</div>` : ""}<div class="when">${t}</div>`;
    }
    if (e.kind === "tool") {
      const icon = e.status === "running" ? '<span class="spin"></span>' : e.status === "ok" ? "✓" : "✕";
      const caps = (e.captures || []).map(n => `<img class="cap" src="${capUrl(n)}" data-cap="${esc(n)}" loading="lazy" alt="">`).join("");
      let args = ""; try { args = JSON.stringify(e.args, null, 1); } catch { args = String(e.args); }
      if (args && args.length > 6000) args = args.slice(0, 6000) + " …";
      const res = (e.result || "").replace(/\[capture:[^\]]+\]/g, "").trim();
      return `<details class="tooldet"><summary><span class="ticon">${icon}</span><b>${esc(e.name)}</b> <span class="muted">${esc(toolSummary(e))}</span>${e.ms ? `<span class="muted tms">${dur(e.ms)}</span>` : ""}</summary>
        ${e.intent ? `<div class="small muted">${esc(e.intent)}</div>` : ""}
        <div class="small muted">arguments</div><pre class="code">${esc(args)}</pre>
        ${res ? `<div class="small muted">result</div><pre class="code">${esc(res.slice(0, 8000))}</pre>` : ""}</details>
        ${caps ? `<div class="caps">${caps}</div>` : ""}`;
    }
    return `<div class="noticetext">${esc(e.text)}</div>`;
  }

  function bindEntry(el, e) { $$("img.cap", el).forEach(img => img.onclick = () => lightbox(img.dataset.cap)); }

  function lightbox(name) {
    // every image of the chat in order; opens on the one clicked (matched by its capture name, not by URL)
    const names = A.entries.filter(x => x.kind === "tool").flatMap(x => x.captures || []);
    const all = names.map(capUrl);
    const src = capUrl(name);
    let i = Math.max(0, names.indexOf(name));
    const d = document.createElement("div");
    d.className = "alight";
    const draw = () => { d.innerHTML = `<img src="${all[i] || src}" alt=""><div class="small">${i + 1} / ${all.length} · ← → to browse · Esc to close · <a href="${all[i] || src}" target="_blank">open</a></div>`; };
    draw();
    const keyh = ev => { if (ev.key === "Escape") close(); if (ev.key === "ArrowRight") { i = Math.min(all.length - 1, i + 1); draw(); } if (ev.key === "ArrowLeft") { i = Math.max(0, i - 1); draw(); } };
    const close = () => { d.remove(); document.removeEventListener("keydown", keyh); };
    d.onclick = ev => { if (ev.target.tagName !== "A") close(); };
    document.addEventListener("keydown", keyh);
    document.body.appendChild(d);
  }

  function renderHeader() {
    const h = $("#acHead"); if (!h || !A.task) return;
    const t = A.task, st = A.status || {};
    const busy = st.busy;
    const btn = [];
    if (t.state === "queued") btn.push(`<button class="btn tiny" data-act="start">Start now</button>`);
    if (busy) btn.push(`<button class="btn tiny" data-act="abort" title="Interrupt the agent's current turn (it keeps running and waits for you; jobs it queued keep running)">■ Stop turn</button>`);
    if (st.running) btn.push(`<button class="btn tiny ghost" data-act="stop" title="Stop the agent now: its process and everything it started, and the jobs it queued. The chat is kept; it resumes when you write or press Resume">Stop agent</button>`);
    if (!st.running && t.state !== "queued") btn.push(`<button class="btn tiny ghost" data-act="resume">Resume</button>`);
    if (!["done", "cancelled"].includes(t.state)) btn.push(`<button class="btn tiny ghost" data-act="cancel" title="Stop the task and cancel the jobs it queued">Cancel task</button>`);
    btn.push(`<select class="tiny" data-act="menu"><option value="">More…</option><option value="compact">Compact context</option>${(A.levels || []).map(l => `<option value="think:${l}">Thinking: ${l}</option>`).join("")}<option value="delete">Delete task</option></select>`);
    h.innerHTML = `<div class="grow"><b>${esc(t.title || "Task")}</b> <span class="state ${esc(busy ? "working" : t.state)}">${STATE[busy ? "working" : t.state] || esc(t.state || "")}</span>
      ${t.state_detail ? `<span class="small" style="color:var(--warn)">${esc(t.state_detail)}</span>` : ""}
      <div class="small muted ellip">${esc(t.folder || "")}${t.unattended ? " · unattended" : ""}${st.model ? " · " + esc(st.model) : ""}</div></div>
      <div class="row gap">${btn.join("")}</div>`;
    $$("[data-act]", h).forEach(b => {
      if (b.tagName === "SELECT") b.onchange = () => { const v = b.value; b.value = ""; menu(v); };
      else b.onclick = () => act(b.dataset.act);
    });
  }

  async function act(a) {
    const id = A.cur;
    try {
      if (a === "abort") await api(`/api/agent/tasks/${id}/abort`, { method: "POST" });
      if (a === "stop") {
        if (!confirm("Stop the agent now? Its process, anything it started and the jobs it queued are stopped. The chat is kept.")) return;
        toast("Stopping the agent…");
        const r = await api(`/api/agent/tasks/${id}/stop`, { method: "POST" });
        toast((r.cancelled_jobs || []).length ? `Agent stopped; cancelled ${r.cancelled_jobs.length} job(s)` : "Agent stopped");
      }
      if (a === "resume") { await api(`/api/agent/tasks/${id}/resume`, { method: "POST" }); connect(id); }
      if (a === "start") { await api(`/api/agent/tasks/${id}/start`, { method: "POST" }); connect(id); }
      if (a === "cancel") { if (!confirm("Cancel this task? Its agent stops and the jobs it queued are cancelled.")) return; await api(`/api/agent/tasks/${id}/cancel`, { method: "POST" }); }
      poll();
    } catch (e) { toast(e.message, true); }
  }

  async function menu(v) {
    const id = A.cur;
    if (!v) return;
    try {
      if (v === "compact") { toast("Compacting…"); await api(`/api/agent/tasks/${id}/compact`, { method: "POST" }); }
      else if (v.startsWith("think:")) { await api(`/api/agent/tasks/${id}/thinking`, { method: "POST", body: { level: v.slice(6) } }); toast("Thinking level set"); }
      else if (v === "delete") {
        if (!confirm("Delete this task and its chat? The pictures it saved in the dataset's exports stay.")) return;
        await api(`/api/agent/tasks/${id}`, { method: "DELETE" }); A.cur = null; setView("empty", emptyHtml()); poll();
      }
    } catch (e) { toast(e.message, true); }
  }

  function renderSide() {
    const side = $("#acSide"); if (!side) return;
    const t = A.task || {}, st = A.status || {};
    const outs = (t.outputs || []).slice().reverse();
    const fin = outs.find(o => o.final);
    const todos = (st.todos || []).map(ph => `<div class="tphase"><b>${esc(ph.name)}</b>${(ph.tasks || []).map(k => `<div class="ttask ${esc(k.status)}">${k.status === "completed" ? "☑" : k.status === "in_progress" ? "▶" : k.status === "abandoned" ? "✕" : "☐"} ${esc(k.content)}</div>`).join("")}</div>`).join("");
    side.innerHTML = `
      ${fin ? `<div class="card afinal"><h3>Final image</h3><a href="${dl(fin.jpg, true)}" target="_blank"><img src="${dl(fin.jpg, true)}" alt=""></a>
        <div class="small"><a href="${dl(fin.jpg)}">JPG</a>${fin.tif ? ` · <a href="${dl(fin.tif)}">16-bit TIFF</a>` : ""}</div></div>` : ""}
      ${t.summary ? `<div class="card"><h3>Summary</h3><div class="small atext">${md(t.summary)}</div></div>` : ""}
      ${todos ? `<div class="card"><h3>Plan</h3><div class="todos small">${todos}</div></div>` : ""}
      ${outs.filter(o => !o.final).length ? `<div class="card"><h3>Other outputs</h3>${outs.filter(o => !o.final).map(o => `<div class="small"><a href="${dl(o.jpg, true)}" target="_blank">${esc(o.name)}</a> <span class="muted">${ago(o.at)}</span></div>`).join("")}</div>` : ""}
      ${(t.jobs_active || []).length ? `<div class="card"><h3>Jobs running</h3><div class="small">${t.jobs_active.map(j => `<a href="#" data-jobs>${esc(j)}</a>`).join(" ")}</div></div>` : ""}
      <div class="card"><h3>Goal</h3><div class="small">${md(t.goal || "—")}</div></div>`;
    $$("[data-jobs]", side).forEach(a => a.onclick = ev => { ev.preventDefault(); switchTab("jobs"); });
  }

  function setStatusLine(text) { const s = $("#acStatus"); if (s) s.textContent = text; }

  function renderStatus() {
    const s = $("#acStatus"); if (!s) return;
    const st = A.status || {};
    if (!st.running && !st.ready) { s.innerHTML = A.task && A.task.state === "queued" ? "Waiting in the agent queue" : (st.error ? `<span style="color:var(--bad)">${esc(st.error)}</span>` : "Agent not running - it starts when you write"); return; }
    if (!st.ready) { s.textContent = "Starting the agent…"; return; }
    const a = st.activity || {};
    const forT = a.since ? ` for ${dur(Date.now() - a.since * 1000)}` : "";
    const lastA = [...A.entries].reverse().find(e => e.kind === "assistant");
    const thinkChars = lastA && lastA.streaming && !lastA.text ? (lastA.thinking || "").length : 0;
    const what = !st.busy ? "Idle - waiting for you" : a.kind === "tool" ? `Running ${a.tool}${forT}` : a.kind === "writing" ? "Writing"
      : a.kind === "compacting" ? `Compacting context${forT}` : a.kind === "retrying" ? "Retrying the LLM request"
      : `Thinking${forT}${thinkChars ? ` (${Math.round(thinkChars / 4 / 100) / 10}k tokens so far)` : ""}`;
    const since = st.busy && st.turn_started ? ` · turn ${dur(Date.now() - st.turn_started * 1000)}` : "";
    const ctx = st.context ? ` · context ${Math.round(st.context.percent)}% of ${Math.round(st.context.window / 1000)}k` : "";
    const tps = st.tokens_per_second ? ` · ${st.tokens_per_second.toFixed(0)} tok/s` : "";
    const q = (st.queue && (st.queue.steering.length + st.queue.followUp.length)) ? ` · ${st.queue.steering.length + st.queue.followUp.length} message(s) queued` : "";
    s.innerHTML = `${st.busy ? '<span class="spin"></span> ' : ""}${esc(what)}${since}${ctx}${tps}${q}`;
    const sendb = $("#acSend"); if (sendb) sendb.textContent = st.busy ? (A.mode === "followUp" ? "Queue" : "Steer") : "Send";
  }

  function addFile(f) {
    if (!f || !f.type.startsWith("image/")) return;
    if (f.size > 10 * 1024 * 1024) return toast("Images up to 10 MB", true);
    const r = new FileReader();
    r.onload = () => { A.attach.push({ data: r.result, mimeType: f.type, name: f.name || "pasted image" }); renderAttach(); };
    r.readAsDataURL(f);
  }
  function renderAttach() {
    const el = $("#acAttach"); if (!el) return;
    el.innerHTML = A.attach.map((a, i) => `<span class="chip"><img src="${a.data}" alt="">${esc(a.name)} <a href="#" data-i="${i}">✕</a></span>`).join("");
    $$("a[data-i]", el).forEach(x => x.onclick = ev => { ev.preventDefault(); A.attach.splice(+x.dataset.i, 1); renderAttach(); });
  }

  async function send() {
    const inp = $("#acInput"); const text = inp.value.trim();
    if (!text && !A.attach.length) return;
    const body = { text, images: A.attach.map(a => ({ data: a.data, mimeType: a.mimeType })), mode: A.mode };
    $("#acSend").disabled = true;
    try {
      await api(`/api/agent/tasks/${A.cur}/message`, { method: "POST", body });
      inp.value = ""; A.attach = []; renderAttach(); A.stick = true;
    } catch (e) { toast(e.message, true); }
    $("#acSend").disabled = false;
  }

  /* ---------------------------------------------------------------- settings */
  async function showSettings() {
    A.cur = null; renderList();
    await loadSettings();
    const s = A.settings || {};
    const sel = (id, vals, cur) => `<select id="${id}">${vals.map(v => `<option ${v === cur ? "selected" : ""}>${v}</option>`).join("")}</select>`;
    setView("settings", `<div class="agent-form card wide">
      <h3>Agent settings</h3>
      <div class="small muted">Oh My Pi: ${A.omp && A.omp.ok ? esc(A.omp.version || "installed") : `<span style="color:var(--bad)">not available (${esc((A.omp && (A.omp.error || A.omp.command)) || "")})</span>`}</div>
      ${s.env_disabled ? `<div class="warnbox">AGENT_ENABLED=false in the server's environment: the agent stays off.</div>` : ""}
      <label class="check"><input type="checkbox" id="asEnabled" ${s.enabled ? "checked" : ""} ${s.env_disabled ? "disabled" : ""}> Use the processing agent (off: no agent runs, the Agent features are hidden)</label>
      <fieldset><legend>Vision-capable LLM (any OpenAI-compatible endpoint)</legend>
        <label>Base URL <input type="text" id="asBase" value="${esc(s.base_url || "")}" placeholder="http://host:8000/v1"></label>
        <label>Model <input type="text" id="asModel" list="asModels" value="${esc(s.model || "")}" placeholder="model id as the endpoint names it"><datalist id="asModels"></datalist></label>
        <label>API key <input type="password" id="asKey" value="" placeholder="${s.api_key_set ? "saved (" + esc(s.api_key_hint) + ") - type to replace" : "none"}" autocomplete="off"></label>
        ${s.api_key_set ? `<label class="check"><input type="checkbox" id="asKeyClear"> Remove the saved API key</label>` : ""}
        <label>Reasoning effort ${sel("asEffort", A.levels || ["off", "low", "medium", "high"], s.reasoning_effort)}</label>
        <label title="How a request asks the model to think. auto: qwen for Qwen models (vLLM chat template), otherwise Oh My Pi's default">Thinking format ${sel("asFormat", A.formats || ["auto"], s.thinking_format)}</label>
        <label>Context window (tokens) <input type="number" id="asCtx" value="${s.context_window}" min="1024" step="1024"></label>
        <label>Max output tokens <input type="number" id="asMax" value="${s.max_tokens}" min="256" step="256"></label>
        <label class="check"><input type="checkbox" id="asVision" ${s.vision ? "checked" : ""}> The model can see images (vision)</label>
      </fieldset>
      <fieldset><legend>Tasks</legend>
        <label title="Tasks working on their own at once; more wait in the agent queue (heavy steps share the job queue anyway)">Tasks working at once <input type="number" id="asWorking" value="${s.max_working}" min="1" max="8"></label>
        <label title="Agent processes alive at once (a working task, or a chat you have open)">Agents alive at once <input type="number" id="asRunning" value="${s.max_running}" min="1" max="8"></label>
        <label title="An agent with nothing to do and nobody watching stops after this; it resumes (same chat) when needed">Stop idle agents after (min) <input type="number" id="asIdle" value="${s.idle_minutes}" min="2"></label>
        <label class="check"><input type="checkbox" id="asWake" ${s.auto_wake ? "checked" : ""}> Wake the agent when a job it started ends</label>
        <label class="check" title="When a task is done, stopped, cancelled or failed: every image in its work folder (step images, calibrated / registered subs, drizzle scratch) is deleted. Its saved outputs (in the dataset's exports), scripts, logs and captures stay; continued, the agent rebuilds what it needs from the raw subs and the dataset's stack."><input type="checkbox" id="asClean" ${s.cleanup_intermediates !== false ? "checked" : ""}> Delete a finished task's intermediate files</label>
      </fieldset>
      <div class="row gap" style="justify-content:flex-end"><button class="btn" id="asTest">Test connection</button><button class="btn primary" id="asSave">Save</button></div>
      <div id="asResult" class="small"></div>
    </div>`);
    const collect = () => {
      const b = { enabled: $("#asEnabled").checked, base_url: $("#asBase").value.trim(), model: $("#asModel").value.trim(), reasoning_effort: $("#asEffort").value,
                  thinking_format: $("#asFormat").value, context_window: +$("#asCtx").value, max_tokens: +$("#asMax").value, vision: $("#asVision").checked,
                  max_working: +$("#asWorking").value, max_running: +$("#asRunning").value, idle_minutes: +$("#asIdle").value, auto_wake: $("#asWake").checked,
                  cleanup_intermediates: $("#asClean").checked };
      const k = $("#asKey").value;
      if (k) b.api_key = k; else if ($("#asKeyClear") && $("#asKeyClear").checked) b.api_key = "";
      return b;
    };
    $("#asSave").onclick = async () => {
      try { await api("/api/agent/settings", { method: "PUT", body: collect() }); toast("Agent settings saved"); await loadSettings(); showSettings(); }
      catch (e) { toast(e.message, true); }
    };
    $("#asTest").onclick = async () => {
      $("#asResult").innerHTML = '<span class="spin"></span> Testing…';
      try {
        const r = await api("/api/agent/settings/test", { method: "POST", body: collect() });
        $("#asModels").innerHTML = (r.models || []).map(m => `<option value="${esc(m)}">`).join("");
        $("#asResult").innerHTML = (r.steps || []).map(st => `<div>${st.ok ? "✓" : "✕"} <b>${esc(st.step)}</b>: ${esc(st.detail)}</div>`).join("") + (r.ok ? `<div style="color:var(--good)">Ready.</div>` : "");
      } catch (e) { $("#asResult").textContent = e.message; }
    };
  }

  /* ---------------------------------------------------------------- gallery: every task's final image */
  async function showGallery() {
    A.cur = null; renderList();
    let r;
    try { r = await api("/api/agent/gallery"); } catch (e) { return toast(e.message, true); }
    const items = r.items || [];
    const when = t => t ? new Date(t * 1000).toLocaleString([], { year: "numeric", month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" }) : "";
    setView("gallery", `<div class="agallery">
      <h3>Gallery <span class="muted small">the final image of every agent task (${items.length})</span></h3>
      ${items.length ? `<div class="agrid">${items.map(it => `<figure class="card">
        <a href="${dl(it.jpg, true)}" target="_blank"><img src="${dl(it.jpg, true)}" loading="lazy" alt=""></a>
        <figcaption><b>${esc(it.task_title || it.name)}</b>
          <span class="small muted">${esc(it.object || "")}${it.size ? ` · ${it.size[0]} x ${it.size[1]}` : ""} · ${when(it.at)}</span>
          <span class="small"><a href="${dl(it.jpg)}">JPG</a>${it.tif ? ` · <a href="${dl(it.tif)}">16-bit TIFF</a>` : ""}
          · <a href="#" data-task="${esc(it.task)}">open task</a></span></figcaption></figure>`).join("")}</div>`
        : `<div class="muted small" style="padding:12px">No final images yet: a task's final image appears here when the agent delivers it.</div>`}
    </div>`);
    $$("[data-task]").forEach(a => a.onclick = ev => { ev.preventDefault(); open(a.dataset.task); });
  }

  /* ---------------------------------------------------------------- skills, notes, prompt */
  async function showSkills(sel) {
    A.cur = null; renderList();
    let r;
    try { r = await api("/api/agent/skills"); } catch (e) { return toast(e.message, true); }
    A.skills = r.skills;
    setView("skills", `<div class="askills">
      <div class="askills-list card">
        <h3>Skills <button class="btn tiny ghost" id="skNew">+ New</button></h3>
        <div class="small muted">The agent reads these playbooks and improves them as it learns. Shipped skills update with the studio until edited.</div>
        ${A.skills.map(s => `<div class="skitem" data-n="${esc(s.name)}"><b>${esc(s.name)}</b> <span class="pill">${esc(s.origin)}</span><div class="small muted">${esc(s.description)}</div></div>`).join("")}
        <h3 style="margin-top:14px">Workspace</h3>
        <div class="skitem" data-doc="notes"><b>NOTES.md</b><div class="small muted">The agent's notes across tasks (preferences, equipment, site)</div></div>
        <div class="skitem" data-doc="system"><b>System prompt</b><div class="small muted">How the agent works and its rules (used from each agent's next start)</div></div>
      </div>
      <div class="askills-edit card" id="skEdit"><div class="muted small">Pick a skill to read or edit it.</div></div>
    </div>`);
    $$(".skitem").forEach(el => el.onclick = () => el.dataset.doc ? editDoc(el.dataset.doc) : editSkill(el.dataset.n));
    $("#skNew").onclick = () => editSkill(null);
    if (sel) editSkill(sel);
  }

  async function editSkill(name) {
    let content = "";
    if (name) { try { content = (await api(`/api/agent/skills/${name}`)).content; } catch (e) { return toast(e.message, true); } }
    else content = "---\nname: my-skill\ndescription: When to use this skill, in one line.\n---\n# My skill\n\n";
    $("#skEdit").innerHTML = `<div class="row gap"><input type="text" id="skName" value="${esc(name || "my-skill")}" ${name ? "disabled" : ""} style="max-width:260px">
      <span class="grow"></span>${name ? `<button class="btn tiny ghost" id="skDel">Delete</button>` : ""}<button class="btn small primary" id="skSave">Save</button></div>
      <textarea id="skText" class="code" spellcheck="false">${esc(content)}</textarea>`;
    $("#skSave").onclick = async () => {
      const n = $("#skName").value.trim();
      try { await api(`/api/agent/skills/${n}`, { method: "PUT", body: { content: $("#skText").value } }); toast("Skill saved"); showSkills(n); }
      catch (e) { toast(e.message, true); }
    };
    const d = $("#skDel"); if (d) d.onclick = async () => { if (!confirm(`Delete the skill ${name}?`)) return; try { await api(`/api/agent/skills/${name}`, { method: "DELETE" }); showSkills(); } catch (e) { toast(e.message, true); } };
  }

  async function editDoc(doc) {
    let content = "";
    try { content = (await api(`/api/agent/docs/${doc}`)).content; } catch (e) { return toast(e.message, true); }
    $("#skEdit").innerHTML = `<div class="row gap"><b>${doc === "notes" ? "NOTES.md" : "System prompt"}</b><span class="grow"></span><button class="btn small primary" id="dcSave">Save</button></div>
      <textarea id="dcText" class="code" spellcheck="false">${esc(content)}</textarea>`;
    $("#dcSave").onclick = async () => { try { const r = await api(`/api/agent/docs/${doc}`, { method: "PUT", body: { content: $("#dcText").value } }); toast(r.note || "Saved"); } catch (e) { toast(e.message, true); } };
  }

  document.addEventListener("DOMContentLoaded", () => setTimeout(init, 300));
  if (document.readyState !== "loading") setTimeout(init, 300);
  return { show, open, showNew, showSettings, showGallery, reload: loadSettings };
})();
