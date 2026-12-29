/* AstroPhoto Studio front-end (vanilla JS, no build step) */
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const store = {
  get(k, d) { try { const v = localStorage.getItem(k); return v ? JSON.parse(v) : d; } catch { return d; } },
  set(k, v) { try { localStorage.setItem(k, JSON.stringify(v)); } catch { } },
};

const S = {
  system: null, folder: null, status: null, frames: [], params: {}, job: null, datasets: [], sep: ":",
  view: "after", sort: { k: "idx", dir: 1 }, split: 0.5,
  zoom: { s: 1, x: 0, y: 0 }, imgW: 0, imgH: 0, previewSeq: 0,
};

async function api(path, opts = {}) {
  const o = { headers: {}, ...opts };
  if (o.body && typeof o.body !== "string") { o.body = JSON.stringify(o.body); o.headers["Content-Type"] = "application/json"; }
  const r = await fetch(path, o);
  if (!r.ok) {
    let msg = r.statusText;
    try { const j = await r.json(); msg = j.detail || msg; } catch { }
    throw new Error(msg);
  }
  const ct = r.headers.get("content-type") || "";
  return ct.includes("json") ? r.json() : r;
}

function toast(msg, err = false) {
  const t = $("#toast");
  t.textContent = msg; t.className = "toast" + (err ? " err" : ""); t.hidden = false;
  clearTimeout(t._h); t._h = setTimeout(() => (t.hidden = true), err ? 6000 : 3000);
}
const esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const fmt = (v, d = 2) => (v === null || v === undefined || Number.isNaN(v)) ? "–" : (typeof v === "number" ? v.toFixed(d) : v);

/* ------------------------------------------------------------ init */
async function init() {
  S.system = await api("/api/system");
  $("#versionBadge").textContent = "v" + S.system.version + (S.system.backend ? " · " + S.system.backend : "");
  S.tools = S.system.tools || {};
  const dev = S.system.devices;
  const gpu = (dev.gpus || [])[0];
  $("#deviceBadge").textContent = gpu ? `⚡ ${gpu.name}${gpu.vram_gb ? " · " + gpu.vram_gb + " GB" : ""}` : "CPU only";
  const ds = $("#sp-device");
  if (ds) ds.innerHTML = `<option value="auto">auto (${(dev.gpus || []).length ? "GPU" : "CPU"})</option>` +
    (dev.gpus || []).map(g => `<option value="gpu${g.id}">${esc(g.name)}</option>`).join("") + `<option value="cpu">CPU</option>`;
  buildParamUI();
  buildPresets();
  bindUI();
  resetExportOpts();
  resetStackParams(true);       // the served defaults (Cosmic Clarity super-resolution when installed), not the page's own
  loadExperimentChoices();
  const adv = $(".sidebar details.adv"); if (adv) adv.addEventListener("toggle", ev => { if (ev.target.open) loadExperimentChoices(); });
  Tools.init();
  SettingsProfiles.init();
  await loadDatasets();
  const last = splitFolders(store.get("lastFolder"));
  if (last.length && last.every(p => S.datasets.some(d => d.path === p))) {
    $("#targetSelect").value = targetOf(S.datasets.find(d => d.path === last[0]));
    S.treeSel = new Set(last); renderTree(); openDataset(last.join(S.sep));
  }
}

// a dataset is one folder, or several (same target, several nights) joined with the server's path separator
const splitFolders = f => String(f || "").split(S.sep).filter(Boolean);
const targetKey = d => String(d?.object || "").toLowerCase().replace(/[^a-z0-9]/g, "");

/* The library: a target dropdown, then a tree of that target's sessions (folders) by device → filter → exposure →
   gain.  Every session folder the telescopes write holds one device, filter, exposure and gain (its first sub's header
   says which); the ticked sessions are opened as one dataset (the folders joined with the server's separator: its own
   cache, analysis and stack), so a parent's box ticks every session under it. */
const targetOf = d => targetKey(d) || `path:${d.path}`;
const targetLabel = d => d.object || d.name;
const fmtMin = m => m == null ? "?" : m >= 120 ? `${(m / 60).toFixed(1)} h` : `${(+m).toFixed(m < 10 ? 1 : 0)} min`;
const fmtExp = e => e == null ? "? s" : e >= 1 ? `${+(+e).toFixed(2)} s` : `1/${Math.round(1 / e)} s`;
const sumMin = ds => ds.reduce((a, d) => a + (d.total_min || 0), 0);
const sumSubs = ds => ds.reduce((a, d) => a + (d.n_fits || 0), 0);
const TREE_LEVELS = [
  { key: d => d.instrument || "", label: v => v || "Unknown device", cmp: (a, b) => a.localeCompare(b) },
  { key: d => d.filter || "", label: v => v || "No filter", cmp: (a, b) => a.localeCompare(b) },
  { key: d => d.exptime ?? "", label: v => v === "" ? "Unknown exposure" : fmtExp(v), cmp: (a, b) => (+a || 0) - (+b || 0) },
  { key: d => d.gain ?? "", label: v => v === "" ? "gain ?" : `gain ${+(+v).toFixed(1)}`, cmp: (a, b) => (+a || 0) - (+b || 0) },
];

async function loadDatasets(refresh = false) {
  const r = await api(`/api/datasets${refresh ? "?refresh=1" : ""}`);
  S.datasets = r.datasets; S.sep = r.sep || ":";
  const sel = $("#targetSelect");
  if (!r.datasets.length) { sel.innerHTML = `<option value="">No FITS folders under ${esc(r.root)}</option>`; renderTree(); return; }
  const targets = new Map();
  for (const d of r.datasets) {
    const k = targetOf(d);
    if (!targets.has(k)) targets.set(k, { label: targetLabel(d), ds: [] });
    targets.get(k).ds.push(d);
  }
  const keep = sel.value;
  sel.innerHTML = `<option value="">Select a target…</option>` + [...targets].sort((a, b) => a[1].label.localeCompare(b[1].label, undefined, { numeric: true }))
    .map(([k, t]) => `<option value="${esc(k)}">${esc(t.label)} — ${t.ds.length} session${t.ds.length > 1 ? "s" : ""} · ${fmtMin(sumMin(t.ds))}</option>`).join("");
  if (keep && targets.has(keep)) sel.value = keep;
  renderTree();
}

function targetSessions() {
  const k = $("#targetSelect").value;
  return k ? S.datasets.filter(d => targetOf(d) === k) : [];
}

/* the sessions under a tree node: nested {label, id, children | ds} */
function buildTree(ds, level = 0, id = "") {
  if (level === TREE_LEVELS.length) {
    return [...ds].sort((a, b) => (a.name || "").localeCompare(b.name || "", undefined, { numeric: true }))
      .map(d => ({ id: `${id}|${d.path}`, leaf: d, ds: [d] }));
  }
  const L = TREE_LEVELS[level], groups = new Map();
  for (const d of ds) { const v = L.key(d); if (!groups.has(v)) groups.set(v, []); groups.get(v).push(d); }
  return [...groups].sort((a, b) => L.cmp(a[0], b[0]))
    .map(([v, g]) => ({ id: `${id}|${v}`, label: L.label(v), ds: g, children: buildTree(g, level + 1, `${id}|${v}`) }));
}

/* a session's label: its start (from the DWARF / Seestar folder name) or date, else the folder name */
function sessionLabel(d) {
  const m = /(\d{4}-\d{2}-\d{2})-(\d{2})-(\d{2})/.exec(d.name || "");
  return m ? `${m[1]} ${m[2]}:${m[3]}` : d.date || d.name;
}

function renderTree() {
  const box = $("#sessionTree");
  const ds = targetSessions();
  if (!ds.length) { box.hidden = true; box.innerHTML = ""; return; }
  S.treeSel ||= new Set(); S.treeClosed ||= new Set();
  const state = n => { const c = n.ds.filter(d => S.treeSel.has(d.path)).length; return c === 0 ? "none" : c === n.ds.length ? "all" : "some"; };
  const stats = n => `${sumSubs(n.ds)}× · ${fmtMin(sumMin(n.ds))}`;
  const statsTitle = n => `${n.ds.length} session${n.ds.length > 1 ? "s" : ""}, ${sumSubs(n.ds)} subs, ${fmtMin(sumMin(n.ds))} of exposure`;
  const node = (n, depth) => {
    const st = state(n), closed = S.treeClosed.has(n.id);
    if (n.leaf) {
      const d = n.leaf, tag = d.cached?.denoised ? "✓✓✓" : d.cached?.stacked ? "✓✓" : d.cached?.analysed ? "✓" : "";
      return `<div class="tn leaf${st === "all" ? " on" : ""}" style="--d:${depth}" title="${esc(d.path)}\n${statsTitle(n)}">
        <span class="caret"></span><label><input type="checkbox" data-node="${esc(n.id)}" ${st === "all" ? "checked" : ""}>
        <span class="tl">${esc(sessionLabel(d))}</span></label>
        <span class="ts">${stats(n)}${tag ? ` <span class="cache" title="This session on its own is cached: ✓ analysed, ✓✓ stacked, ✓✓✓ restored">${tag}</span>` : ""}</span></div>`;
    }
    return `<div class="tn${st !== "none" ? " on" : ""}" style="--d:${depth}" title="${statsTitle(n)}">
        <button class="caret" data-toggle="${esc(n.id)}" aria-expanded="${!closed}" title="${closed ? "Expand" : "Collapse"}">${closed ? "▸" : "▾"}</button>
        <label><input type="checkbox" data-node="${esc(n.id)}" ${st === "all" ? "checked" : ""} data-some="${st === "some" ? 1 : ""}">
        <span class="tl">${esc(n.label)}</span></label><span class="ts">${stats(n)}</span></div>` +
      (closed ? "" : n.children.map(c => node(c, depth + 1)).join(""));
  };
  const tree = buildTree(ds), byId = new Map();
  const index = ns => ns.forEach(n => { byId.set(n.id, n); if (n.children) index(n.children); });
  index(tree);
  const chosen = ds.filter(d => S.treeSel.has(d.path));
  const scroll = $(".tbody", box)?.scrollTop || 0;
  box.innerHTML = `<div class="ttitle" title="The target's sessions by device › filter › exposure › gain. Ticked sessions are stacked together; a box ticks every session under it.">Sessions to stack
      <span class="tact"><a href="#" data-all="1">all</a> · <a href="#" data-all="0">none</a></span></div>` +
    `<div class="tbody">${tree.map(n => node(n, 0)).join("")}</div><div class="ttotal" id="treeTotal">${treeTotal(chosen)}</div>`;
  $(".tbody", box).scrollTop = scroll;
  box.hidden = false;
  $$("input[data-some='1']", box).forEach(cb => (cb.indeterminate = true));
  $$("input[data-node]", box).forEach(cb => cb.onchange = () => {
    const n = byId.get(cb.dataset.node);
    const on = state(n) !== "all";
    n.ds.forEach(d => on ? S.treeSel.add(d.path) : S.treeSel.delete(d.path));
    renderTree(); scheduleTreeOpen();
  });
  $$("[data-toggle]", box).forEach(b => b.onclick = () => {
    const id = b.dataset.toggle; S.treeClosed.has(id) ? S.treeClosed.delete(id) : S.treeClosed.add(id); renderTree();
  });
  $$("[data-all]", box).forEach(a => a.onclick = ev => {
    ev.preventDefault();
    ds.forEach(d => a.dataset.all === "1" ? S.treeSel.add(d.path) : S.treeSel.delete(d.path));
    renderTree(); scheduleTreeOpen();
  });
}

/* the selection's totals, and once it is open what the stack uses of it (the server's own grouping, dataset.scan):
   a ticked session of another filter, frame size or camera than the main group is listed as not stacked */
function treeTotal(chosen) {
  if (S.treePending) return `<span class="muted">Opening ${chosen.length} session${chosen.length > 1 ? "s" : ""}…</span>`;
  if (!chosen.length) return `<span class="muted">Tick the sessions to stack.</span>`;
  const lines = [`${chosen.length} session${chosen.length > 1 ? "s" : ""} · ${sumSubs(chosen)} subs · ${fmtMin(sumMin(chosen))}`];
  const st = S.status;
  const open = st && splitFolders(S.folder).length === chosen.length && chosen.every(d => splitFolders(S.folder).includes(d.path));
  if (open) {
    const eg = st.exposure_groups || [];
    if (eg.length > 1) lines.push(`Stacked: ${eg.map(g => `${g.n}× ${fmtExp(g.exptime)} gain ${+(+g.gain).toFixed(1)}`).join(", ")}`);
    for (const g of st.left_out || [])
      lines.push(`<span class="warn" title="${esc(g.reason || "Only the subs of one filter, frame size and camera are stacked: the group with the most exposure time, with its other exposures and gains")}">⚠ Not stacked: ${g.n}× ${fmtExp(g.exptime)} ${esc(g.filter || "no filter")} gain ${+(+g.gain).toFixed(1)}${g.reason ? ` (${esc(g.reason)})` : g.filter !== st.filter ? " (another filter)" : " (another frame size or camera)"}</span>`);
  }
  return lines.join("<br>");
}

function scheduleTreeOpen() {
  clearTimeout(S.treeTimer);
  S.treePending = true;
  const t = $("#treeTotal"); if (t) t.innerHTML = treeTotal(targetSessions().filter(d => S.treeSel.has(d.path)));
  S.treeTimer = setTimeout(async () => {               // ticking several boxes in a row opens the dataset once
    S.treePending = false;
    const paths = targetSessions().filter(d => S.treeSel.has(d.path)).map(d => d.path);
    rememberSelection($("#targetSelect").value, paths);
    if (!paths.length) { closeDataset(); renderTree(); return; }
    await openDataset(paths.join(S.sep));
  }, 600);
}

function rememberSelection(target, paths) {
  if (!target) return;
  const m = store.get("targetSelection", {}); m[target] = paths; store.set("targetSelection", m);
}

/* a target chosen in the dropdown: the sessions ticked for it last time, or its only session; with several sessions
   and no earlier choice nothing is ticked: which nights, filters and exposures go into the stack is the user's choice */
function selectTarget(k) {
  clearTimeout(S.treeTimer); S.treePending = false;
  const ds = targetSessions();
  const remembered = (store.get("targetSelection", {})[k] || []).filter(p => ds.some(d => d.path === p));
  S.treeSel = new Set(remembered.length ? remembered : ds.length === 1 ? [ds[0].path] : []);
  renderTree();
  if (S.treeSel.size) openDataset([...S.treeSel].join(S.sep)); else closeDataset();
}

function closeDataset() {
  S.folder = null; S.status = null; S.frames = []; store.set("lastFolder", "");
  if (typeof Explore !== "undefined") Explore.reset();
  $("#datasetTitle").textContent = "No dataset open"; $("#datasetTitle").title = "";
  $("#datasetInfo").innerHTML = ""; $("#exportsList").innerHTML = "";
  updateSteps(); renderFrames(); showPlaceholder(true);
}

/* ------------------------------------------------------------ params UI */
function currentDefaults() { return { ...S.system.defaults }; }

function buildParamUI() {
  const groups = {};
  for (const p of S.system.param_spec) if (!p.host) (groups[p.group] ||= []).push(p);        // "options": Integration & options panel; "viewer": the viewer toolbar
  const host = $("#paramGroups");
  host.innerHTML = "";
  // settings shown in the Integration & options panel (Cosmic Clarity Sharpen / Denoise beside the linear tools): same data-key binding as the Process tab's
  const opt = $("#optParams");
  if (opt) {
    opt.innerHTML = "";
    for (const p of S.system.param_spec.filter(q => q.host === "options")) {
      const el = document.createElement("label");
      el.title = p.label;
      const short = p.label.split(" (")[0];
      if (p.type === "range") el.innerHTML = `${short} <input type="range" min="${p.min}" max="${p.max}" step="${p.step}" data-key="${p.key}"><output></output>`;
      else if (p.type === "bool") { el.className = "check"; el.innerHTML = `<input type="checkbox" data-key="${p.key}"> ${short}`; }
      else el.innerHTML = `${short} <select data-key="${p.key}">${p.options.map(o => `<option>${o}</option>`).join("")}</select>`;
      opt.appendChild(el);
    }
  }
  Object.entries(groups).forEach(([g, items], gi) => {
    const det = document.createElement("details");
    det.className = "pgroup"; det.open = gi < 4;
    det.innerHTML = `<summary>${g}</summary><div class="pbody"></div>`;
    const body = $(".pbody", det);
    for (const p of items) {
      const el = document.createElement("div");
      el.className = "param";
      if (p.type === "range") {
        el.innerHTML = `<div class="plabel"><span>${p.label}</span><output></output></div>
          <input type="range" min="${p.min}" max="${p.max}" step="${p.step}" data-key="${p.key}">`;
      } else if (p.type === "bool") {
        el.innerHTML = `<label class="plabel check" style="justify-content:flex-start;gap:8px"><input type="checkbox" data-key="${p.key}"> ${p.label}</label>`;
      } else {
        el.innerHTML = `<div class="plabel"><span>${p.label}</span></div><select data-key="${p.key}">${p.options.map(o => `<option>${o}</option>`).join("")}</select>`;
      }
      body.appendChild(el);
    }
    if (g === "Linear") body.insertAdjacentHTML("afterbegin", `<div id="toolPlan" class="toolplan"></div>`);
    host.appendChild(det);
  });
  if (typeof Tools !== "undefined") Tools.renderPlan();
  $$("#paramGroups [data-key], #optParams [data-key]").forEach(inp => {
    const ev = inp.type === "range" ? "input" : "change";
    inp.addEventListener(ev, () => {
      const k = inp.dataset.key;
      S.params[k] = inp.type === "checkbox" ? inp.checked : inp.type === "range" ? parseFloat(inp.value) : inp.value;
      syncParamOutputs();
      saveParams();
      schedulePreview();
    });
  });
}

/* The setting whose choices belong to the dataset: the broadband stacks its SII can be measured from. */
async function loadSiiStacks() {
  const sel = $('[data-key="sii_stack"]'), folder = S.folder;
  if (!sel || !folder) return;
  let stacks = [];
  try { stacks = (await api(`/api/sii_stacks?folder=${encodeURIComponent(folder)}`)).stacks; } catch { }
  if (S.folder !== folder) return;                                      // another dataset was opened meanwhile
  sel.innerHTML = `<option value="synthetic">synthetic (from Ha)</option>` + stacks.map(s =>
    `<option value="${esc(s.name)}">${esc(`${s.filter} ${s.hours} h, ${s.n_frames} subs, covers ${Math.round(100 * s.overlap)} %, ${(s.created || "").slice(0, 10)}`)}</option>`).join("");
  showSiiStack();
}
function showSiiStack() {
  const sel = $('[data-key="sii_stack"]'), v = S.params?.sii_stack || "synthetic";
  if (!sel) return;
  if (![...sel.options].some(o => o.value === v)) sel.add(new Option(`${v} (not found)`, v));   // a stack since deleted: shown, not silently changed
  sel.value = v;
}

function applyParamsToUI() {
  $$("#paramGroups [data-key], #optParams [data-key]").forEach(inp => {
    const v = S.params[inp.dataset.key];
    if (inp.type === "checkbox") inp.checked = !!v; else inp.value = v;
  });
  showSiiStack();
  syncParamOutputs();
  syncRotationUI();
}
/* The picture's orientation (finishing setting "rotation": 0 / 90 / 180 / 270 degrees clockwise), chosen in the viewer toolbar; None resets it. */
const ROTATIONS = [0, 90, 180, 270];
function syncRotationUI() {
  const r = ROTATIONS.includes(+S.params?.rotation) ? +S.params.rotation : 0;
  $$("#rotationSeg [data-rotation]").forEach(b => b.classList.toggle("active", +b.dataset.rotation === r));
}
function setRotation(deg) {
  if (!ROTATIONS.includes(deg)) return;
  S.params = { ...S.params, rotation: deg };
  syncRotationUI(); saveParams(); schedulePreview(0);
}
function syncParamOutputs() {
  $$("#paramGroups input[type=range], #optParams input[type=range]").forEach(inp => { inp.parentElement.querySelector("output").textContent = (+inp.value).toFixed(inp.step < 0.05 ? 3 : 2); });
}
/* Per-dataset settings are stored as the values the user changed away from the defaults of the day ({changed, base}); on load only the changes are kept over the
   current defaults.  A plain object from an older build is discarded: it froze that build's defaults (asinh, synthetic luminance 0.8, colour preservation 0.7 ...)
   as if the user had chosen them. */
function saveParams() {
  if (!S.folder) return;
  const base = currentDefaults(), changed = {};
  for (const [k, v] of Object.entries(S.params)) if (JSON.stringify(base[k]) !== JSON.stringify(v)) changed[k] = v;
  // what Auto-finish set (S.autoParams) is a measurement of one stack, not a choice of the user: marked, so that it is not carried into other defaults
  const auto = Object.keys(changed).filter(k => S.autoParams && k in S.autoParams && JSON.stringify(S.autoParams[k]) === JSON.stringify(changed[k]));
  store.set("params:" + S.folder, { changed, base, auto });
}
function storedParams(folder) {
  const rec = store.get("params:" + folder, null);
  if (!rec || typeof rec !== "object" || !rec.changed || !rec.base) { if (rec) store.set("params:" + folder, null); return {}; }
  const now = currentDefaults(), changed = { ...rec.changed };
  let auto = rec.auto;
  // saved before the marks: ghs_d2 / star_stretch have no control on the page, only Auto-finish sets them, and then every value is its (the palette it
  // cannot have chosen - auto only takes the palettes of the two recorded lines - and the rotation are the user's)
  if (!auto) auto = ("ghs_d2" in changed || "star_stretch" in changed)
    ? Object.keys(changed).filter(k => k !== "rotation" && k !== "sii_stack" && !(k === "palette" && !["auto", "natural", "hoo", "hoo_improved", "hoo_warm", "foraxx", "nbn"].includes(changed[k]))) : [];
  const stale = !rec.auto || Object.keys(now).some(k => JSON.stringify(now[k]) !== JSON.stringify(rec.base[k]));
  S.autoParams = null;
  if (auto.length && stale) {
    auto.forEach(k => delete changed[k]);
    toast("Settings of an earlier Auto-finish were left out: the current defaults are in use");
  } else if (auto.length) S.autoParams = Object.fromEntries(auto.map(k => [k, changed[k]]));
  return changed;
}

function buildPresets() {
  const bar = $("#presets");
  bar.innerHTML = Object.keys(S.system.presets).map(n => `<button data-preset="${n}">${n}</button>`).join("");
  $$("button", bar).forEach(b => b.onclick = () => {
    S.params = { ...currentDefaults(), ...S.system.presets[b.dataset.preset], rotation: S.params.rotation ?? 0, sii_stack: S.params.sii_stack ?? "synthetic" };   // a preset is a look: the orientation stays
    applyParamsToUI(); saveParams(); schedulePreview(0);
    toast(`Preset: ${b.dataset.preset}`);
  });
}

/* ------------------------------------------------------------ dataset */
async function openDataset(folder) {
  if (!folder) return;
  try {
    const r = await api("/api/open", { method: "POST", body: { folder } });
    folder = r.status.folder || folder;          // the server's canonical form (sorted, absolute)
    S.folder = folder; store.set("lastFolder", folder);
    if (typeof Explore !== "undefined") Explore.reset();
    S.status = r.status; S.frames = r.frames;
    S.params = { ...currentDefaults(), ...storedParams(folder) };
    applyParamsToUI();
    const parts = r.status.folders || [folder];
    $("#datasetTitle").textContent = `${r.status.object || ""} · ${parts.length > 1 ? `${parts.length} sessions stacked together` : folder}`;
    $("#datasetTitle").title = parts.join("\n");
    if (!S.treePending) {                       // a newer tick waits to be opened: the tree keeps showing it
      const first = S.datasets.find(d => d.path === parts[0]);
      $("#targetSelect").value = first ? targetOf(first) : "";
      S.treeSel = new Set(parts);
      if (first) rememberSelection(targetOf(first), parts);
      renderTree();
    }
    const nb = r.status.narrowband;
    $("#datasetInfo").innerHTML = `<span>Object</span><b>${r.status.object || "–"}</b><span>Filter</span><b>${r.status.filter || "–"} ${nb ? "(dual-band → HOO)" : "(broadband RGB)"}</b>${parts.length > 1 ? `<span>Sessions</span><b>${parts.length}</b>` : ""}<span>Frames</span><b>${(r.status.exposure_groups || []).length > 1 ? r.status.exposure_groups.reduce((a, g) => a + g.n, 0) : r.status.n_files}</b>${r.status.telescope ? `<span>Telescope</span><b>${r.status.telescope}</b>` : ""}<span>Calibration</span><b class="small" title="${calibTitle(r.status.calibration)}">${r.status.calibration ? r.status.calibration.summary : "black level from header"}</b><span>Cache</span><b class="small">${r.status.workdir.split("/").slice(-2).join("/")}</b>`;
    updateSteps(); renderFrames(); loadCalibration(); loadAutofinish(); loadSiiStacks();
    if (r.status.stacked) schedulePreview(0); else showPlaceholder(true);
    refreshExports(); refreshDiag();
    attachActiveJob();
  } catch (e) {
    toast(e.message, true);
    if (!S.treePending) { S.treeSel = new Set(splitFolders(S.folder)); renderTree(); }
  }
}

function calibTitle(c) {
  if (!c) return "No bias / dark / flat masters found: the black level comes from the BIAS header and hot pixels from the temporal median of the subs.";
  const m = (k, lbl) => c[k] ? `${lbl}: ${c[k].file}` : null;
  return [m("dark", "Dark"), m("bias", "Bias"), m("flat", "Flat"), m("flat_bias", "Flat bias"),
    c.dark_scale ? `Thermal scale fitted per sub on the dark's hot pixels: ${c.dark_scale.join("–")}` : null,
    c.light_temp != null ? `Lights at ${Math.round(c.light_temp)} °C` : null, ...(c.notes || [])].filter(Boolean).join("\n").replace(/"/g, "&quot;");
}

/* ------------------------------------------------------------ calibration */
async function loadCalibration() {
  if (!S.folder) return;
  let c;
  try { c = await api(`/api/calibration?folder=${encodeURIComponent(S.folder)}`); } catch (e) { $("#calibInfo").textContent = e.message; return; }
  if (c.status) { S.status = c.status; updateSteps(); }
  S.calib = c;
  const p = c.profile || {}, r = c.report || {}, L = r.lights || {};
  const row = (k, v) => v === undefined || v === null || v === "" ? "" : `<span>${k}</span><b>${v}</b>`;
  const m = x => x ? `${esc(x.file)}${x.temp != null ? ` · ${x.temp} °C` : ""}${x.stack > 1 ? ` · ${x.stack} frames` : ""}` : "—";
  let html = row("Telescope", esc(p.telescope || "unknown")) +
    row("Sensor", `${esc(p.sensor || "from headers")} · ${p.bayer} · ${p.bit_depth}-bit`) +
    row("Optics", `${p.focallen} mm · ${p.pixsize} µm`) +
    row("Lights", `${c.n_lights} × ${L.exptime ?? "?"} s · gain ${L.gain ?? "?"}${L.filter ? " · " + esc(L.filter) : ""}${L.temp_range ? ` · ${L.temp_range[0]}–${L.temp_range[1]} °C` : ""}`) +
    (p.device_rejected ? row("Live-stack rejects", `${p.device_rejected} (graded here like any other sub)`) : "");
  if (c.report) {
    html += row("Dark", m(r.dark)) + row("Bias", m(r.bias)) + row("Flat", m(r.flat)) +
      row("Thermal scale", r.dark_scale ? `×${r.dark_scale[0]}–${r.dark_scale[1]} per sub (fitted on the dark's hot pixels)` : "") +
      row("Flat check", r.flat_check ? `sky unevenness ${r.flat_check.before} → ${r.flat_check.after} ADU` : "") +
      row("Pedestal", r.pedestal != null ? `${r.pedestal} ADU (16-bit)` : "") +
      (r.chosen_by_hand || []).map(x => `<div class="note muted">chosen by hand: ${esc(x)}</div>`).join("") +
      (r.notes || []).map(n => `<div class="note">${esc(n)}</div>`).join("");
  } else {
    html += `<div class="note">${c.prefs && !c.prefs.enabled ? "Calibration masters switched off" : "No calibration masters found"}: black level from the BIAS header, hot pixels from the temporal median.</div>`;
  }
  if (c.env) html += `<div class="note muted">ASTROPHOTO_CALIB=${esc(c.env)}</div>`;
  if (c.error) html += `<div class="note">${esc(c.error)}</div>`;
  $("#calibInfo").innerHTML = html;
  $("#calibBadge").textContent = c.report ? `· ${c.report.summary}` : "· none";
  const pr = c.prefs || {};
  $("#cal-enabled").checked = pr.enabled !== false;
  $("#cal-library").value = pr.library || "";
  for (const k of ["dark", "flat", "bias"]) {
    const opts = (c.candidates || {})[k] || [];
    const cur = pr[k] || "auto";
    $(`#cal-${k}`).innerHTML = [`<option value="auto">Auto${r[k] ? " (" + esc(r[k].file) + ")" : ""}</option>`, `<option value="none">None</option>`,
      ...opts.map(o => `<option value="${esc(o.path)}" title="${esc(o.path)}">${m(o)}</option>`)].join("");
    $(`#cal-${k}`).value = [...$(`#cal-${k}`).options].some(o => o.value === cur) ? cur : "auto";
  }
}

async function saveCalibration() {
  if (!S.folder) return toast("Open a dataset first", true);
  const prefs = { enabled: $("#cal-enabled").checked, library: $("#cal-library").value.trim(),
    dark: $("#cal-dark").value, flat: $("#cal-flat").value, bias: $("#cal-bias").value };
  try { await api("/api/calibration", { method: "POST", body: { folder: S.folder, prefs } }); } catch (e) { return toast(e.message, true); }
  startJob("calibrate");
}

function updateSteps() {
  const st = S.status || {};
  $("#step-calibrate").classList.toggle("done", !!(st.calibration_checked || st.calibration));
  $("#step-analyse").classList.toggle("done", !!st.analysed);
  $("#step-stack").classList.toggle("done", !!st.stacked);
  $("#step-denoise").classList.toggle("done", !!st.denoised);
  $("#step-starnet").classList.toggle("done", !!st.star_remover);
  $("#step-autofinish").classList.toggle("done", !!st.autofinished);
}

/* ------------------------------------------------------------ auto-finish */
const AF_LABELS = { sky_L: "Sky brightness", sky_C: "Sky colour cast", sig_L50: "Object midtones", sig_L90: "Object highlights",
  peak_L: "Brightest structure", detail: "Structure contrast", detail_snr: "Structure / grain", C50: "Colourfulness",
  C90: "Colour (vivid parts)", star_frac: "Star coverage", star_C: "Star colour", sky_noise: "Sky grain",
  sky_blotch: "Sky colour mottle", obj_blotch: "Object colour mottle", "zone structure": "Structure shown (faint / mid / bright)",
  colourfulness: "Colourfulness", sky_pixel_noise: "Sky grain", "subject gamut / colour noise": "Gamut / colour noise",
  "star-ring blue excess": "Star-ring colour" };
// a decision's measurement: a number, the candidates it tried (value + score, ✗ = failed a gate), or a small object
function afMeasure(v) {
  if (v === null || v === undefined) return "–";
  if (typeof v === "number") return (+v).toFixed(Math.abs(v) < 0.1 && v !== 0 ? 3 : 2);
  if (Array.isArray(v)) return v.map(c => (c && typeof c === "object")
    ? `${esc(c.value ?? "")}${c.score !== undefined && c.score !== null ? " (" + (+c.score).toFixed(3) + ")" : c.sky_pixel_noise !== undefined ? " (" + c.sky_pixel_noise + ")" : c.blue_excess !== undefined ? " (" + c.blue_excess + ")" : ""}${c.feasible === false || c.pass === false ? " ✗" : ""}${c.error ? " (failed)" : ""}`
    : esc(c)).join(", ");
  if (typeof v === "object") return Object.entries(v).slice(0, 6).map(([k, x]) => `${esc(k)} ${typeof x === "number" ? (+x).toPrecision(3) : (x && typeof x === "object" ? "…" : esc(x))}`).join(", ");
  return esc(v);
}
function renderAutofinish(res) {
  const box = $("#afReport");
  if (!res || !res.report) { box.hidden = true; box.innerHTML = ""; return; }
  const r = res.report;
  const fv = v => typeof v === "number" ? (+v).toFixed(Math.abs(v) < 0.1 && v !== 0 ? 3 : 2) : esc(v ?? "–");
  const head = [r.reference, r.class].filter(Boolean).map(esc).join(" · ");
  const steps = Array.isArray(r.steps) ? r.steps : (Array.isArray(r.decisions) ? r.decisions : []);
  // one row per decision: what was set, from what measured value, and why
  const rows = steps.map(st => `<tr><td>${esc(st.step ?? st.param ?? st.name ?? "")}</td>` +
    `<td class="mono">${st.from !== undefined ? fv(st.from) + " → " : ""}<b>${fv(st.to ?? st.value)}</b></td>` +
    `<td>${st.measured !== undefined && st.measured !== null ? esc(AF_LABELS[st.measured] || st.measured) + (st.before !== undefined && st.before !== null ? ": " + afMeasure(st.before) + (st.after !== undefined && st.after !== null ? " → " + afMeasure(st.after) : "") : "") : ""}` +
    `${st.target !== null && st.target !== undefined ? ` <span class="muted">(aim ${fv(st.target)})</span>` : ""}</td>` +
    `<td class="muted">${esc(st.why ?? st.reason ?? "")}</td></tr>`).join("");
  const sec = r.seconds !== undefined ? `<span>${fmtDur(r.seconds)}</span>` : "";
  box.innerHTML = `<div class="afrow"><span>✨ <b>Auto-finish</b>${head ? " · " + head : ""}</span>${sec}</div>` +
    (rows ? `<details open><summary>What it did (${steps.length} settings)</summary><table class="afsteps"><tr class="muted"><td>setting</td><td>value</td><td>measured</td><td>why</td></tr>${rows}</table></details>` : "") +
    `<details><summary>Report</summary><pre class="small" style="white-space:pre-wrap">${esc(JSON.stringify(r, null, 1))}</pre></details>`;
  box.hidden = false;
}
function applyAutofinish(res) {
  if (!res?.params) return;
  S.params = { ...S.params, ...res.params };
  S.autoParams = { ...res.params };
  applyParamsToUI(); saveParams(); schedulePreview(0);
  renderAutofinish(res);
}
async function loadAutofinish() {
  if (!S.folder) return;
  try { renderAutofinish((await api(`/api/autofinish?folder=${encodeURIComponent(S.folder)}`)).result); } catch { renderAutofinish(null); }
}

/* ------------------------------------------------------------ hyper-tune */
function syncHypertune() { $("#hypertuneTrials").hidden = !$("#sp-hypertune").checked; }
// the stack / restore options the hyper-tune chose, shown in Integration & options (the processing settings come back as the Auto-finish params)
function applyHypertune(rep) {
  const set = [];
  for (const [k, v] of Object.entries(rep.stack_params || {})) {
    const el = $("#sp-" + k); if (!el || ["hypertune", "hypertune_trials", "autofinish", "star_remover", "device"].includes(k)) continue;
    if (el.type === "checkbox") { if (el.checked !== !!v) { el.checked = !!v; set.push(k); } }
    else if (String(el.value) !== String(v) && (el.tagName !== "SELECT" || [...el.options].some(o => o.value === String(v)))) { el.value = String(v); set.push(k); }
    if (el.type === "range" && el.nextElementSibling?.tagName === "OUTPUT") el.nextElementSibling.textContent = (+v).toFixed(1);
  }
  return set;
}
function renderHypertune(rep) {
  const box = $("#afReport");
  const f = v => typeof v === "number" ? +v.toPrecision(4) : esc(v ?? "–");
  // one block per stage (the panel is narrow): the stage and its score, yours -> best; then what changed, wrapped
  const rows = (rep.stages || []).map(st => {
    const ch = Object.entries(st.changed || {}).map(([k, [a, b]]) => `${esc(k)} ${f(a)} → <b>${f(b)}</b>`).join(" · ");
    const res = st.state === "done"
      ? `${esc(st.score)} ${f(st.baseline)} → <b>${f(st.best)}</b>${st.is_baseline ? " · yours kept" : ""}${st.feasible === false ? ' · <span style="color:var(--bad)">no trial met every constraint</span>' : ""}`
      : `<span class="muted">${esc(st.state)}${st.reason ? ": " + esc(st.reason) : ""}</span>`;
    return `<div class="htstage"><div class="htrow"><b>${esc(st.label || st.stage)}</b>${st.study ? ` <a href="#" data-study="${esc(st.study)}">study</a>` : ""}</div>` +
      `<div class="mono small">${res}</div>${ch ? `<div class="small muted htch">${ch}</div>` : ""}</div>`;
  }).join("");
  const g = rep.export_gates;
  const html = `<div class="afrow"><span>🔬 <b>Hyper-tune</b> · ${rep.trials_per_stage} trials per stage</span><span>${fmtDur(rep.seconds)}</span></div>` +
    `<details open><summary>Best of every stage</summary>${rows}` +
    (g ? `<p class="small muted">Export gates: ${g.passed ? "all pass" : "failed: " + esc((g.failed || []).join(", "))}</p>` : "") + `</details>`;
  $("#htReport")?.remove();
  box.insertAdjacentHTML("afterbegin", `<div id="htReport">${html}</div>`);
  box.hidden = false;
  $$("#afReport [data-study]").forEach(a => a.onclick = e => { e.preventDefault(); switchTab("lab"); if (typeof Lab !== "undefined" && Lab.open) Lab.open(a.dataset.study); });
}

function resetStackParams(quiet = false) {
  // every option back to the defaults in force (served by /api/system: the pipeline's, with the user's own changes)
  setStackParams(S.system.stack_defaults);
  if (!quiet) toast("Integration & compute options reset to defaults");
}
function setStackParams(D) {
  for (const [k, v] of Object.entries(D)) {
    const el = $("#sp-" + k); if (!el) continue;
    if (el.type === "checkbox") el.checked = !!v;
    else if (el.tagName === "SELECT" && ![...el.options].some(o => o.value === String(v))) continue;
    else el.value = String(v);
    if (el.type === "range" && el.nextElementSibling?.tagName === "OUTPUT") el.nextElementSibling.textContent = (+v).toFixed(1);
  }
  syncHypertune();
}
function setExportOpts(eo) {
  const q = $("#ex-quality"); q.value = eo.quality; if (q.nextElementSibling?.tagName === "OUTPUT") q.nextElementSibling.textContent = eo.quality;
  const up = $("#ex-upscale"), opt = [...up.options].find(o => +o.value === +eo.upscale); if (opt) up.value = opt.value;
  $("#ex-tiff").checked = !!eo.tiff;
}
function resetExportOpts() { setExportOpts(S.system.export_defaults); }

/* ------------------------------------------------------------ settings from an experiment */
let EXPERIMENTS = [];
async function loadExperimentChoices() {
  try { EXPERIMENTS = (await api("/api/lab/best")).studies; } catch { return; }
  const sel = $("#sp-experiment"), cur = sel.value;
  const f = v => typeof v === "number" ? +v.toPrecision(4) : v;
  sel.innerHTML = `<option value="">—</option>` + EXPERIMENTS.map(e =>
    `<option value="${e.id}">${e.name} · ${e.task_label} · trial #${e.trial} (${e.objectives.map((o, i) => `${o.metric} ${f(e.values[i])}`).join(", ")})${e.state === "running" ? " · still running" : ""}</option>`).join("");
  if (EXPERIMENTS.some(e => e.id === cur)) sel.value = cur;
}
function applyExperiment(id) {
  const e = EXPERIMENTS.find(x => x.id === id);
  if (!e) { $("#sp-experiment-info").textContent = ""; return; }
  const set = [];
  // the single GraXpert deconvolution choice before the objects / stars split (studies run before it)
  const legacy = { graxpert_obj: ["graxpert", "none"], graxpert_stellar: ["none", "graxpert"], graxpert_both: ["graxpert", "graxpert"] };
  for (const [k, v] of Object.entries(e.settings)) {
    const el = $("#sp-" + k); if (!el) continue;
    if (k === "deconv_method" && legacy[v]) [el.value, $("#sp-deconv_stars_method").value] = legacy[v];
    else if (el.type === "checkbox") el.checked = !!v; else el.value = String(v);
    if (k === "deconv_method" || k === "deconv_stars_method") el.dispatchEvent(new Event("change", { bubbles: true }));
    set.push(`${k} = ${v}`);
  }
  const proc = Object.entries(e.processing || {});
  for (const [k, v] of proc) { S.params[k] = v; set.push(`${k} = ${v} (processing)`); }
  if (proc.length) { applyParamsToUI(); saveParams(); schedulePreview(0); }
  const other = Object.entries(e.not_pipeline || {}).map(([k, v]) => `${k} = ${v}`);
  $("#sp-experiment-info").innerHTML = `Applied trial #${e.trial} of “${e.name}” (${e.criterion}) on ${e.dataset}: ${set.join(", ")}.` +
    (other.length ? ` Not pipeline settings (not applied): ${other.join(", ")}.` : "") + " Re-run the step to use them.";
  toast(`Settings of “${e.name}” applied`);
}
document.addEventListener("change", e => { if (e.target.id === "sp-experiment") applyExperiment(e.target.value); });

/* ------------------------------------------------------------ jobs */
// Only the options the Siril backend honours are in the page; the others (the old ImageMM /
// Noise2Noise ones) are still accepted by the API and ignored, so they are not sent.
function stackParams() {
  const g = id => $("#sp-" + id);
  const on = g("deconv_method").value !== "none" || g("deconv_stars_method").value !== "none";
  return {
    mode: g("mode").value, scale: parseFloat(g("scale").value), sensitivity: parseFloat(g("sensitivity").value),
    sigma_low: parseFloat(g("sigma_low").value), sigma_high: parseFloat(g("sigma_high").value),
    rejection: g("rejection").value, stack_weighting: g("stack_weighting").value, exposure_combine: g("exposure_combine").value,
    normalisation: g("normalisation").value,
    drizzle_pixfrac: parseFloat(g("drizzle_pixfrac").value) || 0, drizzle_kernel: g("drizzle_kernel").value,
    local_norm: g("local_norm").checked, pattern_correction: g("pattern_correction").checked,
    defect_map: g("defect_map").checked, dark_scaling: g("dark_scaling").checked, channel_alignment: g("channel_alignment").checked,
    dark_optimisation: g("dark_optimisation").checked,
    deconv_method: g("deconv_method").value, deconv_stars_method: g("deconv_stars_method").value, ai_deconvolution: on,
    denoise_method: g("denoise_method").value, superres_method: g("superres_method").value, satellite_removal: g("satellite_removal").checked,
    graxpert_psfsize: parseFloat(g("graxpert_psfsize").value) || 0,
    roi_crop_percent: Math.max(0, Math.min(100, parseFloat(g("roi_crop_percent").value) || 0)),
    roi_center: g("roi_center").value, roi_target: g("roi_target").value.trim(),
    star_remover: g("star_remover").checked, cleanup_intermediates: g("cleanup_intermediates").checked,
    autofinish: g("autofinish").checked,
    hypertune: g("hypertune").checked,
    hypertune_trials: Math.max(10, Math.min(500, parseInt(g("hypertune_trials").value) || 25)),
    device: g("device") ? g("device").value : "auto",
  };
}
function exportOpts() {
  return { quality: parseInt($("#ex-quality").value), upscale: parseFloat($("#ex-upscale").value), tiff: $("#ex-tiff").checked };
}

async function startJob(kind) {
  if (!S.folder) return toast("Open a dataset first", true);
  try {
    const job = await api("/api/jobs", { method: "POST", body: { kind, folder: S.folder, params: S.params, stack_params: stackParams(), export: exportOpts() } });
    S.job = job; $("#jobCard").hidden = false;
    if (job.position > 1 || (job.waiting_on || []).length) toast(`Queued: ${job.label} runs after ${job.waiting_on.length} job(s) ahead of it`);
    pollJob();
  } catch (e) { toast(e.message, true); }
}
// jobs run one at a time on the server; more can be queued while one runs
function setJobButtons(busy) { }

function fmtDur(s) {
  if (s === null || s === undefined || !isFinite(s)) return "–";
  s = Math.round(s);
  if (s < 60) return `${s}s`;
  const m = Math.floor(s / 60), h = Math.floor(m / 60);
  return h ? `${h}h ${String(m % 60).padStart(2, "0")}m` : `${m}m ${String(s % 60).padStart(2, "0")}s`;
}
function jobSummary(j) {
  if (j.state === "queued") {
    const w = (j.waiting_on || []).map(x => `${x.label} (${x.dataset || ""}${x.state === "paused" ? ", paused" : ""})`);
    return `Waiting in the queue${j.position ? ` (#${j.position})` : ""}${w.length ? " — after " + w.join(", ") : ""}` +
      (j.typical_total ? ` · takes ≈ ${fmtDur(j.typical_total)}` : "");
  }
  if (j.state === "paused") return `Paused · ${esc(j.message)} · ${fmtDur(j.active)} active (GPU/RAM still held)`;
  let t = `${esc(j.message)} · ${fmtDur(j.active)}`;
  if (j.stage_eta !== null && j.stage_eta !== undefined) t += ` · this stage ≈ ${fmtDur(j.stage_eta)} left`;
  if (j.total_eta !== undefined) t += ` · whole job ≈ ${fmtDur(j.total_eta)} left (from ${j.typical_basis})`;
  return t;
}

async function attachActiveJob() {
  // after a page refresh: pick up this dataset's queued / running / paused job again
  try {
    const r = await api("/api/jobs");
    const mine = r.active.find(j => j.folder === S.folder);
    if (mine && (!S.job || S.job.id !== mine.id)) { S.job = mine; $("#jobCard").hidden = false; pollJob(); }
  } catch { }
}

async function pollJob() {
  if (!S.job) return;
  let j;
  try { j = await api(`/api/jobs/${S.job.id}`); } catch { setTimeout(pollJob, 2000); return; }
  if (S.job?.id !== j.id) return;
  $("#progBar").style.width = (j.progress * 100).toFixed(1) + "%";
  $("#progMsg").innerHTML = jobSummary(j);
  $("#progLog").innerHTML = (j.log || []).map(([t, m]) => `<div>${t.toFixed(0).padStart(4)}s  ${esc(m)}</div>`).join("");
  $("#progLog").scrollTop = 1e9;
  const pb = $("#pauseJob");
  pb.hidden = !(j.state === "running" || j.state === "paused");
  pb.textContent = j.state === "paused" ? "Resume" : "Pause";
  if (j.kind === "tools") { /* shown in the Tools panel */ }
  const stepEl = { calibrate: "#step-calibrate", analyse: "#step-analyse", stack: "#step-stack", denoise: "#step-denoise", starnet: "#step-starnet", autofinish: "#step-autofinish" }[j.kind];
  $$(".steps li").forEach(li => li.classList.remove("running"));
  if (stepEl && (j.state === "running" || j.state === "paused")) $(stepEl).classList.add("running");
  if (["running", "queued", "paused"].includes(j.state)) { setTimeout(pollJob, j.state === "queued" ? 1500 : 800); return; }
  $$(".steps li").forEach(li => li.classList.remove("running"));
  pb.hidden = true;
  S.job = null;
  if (j.state === "done") {
    toast(`${j.label} finished in ${fmtDur(j.active)}`);
    if (j.folder === S.folder) {
      const r = await api("/api/open", { method: "POST", body: { folder: S.folder } });
      S.status = r.status; S.frames = r.frames; updateSteps(); renderFrames();
      // the settings Auto-finish tuned (alone, or before the export of Run everything) become the sliders'
      if (j.result?.hypertune) applyHypertune(j.result.hypertune);
      if (j.result?.autofinish) { applyAutofinish(j.result.autofinish); toast(j.result?.hypertune ? "Hyper-tune: every stage's best settings applied" : "Auto-finish: settings set from the measurements of the image"); }
      if (j.result?.hypertune) renderHypertune(j.result.hypertune);
      else if (S.status.stacked) schedulePreview(0);
      if (["calibrate", "analyse", "all"].includes(j.kind)) loadCalibration();
      if (j.kind === "calibrate" && j.result?.changed_analysis) toast("Calibration changed: the frame analysis was dropped — run Analyse frames again");
      if (j.kind === "export" || j.kind === "all") { refreshExports(); switchTab("export"); }
      refreshDiag();
    }
  } else if (j.state === "error") {
    toast(j.message, true); console.error(j.traceback);
    // keep the failure on screen: the stage it reached, the traceback and the device memory
    $("#jobCard").hidden = false;
    $("#progMsg").innerHTML = `<b style="color:var(--bad)">${esc(j.message)}</b> · ${fmtDur(j.active)}` +
      (j.stage ? `<div class="muted small">Last stage: ${esc(j.stage)}</div>` : "") +
      `<details open class="small" style="margin-top:6px"><summary>Traceback (also in job_errors.log in the session folder)</summary>` +
      `<pre class="log" style="max-height:320px;user-select:text">${esc((j.device_state ? j.device_state + "\n\n" : "") + (j.traceback || ""))}</pre></details>`;
  } else toast(j.state === "interrupted" ? "Interrupted" : "Cancelled");
}

/* ------------------------------------------------------------ preview */
let previewTimer = null;
function schedulePreview(delay = 350) {
  clearTimeout(previewTimer);
  previewTimer = setTimeout(requestPreview, delay);
}
function showPlaceholder(v) { $("#placeholder").style.display = v ? "flex" : "none"; }

async function fetchImage(which) {
  const size = $("#previewSize").value;
  const r = await fetch("/api/preview", { method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ folder: S.folder, params: S.params, which, size: size === "full" ? null : parseInt(size) }) });
  if (r.status === 204) { const e = new Error("superseded"); e.superseded = true; throw e; }   // a newer preview was asked for: it renders instead
  if (!r.ok) { let m = r.statusText; try { m = (await r.json()).detail; } catch { } const e = new Error(m); e.status = r.status; throw e; }
  return { url: URL.createObjectURL(await r.blob()), t: r.headers.get("X-Render-Time"), w: +r.headers.get("X-Width"), h: +r.headers.get("X-Height") };
}

async function requestPreview() {
  if (!S.folder || !S.status?.stacked) return;
  const seq = ++S.previewSeq;
  $("#spinner").hidden = false;
  try {
    const after = await fetchImage("after");
    if (seq !== S.previewSeq) return;
    const first = !$("#imgAfter").src;
    const sizeChanged = after.w !== S.imgW || after.h !== S.imgH;     // a quarter-turn rotation swaps the sides
    $("#imgAfter").src = after.url;
    S.imgW = after.w; S.imgH = after.h;
    $("#renderInfo").textContent = `${after.w}×${after.h}px · rendered in ${after.t}s`;
    showPlaceholder(false);
    if (S.view !== "after") { const b = await fetchImage("before"); $("#imgBefore").src = b.url; }
    $("#imgBefore").style.width = S.imgW + "px"; $("#imgBefore").style.height = S.imgH + "px";
    if (first || sizeChanged) fitView();
    layoutSplit();
  } catch (e) {
    if (e.superseded || seq !== S.previewSeq) return;     // an older request: the newest one reports for itself
    // 409: a job holds the pipeline (one at a time) - say so in the pane instead of a toast that
    // disappears, and try again when the job is likely done
    if (e.status === 409 && !$("#imgAfter").src) {
      $("#placeholder .ph-inner p").innerHTML = "A pipeline job is running.<br>The preview appears when it finishes.";
      showPlaceholder(true);
      schedulePreview(8000);
    } else toast(e.message, true);
  }
  finally { if (seq === S.previewSeq) $("#spinner").hidden = true; }
}

/* ------------------------------------------------------------ viewer zoom/pan/split */
function applyZoom() {
  const z = S.zoom;
  $("#stage").style.transform = `translate(${z.x}px, ${z.y}px) scale(${z.s})`;
}
function fitView() {
  const c = $("#canvas").getBoundingClientRect();
  if (!S.imgW) return;
  const s = Math.min(c.width / S.imgW, c.height / S.imgH) * 0.98;
  S.zoom = { s, x: (c.width - S.imgW * s) / 2, y: (c.height - S.imgH * s) / 2 };
  applyZoom();
}
function zoomAt(factor, cx, cy) {
  const z = S.zoom;
  const ns = Math.min(8, Math.max(0.05, z.s * factor));
  z.x = cx - (cx - z.x) * (ns / z.s); z.y = cy - (cy - z.y) * (ns / z.s); z.s = ns;
  applyZoom();
}
function layoutSplit() {
  const wrap = $("#beforeWrap"), handle = $("#splitHandle");
  if (S.view === "after") { wrap.style.display = "none"; handle.hidden = true; return; }
  wrap.style.display = "block";
  const w = S.view === "before" ? S.imgW : S.imgW * S.split;
  wrap.style.width = w + "px"; wrap.style.height = S.imgH + "px";
  handle.hidden = S.view !== "split"; handle.style.left = w + "px";
}

function bindViewer() {
  const c = $("#canvas");
  c.addEventListener("wheel", e => { e.preventDefault(); const r = c.getBoundingClientRect(); zoomAt(e.deltaY < 0 ? 1.15 : 1 / 1.15, e.clientX - r.left, e.clientY - r.top); }, { passive: false });
  let drag = null;
  // pointer events with capture: the browser's own image drag-and-drop never starts (it would
  // swallow the button release and leave the view stuck in pan mode)
  $$("img", c).forEach(im => { im.draggable = false; });
  c.addEventListener("dragstart", e => e.preventDefault());
  c.addEventListener("pointerdown", e => {
    if (e.button !== 0) return;
    e.preventDefault();
    c.setPointerCapture(e.pointerId);
    const r = c.getBoundingClientRect();
    if (S.view === "split") {
      const ix = (e.clientX - r.left - S.zoom.x) / S.zoom.s;
      if (Math.abs(ix - S.imgW * S.split) < 12 / S.zoom.s) { drag = { split: true }; return; }
    }
    drag = { x: e.clientX, y: e.clientY, zx: S.zoom.x, zy: S.zoom.y }; c.classList.add("dragging");
  });
  c.addEventListener("pointermove", e => {
    if (!drag) return;
    if (drag.split) {
      const r = c.getBoundingClientRect();
      S.split = Math.min(1, Math.max(0, ((e.clientX - r.left - S.zoom.x) / S.zoom.s) / S.imgW)); layoutSplit(); return;
    }
    S.zoom.x = drag.zx + e.clientX - drag.x; S.zoom.y = drag.zy + e.clientY - drag.y; applyZoom();
  });
  const end = e => { drag = null; c.classList.remove("dragging"); if (c.hasPointerCapture(e.pointerId)) c.releasePointerCapture(e.pointerId); };
  c.addEventListener("pointerup", end);
  c.addEventListener("pointercancel", end);
  c.addEventListener("dblclick", fitView);
  window.addEventListener("resize", fitView);
  $("#zoomFit").onclick = fitView;
  $("#zoom100").onclick = () => { const r = c.getBoundingClientRect(); zoomAt(1 / S.zoom.s, r.width / 2, r.height / 2); };
  $$("#rotationSeg [data-rotation]").forEach(b => b.onclick = () => setRotation(+b.dataset.rotation));
  $$(".segbtn[data-view]").forEach(b => b.onclick = async () => {
    $$(".segbtn[data-view]").forEach(x => x.classList.toggle("active", x === b));
    S.view = b.dataset.view;
    if (S.view !== "after" && S.folder) {
      try { const r = await fetchImage("before"); $("#imgBefore").src = r.url; $("#imgBefore").style.width = S.imgW + "px"; $("#imgBefore").style.height = S.imgH + "px"; } catch (e) { toast(e.message, true); }
    }
    layoutSplit();
  });
  $("#previewSize").onchange = () => schedulePreview(0);
}

/* ------------------------------------------------------------ frames */
function renderFrames() {
  const fr = S.frames.map((f, i) => ({ ...f, idx: i + 1 }));
  const acc = fr.filter(f => f.accepted);
  $("#framesCount").textContent = fr.length ? `${acc.length}/${fr.length}` : "";
  if (!fr.length) { $("#framesSummary").innerHTML = `<span class="muted">Run “Analyse frames” to measure every sub.</span>`; $("#framesTable tbody").innerHTML = ""; $("#charts").innerHTML = ""; return; }
  const exp = acc.reduce((a, f) => a + f.exptime, 0);
  const med = k => { const v = acc.map(f => f[k]).filter(x => x !== null && !Number.isNaN(x)).sort((a, b) => a - b); return v[Math.floor(v.length / 2)]; };
  const partial = fr.filter(f => f.accepted && f.obstructed > 0).length;
  $("#framesSummary").innerHTML = [
    [`${acc.length} / ${fr.length}`, "frames used"], [`${(exp / 60).toFixed(1)} min`, "integration"],
    [fmt(med("fwhm")) + " px", "median FWHM"], [fmt(med("elongation")), "median elongation"],
    [String(fr.length - acc.length), "rejected"], [String(partial), "partially masked"],
  ].map(([v, l]) => `<div class="stat"><b>${v}</b><span>${l}</span></div>`).join("");

  const { k, dir } = S.sort;
  fr.sort((a, b) => ((a[k] ?? -1e9) > (b[k] ?? -1e9) ? 1 : -1) * dir);
  $("#framesTable tbody").innerHTML = fr.map(f => `
    <tr class="${f.accepted ? "" : "rej"} ${f.is_reference ? "ref" : ""}" data-name="${f.name}">
      <td>${f.idx}</td><td title="${f.name}">${f.time ? f.time.slice(11, 19) : f.name}</td>
      <td><button class="toggle ${f.accepted ? "on" : ""} ${f.overridden ? "ovr" : ""}" title="${f.overridden ? "manual override (click to cycle)" : "automatic"}"></button></td>
      <td>${fmt(f.fwhm)}</td><td>${fmt(f.elongation)}</td><td>${f.n_stars}</td><td>${fmt(f.transparency)}</td>
      <td>${f.obstructed > 0 ? Math.round(f.obstructed * 100) + "%" : ""}</td><td>${fmt(f.background, 0)}</td><td>${fmt(f.weight)}</td>
      <td class="notes">${[...f.reasons, ...(f.device_rejected ? ["rejected by the telescope's live stack"] : [])].join("; ")}</td></tr>`).join("");
  $$("#framesTable tbody tr").forEach(tr => {
    tr.onmouseenter = () => showFramePreview(tr.dataset.name);
    $(".toggle", tr).onclick = async ev => {
      ev.stopPropagation();
      const f = S.frames.find(x => x.name === tr.dataset.name);
      // cycle: auto -> forced opposite -> back to auto
      const next = f.overridden ? null : !f.accepted;
      const r = await api("/api/frames/override", { method: "POST", body: { folder: S.folder, name: f.name, accepted: next } });
      S.frames = r.frames; renderFrames();
      toast("Frame selection changed – re-run “Register & integrate” to apply");
    };
  });
  renderCharts();
}

function showFramePreview(name) {
  const f = S.frames.find(x => x.name === name);
  if (!f) return;
  const tm = f.tile_mask || [];
  const cols = tm[0]?.length || 0;
  $("#framePreview").innerHTML = `<img src="/api/thumb?folder=${encodeURIComponent(S.folder)}&name=${encodeURIComponent(name)}" alt="">
    <div class="small" style="margin-top:8px"><b>${name}</b><br>${f.accepted ? "✓ used" : "✗ rejected"} · weight ${fmt(f.weight)} · anomaly score ${fmt(f.anomaly, 1)}</div>
    ${cols ? `<div class="small muted" style="margin-top:8px">Obstruction map (reference orientation, red = masked)</div>
    <div class="tilegrid" style="grid-template-columns:repeat(${cols},1fr)">${tm.flat().map(v => `<div style="background:${v > 0.5 ? "#2b3a2f" : "#a33"}"></div>`).join("")}</div>` : ""}`;
}

function renderCharts() {
  const fr = S.frames;
  const defs = [["fwhm", "FWHM (px)"], ["n_stars", "Detected stars"], ["transparency", "Transparency"], ["background", "Sky background"]];
  $("#charts").innerHTML = defs.map(([k, label]) => {
    const vals = fr.map(f => f[k]).filter(v => v !== null && !Number.isNaN(v));
    if (!vals.length) return "";
    const sorted = [...vals].sort((a, b) => a - b);
    const lo = sorted[Math.floor(sorted.length * 0.01)], hi = sorted[Math.ceil(sorted.length * 0.99) - 1];
    const W = 300, H = 70, n = fr.length;
    const y = v => H - 4 - (Math.min(Math.max(v, lo), hi) - lo) / ((hi - lo) || 1) * (H - 8);
    const pts = fr.map((f, i) => (f[k] === null || Number.isNaN(f[k])) ? "" :
      `<circle cx="${(i / Math.max(n - 1, 1) * (W - 6) + 3).toFixed(1)}" cy="${y(f[k]).toFixed(1)}" r="1.8" fill="${f.accepted ? "#4fb3c9" : "#e5534b"}"/>`).join("");
    return `<div class="chart"><h4>${label}</h4><svg viewBox="0 0 ${W} ${H}" preserveAspectRatio="none">${pts}</svg></div>`;
  }).join("");
}

/* ------------------------------------------------------------ export & diag */
function gatesPill(g) {
  if (!g) return "";                                                          // recorded nothing: say nothing
  if (g.error || g.passed === null) return `<span class="pill bad" title="the export could not measure its own gates">gates not measured</span>`;
  if (g.passed) return `<span class="pill">gates ok</span>`;
  const f = g.failed || [];
  return `<span class="pill bad" title="${f.join(", ")}">${f.length} gate${f.length === 1 ? "" : "s"} failed</span>`;
}
async function refreshExports() {
  if (!S.folder) return;
  const r = await api(`/api/exports?folder=${encodeURIComponent(S.folder)}`);
  $("#exportsList").innerHTML = r.exports.length ? r.exports.map(e => `
    <div class="exp"><a href="/api/download?inline=1&path=${encodeURIComponent(e.jpg)}" target="_blank"><img src="/api/download?inline=1&path=${encodeURIComponent(e.jpg)}" loading="lazy" alt=""></a>
      <div class="meta"><b>${e.name}</b>${gatesPill(e.gates)}<span class="muted">${e.created} · ${e.size_mb} MB</span>
      <span><a href="/api/download?path=${encodeURIComponent(e.jpg)}">JPG</a>${e.tif ? `<a href="/api/download?path=${encodeURIComponent(e.tif)}">16-bit TIFF</a>` : ""}${e.editable ? `<a href="#" data-edit-export="${esc(e.name)}" title="Load this image's settings into the Process tab">Edit</a>` : ""}</span></div></div>`).join("")
    : `<p class="muted">No exports yet.</p>`;
  $$("#exportsList a[data-edit-export]").forEach(a => a.onclick = ev => { ev.preventDefault(); editExport(a.dataset.editExport); });
}
/* Edit an export: its recorded processing settings, stack options and export options back into the page, and the Process tab
   rendering them.  The preview renders the dataset's current stack / restoration: when either was re-run since the export, say so. */
async function editExport(name) {
  let r;
  try { r = await api(`/api/export_settings?folder=${encodeURIComponent(S.folder)}&name=${encodeURIComponent(name)}`); }
  catch (e) { return toast(e.message, true); }
  S.params = { ...currentDefaults(), ...r.params };
  applyParamsToUI(); saveParams();
  applyHypertune({ stack_params: r.stack_params });
  for (const id of ["deconv_method", "deconv_stars_method"]) $("#sp-" + id)?.dispatchEvent(new Event("change", { bubbles: true }));
  const eo = r.export_opts;
  if (eo) setExportOpts(eo);
  switchTab("process");
  schedulePreview(0);
  const stale = [!r.same_stack && "stack", !r.same_restore && "linear restoration"].filter(Boolean);
  toast(stale.length ? `Settings of ${r.name} loaded. The ${stale.join(" and ")} changed since it was exported: the preview uses the current one; re-run with these options to reproduce it exactly.`
    : `Settings of ${r.name} loaded`, stale.length > 0);
}
async function refreshDiag() {
  if (!S.folder) return;
  const q = `folder=${encodeURIComponent(S.folder)}&t=${Date.now()}`;
  const ref = $("#diagRef");
  ref.onload = () => ($("#diagRefBox").hidden = false);
  ref.onerror = () => ($("#diagRefBox").hidden = true);
  ref.src = `/api/diagnostic?kind=reference&${q}`;
  for (const [k, id] of [["coverage", "Cov"], ["rejection", "Rej"]]) {
    const im = $("#diag" + id), box = $("#diag" + id + "Box");
    im.onload = () => (box.hidden = false); im.onerror = () => (box.hidden = true);
    im.src = `/api/diagnostic?kind=${k}&${q}`;
  }
  let li = {};
  try { li = await api(`/api/linear_info?folder=${encodeURIComponent(S.folder)}`); } catch { }
  $("#diagInfo").textContent = JSON.stringify({ stack: S.status?.stack_meta, processing: li }, null, 1);
  loadLogs();
}
async function loadLogs() {
  const box = $("#logList");
  let r = { logs: [] };
  try { r = await api(`/api/diagnostic?kind=logs&folder=${encodeURIComponent(S.folder)}`); } catch { }
  box.innerHTML = r.logs.length ? r.logs.map(l => `<div><a data-log="${esc(l.name)}">${esc(l.name)}</a> <span class="muted">${(l.bytes / 1024).toFixed(1)} kB · ${new Date(l.modified * 1000).toLocaleString()}</span></div>`).join("")
    : `<span class="muted">No stage logs yet: they appear when a Siril stage has run.</span>`;
  $$("a[data-log]", box).forEach(el => el.onclick = async () => {
    const t = await (await fetch(`/api/diagnostic?kind=log&name=${encodeURIComponent(el.dataset.log)}&folder=${encodeURIComponent(S.folder)}`)).text();
    const pre = $("#logText"); pre.textContent = t; pre.hidden = false; pre.scrollTop = 1e9;
  });
}

function switchTab(name) {
  $$(".tab").forEach(t => t.classList.toggle("active", t.dataset.tab === name));
  $$(".tabpane").forEach(p => p.classList.toggle("active", p.id === "tab-" + name));
  if (name === "process") setTimeout(fitView, 50);
  if (name === "diag") refreshDiag();
  if (name === "lab" && typeof Lab !== "undefined") Lab.show();
  if (name === "jobs") Jobs.show();
  if (name === "explore") setTimeout(() => Explore.show(), 30);
  if (name === "agent" && typeof Agent !== "undefined") Agent.show();
}

/* ------------------------------------------------------------ bindings */
function bindUI() {
  $("#targetSelect").onchange = e => selectTarget(e.target.value);
  $("#rescanLibrary").onclick = async () => {
    try { await loadDatasets(true); toast(`Library scanned: ${S.datasets.length} sessions`); } catch (e) { toast(e.message, true); }
  };
  $("#openCustom").onclick = async () => {
    const p = $("#customPath").value.trim(); if (!p) return;
    await openDataset(p);
  };
  $$("[data-job]").forEach(b => b.onclick = () => startJob(b.dataset.job));
  $("#sp-hypertune").onchange = syncHypertune;
  syncHypertune();
  $("#calSave").onclick = saveCalibration;
  $("#cancelJob").onclick = () => S.job && api(`/api/jobs/${S.job.id}/cancel`, { method: "POST" });
  $("#pauseJob").onclick = async () => {
    if (!S.job) return;
    const paused = $("#pauseJob").textContent === "Resume";
    try { await api(`/api/jobs/${S.job.id}/${paused ? "resume" : "pause"}`, { method: "POST" }); } catch (e) { toast(e.message, true); }
  };
  $("#exportBtn").onclick = $("#exportBtn2").onclick = () => startJob("export");
  $("#autofinishBtn").onclick = () => startJob("autofinish");
  $("#resetParams").onclick = () => { S.params = currentDefaults(); applyParamsToUI(); saveParams(); schedulePreview(0); };
  $$(".tab").forEach(t => t.onclick = () => switchTab(t.dataset.tab));
  $$("#framesTable th[data-k]").forEach(th => th.onclick = () => {
    const k = th.dataset.k; S.sort = { k, dir: S.sort.k === k ? -S.sort.dir : 1 }; renderFrames();
  });
  const sens = $("#sensSlider");
  sens.oninput = () => ($("#sensOut").textContent = (+sens.value).toFixed(1));
  sens.onchange = async () => {
    if (!S.folder || !S.frames.length) return;
    const r = await api("/api/frames/sensitivity", { method: "POST", body: { folder: S.folder, sensitivity: +sens.value } });
    S.frames = r.frames; renderFrames(); $("#sp-sensitivity").value = sens.value;
  };
  const sps = $("#sp-sensitivity");
  sps.oninput = () => (sps.nextElementSibling.textContent = (+sps.value).toFixed(1));
  sps.nextElementSibling.textContent = "1.0";
  const q = $("#ex-quality"); q.oninput = () => (q.nextElementSibling.textContent = q.value);
  bindViewer();
  $("#logsRefresh").onclick = loadLogs;
  $("#spReset").onclick = () => resetStackParams();
}

init().catch(e => toast(e.message, true));
