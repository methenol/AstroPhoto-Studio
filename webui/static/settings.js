/* Settings profiles and the user's own pipeline defaults (server: webui/userconf.py, /api/settings) */
const SettingsProfiles = (() => {
  let V = { profiles: {}, changed: [] };
  const page = () => ({ params: { ...currentDefaults(), ...S.params }, stack_params: stackParams(), export: exportOpts() });
  const show = v => v === "" ? "(empty)" : v === null ? "auto" : typeof v === "number" ? String(+v.toPrecision(6)) : String(v);

  // the settings of a profile (or the defaults) onto the page; the rotation and the ROI target stay the dataset's
  function apply(set) {
    S.params = { ...currentDefaults(), ...set.params, rotation: S.params.rotation ?? 0, sii_stack: S.params.sii_stack ?? "synthetic" };
    applyParamsToUI(); saveParams();
    setStackParams({ ...S.system.stack_defaults, ...set.stack_params, roi_target: $("#sp-roi_target").value });
    setExportOpts({ ...S.system.export_defaults, ...set.export });
    for (const id of ["deconv_method", "deconv_stars_method", "denoise_method"]) $("#sp-" + id)?.dispatchEvent(new Event("change", { bubbles: true }));
    if (S.folder) schedulePreview(0);
  }

  function take(v) {
    V = v;
    Object.assign(S.system, { defaults: v.defaults, stack_defaults: v.stack_defaults, export_defaults: v.export_defaults });
    render();
  }

  function render(selected) {
    const names = Object.keys(V.profiles).sort((a, b) => a.localeCompare(b));
    const sel = $("#profSelect"), cur = selected ?? sel.value;
    sel.innerHTML = names.length ? names.map(n => `<option value="${esc(n)}">${esc(n)}</option>`).join("") : `<option value="">No profiles saved yet</option>`;
    if (names.includes(cur)) sel.value = cur;
    sel.disabled = $("#profLoad").disabled = $("#profDelete").disabled = !names.length;
    const n = V.changed.length;
    $("#defState").innerHTML = n ? `Pipeline defaults: <b>yours</b>, ${n} setting${n > 1 ? "s" : ""} changed from stock` : `Pipeline defaults: <b>stock</b>`;
    $("#defChanged").hidden = !n;
    $("#defList").innerHTML = V.changed.map(c => `<div>${esc(c.key)}: <span class="muted">${esc(show(c.stock))} →</span> ${esc(show(c.value))}</div>`).join("");
    $("#defStock").disabled = !n;
  }

  // one request at a time, its error shown; the per-dataset changes are recorded again against the new defaults
  async function send(path, opts, done) {
    try { take(await api(path, opts)); if (S.folder) saveParams(); toast(done); return true; }
    catch (e) { toast(e.message, true); return false; }
  }

  async function save() {
    const name = $("#profName").value.trim().replace(/\s+/g, " ");
    if (!name) { $("#profName").focus(); return toast("Give the profile a name", true); }
    const overwrite = name in V.profiles;
    if (overwrite && !confirm(`Replace the profile “${name}” with the page's current settings?`)) return;
    if (await send("/api/settings/profiles", { method: "POST", body: { name, overwrite, ...page() } }, `Profile saved: ${name}`)) { render(name); $("#profName").value = ""; }
  }
  function load() {
    const name = $("#profSelect").value, p = V.profiles[name];
    if (!p) return;
    if (!S.folder) return toast("Open a dataset first: a profile is loaded onto it", true);
    apply(p); $("#profName").value = name;
    toast(`Profile loaded: ${name}`);
  }
  async function del() {
    const name = $("#profSelect").value;
    if (name && confirm(`Delete the profile “${name}”?`)) await send(`/api/settings/profiles?name=${encodeURIComponent(name)}`, { method: "DELETE" }, `Profile deleted: ${name}`);
  }
  async function saveDefaults() {
    if (!confirm("Make the page's current settings the pipeline's defaults?\n\nNew datasets, the Reset buttons, API jobs and the agent will start from them. “Restore stock” undoes it.")) return;
    await send("/api/settings/defaults", { method: "PUT", body: page() }, "These settings are now the defaults");
  }
  async function stock() {
    if (!confirm("Restore the pipeline's stock defaults and put them on the page?\n\nYour saved profiles stay. Save the current settings as a profile first if you want to keep them.")) return;
    if (await send("/api/settings/defaults", { method: "DELETE" }, "Stock defaults restored")) apply({});
  }

  async function init() {
    $("#profSave").onclick = save; $("#profLoad").onclick = load; $("#profDelete").onclick = del;
    $("#profName").onkeydown = e => { if (e.key === "Enter") save(); };
    $("#defSave").onclick = saveDefaults; $("#defStock").onclick = stock;
    render();
    try { take(await api("/api/settings")); } catch (e) { toast(e.message, true); }
  }
  return { init };
})();
