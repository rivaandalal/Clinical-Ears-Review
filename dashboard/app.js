"use strict";
const $ = (id) => document.getElementById(id);
const names = {target_detected: "Sound detected", no_target_detected: "No target detected", uncertain: "Uncertain", stream_unavailable: "Input unavailable", resource_stop: "Resource guard stopped", stream_connected: "Connected", monitoring_stopped: "Stopped", quiet: "Quiet / no sound", background: "Background sound"};
const supportNames = {implemented: "Implemented · research use", trained: "Trained · review evaluation", available_from_selected_model: "Available in selected model", pending_evidence: "Evidence pending", experimental: "Experimental", pretrained_experimental: "Pretrained · experimental", unsupported: "Not supported", not_supported: "Not supported", unavailable: "Not available", not_in_selected_model: "Not in selected model"};
const state = {config: null, data: {local: [], firebase: []}, busy: false, selected: null, clocks: new Map(), fileUrl: null, fileDuration: null};
const pretty = (value) => String(value ?? "").replace(/_Audios$/, "").replaceAll("_", " ");
const seconds = (value) => { if (!Number.isFinite(value)) return "—"; if (value < 60) return `${value.toFixed(1)} s`; const rounded = Math.round(value); return `${Math.floor(rounded / 60)}m ${rounded % 60}s`; };
const score = (value) => Number.isFinite(value) ? value.toFixed(3) : "—";
const when = (record) => new Date(record.timestamp).toLocaleString([], {month: "short", day: "numeric", hour: "2-digit", minute: "2-digit", second: "2-digit"});
const interval = (item) => `${seconds(item.start_seconds)}–${seconds(item.end_seconds)}`;
function element(tag, text, className) { const node = document.createElement(tag); if (text !== undefined) node.textContent = text; if (className) node.className = className; return node; }
function error(message) { $("global-error").textContent = message; $("global-error").hidden = !message; }
async function api(path, options = {}) { const response = await fetch(path, options); const result = await response.json(); if (!response.ok) throw new Error(result.error || "The request failed."); return result; }
function decision(record) {
  if (["quiet", "silence"].includes(record.audio_state) || (record.status === "no_target_detected" && /silence|quiet/.test(record.reason || ""))) return "quiet";
  if (record.audio_state === "background" || (record.status === "no_target_detected" && /background/.test(record.reason || ""))) return "background";
  return record.status;
}
function recordings() { return [...state.data.local, ...state.data.firebase].filter((item, index, all) => all.findIndex(other => other.event_id === item.event_id) === index); }
function regions(record) { return Array.isArray(record.events) ? record.events : []; }
function repeated(record) { return (record.episodes || []).filter(item => ["repeated", "sustained"].includes(item.kind)); }
function metrics(record) { const analysis = resultAnalysis(record); return {duration: seconds(record.duration_seconds), regions: analysis.regionCount ?? "—", repeated: Array.isArray(record.episodes) ? analysis.repeatedCount + analysis.sustainedCount : "—", types: Array.isArray(record.events) ? analysis.sounds.filter(sound => sound.regionCount > 0).length : "—"}; }
function badge(text, kind) { return element("span", text, `badge ${/^[a-z_]+$/.test(kind || "") ? kind : "experimental"}`); }
function renderCapabilities(items, context) {
  $("coverage-context").textContent = context || "Coverage for the model configured for analysis.";
  $("capability-grid").replaceChildren();
  (items || []).forEach(item => { const card = element("article", undefined, "capability"); card.append(element("h3", pretty(item.label)), badge(supportNames[item.status] || pretty(item.status), item.status), element("p", item.method || ""), element("small", item.limitation || "")); $("capability-grid").append(card); });
}
function renderTimeline(record) {
  const box = $("timeline"); box.replaceChildren();
  const windows = record.windows || (Number.isFinite(record.start_seconds) ? [record] : []);
  const events = regions(record);
  const duration = record.duration_seconds || Math.max(0, ...[...windows, ...events].map(item => item.end_seconds || 0));
  if (!duration || (!windows.length && !events.some(item => Number.isFinite(item.start_seconds)))) { box.append(element("p", "This saved result has no time-resolved analysis.", "muted")); box.setAttribute("aria-label", "Timeline unavailable for this result"); return; }
  const labels = [...new Set(events.map(item => item.label || "Sound"))].slice(0, 20);
  const rows = ["Audio state", ...labels];
  const width = 780, offset = 135, plotWidth = width - offset - 14, height = rows.length * 31 + 34;
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg"); svg.setAttribute("viewBox", `0 0 ${width} ${height}`); svg.setAttribute("aria-hidden", "true");
  function draw(tag, attributes, text) { const node = document.createElementNS(svg.namespaceURI, tag); Object.entries(attributes).forEach(([key, value]) => node.setAttribute(key, String(value))); if (text !== undefined) node.textContent = text; svg.append(node); return node; }
  for (let n = 0; n <= 4; n++) { const x = offset + plotWidth * n / 4; draw("line", {x1: x, y1: 4, x2: x, y2: height - 24, class: "grid"}); draw("text", {x, y: height - 6, "text-anchor": n === 4 ? "end" : "start"}, seconds(duration * n / 4)); }
  rows.forEach((label, index) => draw("text", {x: 2, y: index * 31 + 19}, pretty(label).slice(0, 23)));
  function region(item, row, kind) {
    if (!Number.isFinite(item.start_seconds) || !Number.isFinite(item.end_seconds) || item.start_seconds < 0 || item.end_seconds <= item.start_seconds || item.end_seconds > duration + .0011) return;
    const start = Math.max(0, Math.min(duration, item.start_seconds)), end = Math.max(start, Math.min(duration, item.end_seconds));
    const rect = draw("rect", {x: offset + plotWidth * start / duration, y: row * 31 + 5, width: Math.max(2, plotWidth * (end - start) / duration), height: 20, class: kind});
    const title = document.createElementNS(svg.namespaceURI, "title"); title.textContent = `${pretty(item.label || item.reason || kind)} · ${interval(item)} · raw score ${score(item.score)}`; rect.append(title);
  }
  windows.forEach(item => { const kind = decision(item); region(item, 0, kind === "target_detected" ? "target" : ["stream_unavailable", "resource_stop"].includes(kind) ? "unavailable" : ["background", "quiet"].includes(kind) ? kind : "uncertain"); });
  events.forEach(item => { const index = labels.indexOf(item.label || "Sound"); if (index >= 0) region(item, index + 1, item.experimental ? "experimental" : "target"); });
  box.append(svg); box.setAttribute("aria-label", `${seconds(duration)} recording with ${events.length} detected sound regions. Exact timings are available in episodes and window evidence below.`);
}
function renderObserved(record) {
  const box = $("observed-sounds"); box.replaceChildren(); const groups = new Map();
  regions(record).forEach(item => { const label = item.label || "Unlabeled"; const group = groups.get(label) || {count: 0, peak: null, experimental: false, source: new Set()}; group.count++; const raw = item.score ?? item.peak_score; if (Number.isFinite(raw)) group.peak = Math.max(group.peak ?? raw, raw); group.experimental ||= !!item.experimental; if (item.source) group.source.add(item.source); groups.set(label, group); });
  if (!groups.size) box.append(element("p", !Array.isArray(record.events) && record.label ? `Legacy window result: ${pretty(record.label)} · raw score ${score(record.score)}. Region and episode counts are unavailable.` : "No target sound region detected in this result.", "muted"));
  groups.forEach((group, label) => { const row = element("div", undefined, "sound-row"), info = element("div"); info.append(element("strong", pretty(label)), element("small", `${group.count} region${group.count === 1 ? "" : "s"}${group.experimental ? " · experimental" : ""}${group.source.size ? ` · ${[...group.source].join(", ")}` : ""}`)); row.append(info, element("span", score(group.peak), "sound-score")); box.append(row); });
  const background = record.background_events || [];
  if (background.length) { box.append(element("h3", "Background detail")); background.slice(0, 20).forEach(item => { const row = element("div", undefined, "sound-row"); row.append(element("span", pretty(item.label)), element("small", `${interval(item)} · ${score(item.score)}`)); box.append(row); }); }
}
function renderEpisodes(record) {
  const box = $("episode-list"); box.replaceChildren();
  if (!(record.episodes || []).length) box.append(element("p", "No episode groups available. A short clip may contain only one region.", "muted"));
  (record.episodes || []).forEach(item => { const row = element("div", undefined, "episode"), info = element("div"); info.append(element("strong", pretty(item.label)), element("small", `${interval(item)} · ${item.event_count ?? "—"} region(s) · active ${seconds(item.active_seconds)} · span ${seconds(item.duration_seconds)}`)); row.append(info, badge(pretty(item.kind), item.kind === "isolated" ? "quiet" : "experimental")); box.append(row); });
}
function renderContext(record) {
  const box = $("pretrained-context"), entries = Object.entries(record.pretrained_context_scores || {}).sort((a,b) => b[1]-a[1]);
  box.replaceChildren(); box.hidden = !entries.length; if (!entries.length) return;
  const card = element("section", undefined, "context-card"); card.append(element("h3", "Pretrained sound context · experimental"), element("p", "Original YAMNet outputs with no detection thresholds. These scores do not create sound events or episode counts.", "muted"));
  const list = element("div", undefined, "context-scores"); entries.forEach(([label,value]) => { const row = element("div", undefined, "sound-row"); row.append(element("span", pretty(label)), element("span", score(value), "sound-score")); list.append(row); });
  card.append(list, element("p", "Each value is a maximum over analyzed frames. Independent, uncalibrated sigmoid outputs do not sum to 1; a large score is not a confirmed finding.", "footnote")); box.append(card);
}
function renderHelp(record) {
  const box = $("help-results"); box.replaceChildren(); box.hidden = !record.help_detection && !(record.help_calls || []).length;
  if (box.hidden) return;
  const card = element("div", undefined, "help-card"); card.append(element("h3", "Calls for assistance · experimental"));
  if (record.help_detection) { card.append(element("p", `${pretty(record.help_detection.status)}${record.help_detection.reason ? ` · ${pretty(record.help_detection.reason)}` : ""}`)); if (record.help_detection.limitation) card.append(element("p", record.help_detection.limitation)); }
  const list = element("ul"); (record.help_calls || []).forEach(item => list.append(element("li", `${item.phrase || pretty(item.label)} · ${interval(item)}`))); card.append(list, element("small", "Only matched assistance phrases are retained. A phrase may be television or background speech; verify its context.")); box.append(card);
}
function renderEvidence(record) {
  $("window-body").replaceChildren();
  (record.windows || [record]).forEach(item => { const row = element("tr"); row.append(element("td", Number.isFinite(item.start_seconds) ? interval(item) : "Whole result"), element("td", names[decision(item)] || pretty(decision(item))), element("td", pretty(item.label || item.reason)), element("td", score(item.score))); const raw = element("td"); Object.entries(item.scores || {}).sort((a,b) => b[1]-a[1]).forEach(([label,value]) => raw.append(element("small", `${pretty(label)} ${score(value)}`))); row.append(raw); $("window-body").append(row); });
  $("record-scores").replaceChildren(); const scores = element("div", undefined, "scores"); Object.entries(record.scores || {}).sort((a,b) => b[1]-a[1]).forEach(([label,value]) => scores.append(element("span", `${pretty(label)} ${score(value)}`, "score-pill"))); $("record-scores").append(scores, element("small", "Raw scores are not calibrated probabilities. Window decisions can overlap; episode grouping merges related regions."));
}
function showResult(record) {
  const changed = state.selected?.event_id !== record.event_id; state.selected = record; if (changed) loadClock(record); $("review-empty").hidden = true; $("recording-review").hidden = false; $("export-result").disabled = false;
  const kind = decision(record), values = metrics(record);
  $("review-device").textContent = record.device_id; $("review-title").textContent = record.label ? pretty(record.label) : names[kind] || pretty(record.reason); $("review-meta").textContent = `Result created ${when(record)} · ${record.model_id}`;
  $("review-state").className = `badge ${kind}`; $("review-state").textContent = names[kind] || pretty(kind);
  $("stat-duration").textContent = values.duration; $("stat-events").textContent = values.regions; $("stat-episodes").textContent = values.repeated; $("stat-types").textContent = values.types;
  $("state-breakdown").replaceChildren(); [["Quiet", "quiet_seconds", "quiet"], ["Background", "background_seconds", "background"], ["Uncertain", "uncertain_seconds", "uncertain"], ["Target activity", "target_activity_seconds", "target"], ["Unavailable", "unavailable_seconds", "unavailable"]].forEach(([name,key,kind]) => { if (Number.isFinite(record.summary?.[key])) { const item = element("span"); item.append(element("i", undefined, `swatch ${kind}`), element("span", `${name}: ${seconds(record.summary[key])}`)); $("state-breakdown").append(item); } });
  const warnings = [...(record.warnings || [])]; if (record.quality === "partial_invalid" && !warnings.length) warnings.push("This recording contains unavailable audio. Accepted regions are retained, but invalid gaps do not establish observation coverage."); $("review-warnings").hidden = !warnings.length; $("review-warnings").textContent = warnings.join(" ");
  $("timeline-note").textContent = record.temporal ? `Experimental timing: ${seconds(record.temporal.resolution_seconds)} cells with up to ${seconds(record.temporal.context_seconds)} context. Repeated groups use gaps ≤ ${seconds(record.temporal.repeat_gap_seconds)}; a single region ≥ ${seconds(record.temporal.sustained_seconds)} is sustained. ${record.temporal.count_unit || "Acoustic regions"}. ${record.temporal.limitation || "Not clinically validated."}` : "This earlier result has no V2 temporal definitions. Region and episode counts are unavailable unless included in the saved analysis.";
  updateRecordingChoice(); renderTopSounds(record); renderPatterns(record); renderTimeline(record); renderObserved(record); renderEpisodes(record); renderContext(record); renderHelp(record); renderEvidence(record);
  if (record.capabilities?.length) renderCapabilities(record.capabilities, `Coverage saved with this result · ${record.model_id}`); else renderCapabilities(state.config?.capabilities, "This earlier result has no capability matrix; showing the server’s default model coverage.");
  $("save-controls").replaceChildren();
  if (state.config?.firebase.writes_enabled && state.data.local.some(item => item.event_id === record.event_id)) {
    const save = element("button", "Save this result to Firebase", "secondary"); save.type = "button";
    save.addEventListener("click", async () => { save.disabled = true; try { await api("/api/publish", {method: "POST", headers: {"Content-Type": "application/json", "X-CE-Token": state.config.csrf_token}, body: JSON.stringify({event_id: record.event_id})}); save.textContent = "Saved to Firebase"; await refresh(); } catch (e) { error(e.message); save.disabled = false; } }); $("save-controls").append(save);
  }
}
// The report's monitor layout uses saved device recordings, without inventing patients.
function updateRecordingChoice() {
  const records = recordings();
  if (state.selected && !records.some(record => record.event_id === state.selected.event_id)) records.unshift(state.selected);
  $("recording-choice").replaceChildren(new Option(records.length ? "Select a recording" : "No saved recordings", ""));
  records.forEach(record => $("recording-choice").append(new Option(`${record.device_id} · ${when(record)} · ${pretty(record.label || names[decision(record)] || record.status)}`, record.event_id)));
  $("recording-choice").value = state.selected?.event_id || "";
  $("recording-choice").disabled = !records.length;
}
function renderTopSounds(record) {
  const analysis = resultAnalysis(record);
  const ranked = analysis.sounds.filter(sound => Number.isFinite(sound.regionCount) && sound.regionCount > 0).sort((a,b) => b.regionCount - a.regionCount || a.label.localeCompare(b.label)).slice(0,3);
  $("top-sounds").replaceChildren();
  for (let rank = 0; rank < 3; rank++) {
    const sound = ranked[rank], card = element("div", undefined, "top-sound");
    card.append(element("span", `#${rank + 1}`, "rank"), element("strong", sound ? String(sound.regionCount) : "—"), element("span", sound ? pretty(sound.label) : analysis.regionCount === null ? "Region counts unavailable" : !analysis.observedSeconds ? "No usable audio to rank" : ranked.length ? "No additional sound detected" : "No accepted sound detected"), element("small", sound ? `${seconds(sound.activeSeconds)} active · ${formatRate(sound.ratePerMinute)} regions/min` : ""));
    $("top-sounds").append(card);
  }
}
$("recording-choice").addEventListener("change", () => {
  const record = recordings().find(record => record.event_id === $("recording-choice").value);
  if (record) showResult(record); else $("recording-choice").value = state.selected?.event_id || "";
});
function updateDevices() { const selected = $("device-filter").value; $("device-filter").replaceChildren(new Option("All devices", "all")); [...new Set((state.data[$("source-filter").value] || []).map(item => item.device_id))].sort().forEach(value => $("device-filter").append(new Option(value,value))); if ([...$("device-filter").options].some(option => option.value === selected)) $("device-filter").value = selected; }
function renderHistory() {
  const source = $("source-filter").value, filter = $("state-filter").value, device = $("device-filter").value;
  let records = (state.data[source] || []).filter(record => (filter === "all" || decision(record) === filter) && (device === "all" || record.device_id === device));
  const visibleCounts = {target: 0, quiet: 0, uncertain: 0, error: 0};
  records.forEach(record => {
    const kind = decision(record);
    if (kind === "target_detected") visibleCounts.target++;
    else if (["no_target_detected", "quiet", "background"].includes(kind)) visibleCounts.quiet++;
    else if (kind === "uncertain") visibleCounts.uncertain++;
    else if (["stream_unavailable", "resource_stop"].includes(kind)) visibleCounts.error++;
  });
  Object.entries(visibleCounts).forEach(([key,value]) => { $("count-" + key).textContent = value; });
  $("event-summary").textContent = `${records.length} visible ${source === "local" ? "local" : "Firebase"} result${records.length === 1 ? "" : "s"} · ${source === "firebase" ? "latest 200 keys at most" : "latest 500 results within a 4 MB store"}`;
  $("events-empty").hidden = !!records.length; $("events-table").hidden = !records.length; $("events-body").replaceChildren();
  $("events-empty").querySelector("p").textContent = source === "local" ? "Analyze a recording or adjust the filters." : "Check the connection above or adjust the filters. Empty databases contain no events.";
  records.forEach(record => { const row = element("tr"), status = element("td"), review = element("td"), open = element("button", "Open →", "secondary"); status.append(badge(names[decision(record)] || pretty(decision(record)), decision(record))); open.type = "button"; open.addEventListener("click", () => { showResult(record); $("recording-review").scrollIntoView({behavior: "smooth", block: "start"}); }); review.append(open); row.append(element("td", when(record)), element("td", record.device_id), status, element("td", pretty(record.label || record.reason)), element("td", score(record.score)), review); $("events-body").append(row); });
}
function updateComparison() {
  const options = recordings().filter(record => Number.isFinite(record.duration_seconds));
  ["compare-a", "compare-b"].forEach((id,index) => { const prior = $(id).value; $(id).replaceChildren(new Option("Select a recording", "")); options.forEach(record => $(id).append(new Option(`${record.device_id} · ${when(record)}`, record.event_id))); if (options.some(record => record.event_id === prior)) $(id).value = prior; else if (options[index]) $(id).value = options[index].event_id; }); renderComparison();
}
function renderComparison() {
  const a = recordings().find(record => record.event_id === $("compare-a").value), b = recordings().find(record => record.event_id === $("compare-b").value), box = $("comparison"); box.replaceChildren();
  if (!a || !b || a.event_id === b.event_id) { box.textContent = "Select two different saved analyses to compare their observed activity."; return; }
  const left = resultAnalysis(a), right = resultAnalysis(b);
  const wrap = element("div", undefined, "table-scroll"), table = element("table", undefined, "compare-table"), head = element("thead"), heading = element("tr"), body = element("tbody");
  ["Measure", "First recording", "Second recording"].forEach(value => { const cell = element("th", value); cell.scope = "col"; heading.append(cell); }); head.append(heading);
  [["Model", a.model_id, b.model_id], ["Decision", names[decision(a)] || pretty(decision(a)), names[decision(b)] || pretty(decision(b))], ["Recorded duration", seconds(a.duration_seconds), seconds(b.duration_seconds)], ["Observed duration", seconds(left.observedSeconds), seconds(right.observedSeconds)], ["Unavailable audio", seconds(left.unavailableSeconds), seconds(right.unavailableSeconds)], ["Detected regions", left.regionCount ?? "—", right.regionCount ?? "—"], ["Active time", seconds(left.activeSeconds), seconds(right.activeSeconds)], ["Repeated / sustained groups", `${left.repeatedCount} / ${left.sustainedCount}`, `${right.repeatedCount} / ${right.sustainedCount}`]].forEach(values => { const row = element("tr"); values.forEach((value,index) => { const cell = element(index ? "td" : "th", value); if (!index) cell.scope = "row"; row.append(cell); }); body.append(row); });
  table.append(head,body); wrap.append(table); box.append(wrap);
  const labels = [...new Set([...left.sounds,...right.sounds].map(sound => sound.label))];
  if (labels.length) {
    const details = element("div", undefined, "table-scroll"), bySound = element("table", undefined, "compare-table"), soundHead = element("thead"), row = element("tr"), soundBody = element("tbody");
    ["Sound", "First · regions/min", "Second · regions/min", "Rate change"].forEach(value => { const cell = element("th",value); cell.scope="col"; row.append(cell); }); soundHead.append(row);
    labels.forEach(label => { const one = left.sounds.find(sound => sound.label === label), two = right.sounds.find(sound => sound.label === label), row = element("tr"); const comparable = a.model_id === b.model_id && Number.isFinite(one?.ratePerMinute) && Number.isFinite(two?.ratePerMinute); const delta = comparable ? two.ratePerMinute - one.ratePerMinute : null; [pretty(label), formatRate(one?.ratePerMinute), formatRate(two?.ratePerMinute), delta === null ? "—" : `${delta > 0 ? "+" : ""}${delta.toFixed(2)}`].forEach(value => row.append(element("td",value))); soundBody.append(row); });
    bySound.append(soundHead,soundBody); details.append(bySound); box.append(details);
  }
  box.append(element("p", "Rates use each recording’s valid observed duration. A dash means no comparable measurement was reported. Rate changes require the same model and remain descriptive; different microphones, recording conditions and missed sounds affect comparison. These are not severity or accuracy scores.", "footnote"));
}
async function refresh() {
  $("refresh").disabled = true;
  try { state.data = await api("/api/events"); const connection = state.data.connection; $("connection-dot").className = `dot ${connection.state}`; $("connection").textContent = connection.state === "connected" ? `Firebase ${connection.mode === "emulator" ? "emulator " : ""}connected` : connection.state === "disabled" ? "Local mode · Firebase not configured" : "Firebase connection unavailable"; $("updated").textContent = `Updated ${new Date(state.data.updated_at).toLocaleTimeString()}`; error(connection.message || state.data.stream_log?.message || ""); if (connection.skipped_invalid_events) error(`${connection.skipped_invalid_events} malformed Firebase event(s) were skipped.`); updateDevices(); renderHistory(); updateComparison(); updateRecordingChoice(); if (!state.selected && recordings().length) showResult(recordings()[0]); }
  catch (e) { error(e.message); $("connection").textContent = "Dashboard unavailable"; $("connection-dot").className = "dot error"; }
  finally { $("refresh").disabled = false; }
}
$("source-filter").addEventListener("change", () => { updateDevices(); renderHistory(); }); ["state-filter", "device-filter"].forEach(id => $(id).addEventListener("change", renderHistory)); ["compare-a", "compare-b"].forEach(id => $(id).addEventListener("change", renderComparison)); $("refresh").addEventListener("click", refresh);
$("audio-file").addEventListener("change", () => {
  const file = $("audio-file").files[0]; $("file-name").textContent = file?.name || "Include gaps to study repeated events";
  $("recording-player").pause(); if (state.fileUrl) URL.revokeObjectURL(state.fileUrl); state.fileUrl = null; state.fileDuration = null;
  $("audio-preview").hidden = !file; $("audio-duration").textContent = "Reading recording length…";
  if (file) { state.fileUrl = URL.createObjectURL(file); $("recording-player").src = state.fileUrl; }
  else { $("recording-player").removeAttribute("src"); $("recording-player").load(); }
});
$("recording-player").addEventListener("loadedmetadata", () => { const duration = $("recording-player").duration; state.fileDuration = Number.isFinite(duration) ? duration : null; $("audio-duration").textContent = `Recording length: ${seconds(state.fileDuration)}${duration > (state.config?.max_duration_seconds || 300) ? " · exceeds the 5-minute analysis limit; choose a shorter segment." : " · local preview, no automatic playback."}`; });
$("recording-player").addEventListener("error", () => { state.fileDuration = null; $("audio-duration").textContent = "Browser preview unavailable. The server will validate the WAV when submitted."; });
$("export-result").addEventListener("click", () => { if (!state.selected) return; const url = URL.createObjectURL(new Blob([JSON.stringify(state.selected, null, 2)], {type: "application/json"})); const link = element("a"); link.href = url; link.download = `clinical-ears-${String(state.selected.event_id).replace(/[^a-zA-Z0-9_-]/g, "").slice(0,64)}.json`; link.click(); setTimeout(() => URL.revokeObjectURL(url), 1000); });
$("predict-form").addEventListener("submit", async (event) => {
  event.preventDefault(); if (state.busy || !state.config) return; const file = $("audio-file").files[0]; if (!file) return;
  if (file.size > state.config.max_upload_bytes || !file.name.toLowerCase().endsWith(".wav")) return error("Choose a WAV file smaller than 50 MiB.");
  if (state.fileDuration > state.config.max_duration_seconds) return error("Choose a recording no longer than five minutes.");
  state.busy = true; $("predict-button").disabled = true; $("audio-file").disabled = true; $("model-choice").disabled = true;
  const started = performance.now(); $("run-progress").hidden = false;
  const updateElapsed = () => { $("run-elapsed").textContent = `Elapsed ${seconds((performance.now() - started) / 1000)}${state.fileDuration ? ` · ${seconds(state.fileDuration)} audio` : ""}`; };
  updateElapsed(); const ticker = setInterval(updateElapsed, 1000); error(""); $("prediction-status").textContent = "Analyzing locally… longer recordings take longer. Memory is released when this analysis finishes.";
  try { const result = await api("/api/predict", {method: "POST", headers: {"Content-Type": "application/octet-stream", "X-CE-Token": state.config.csrf_token, "X-Device-ID": $("device").value, ...($("model-choice").value ? {"X-CE-Model": $("model-choice").value} : {})}, body: file}); $("prediction-status").textContent = `Analysis saved in ${seconds((performance.now() - started) / 1000)}. The server’s temporary WAV has been removed.`; await refresh(); $("source-filter").value = "local"; $("state-filter").value = "all"; updateDevices(); $("device-filter").value = "all"; renderHistory(); if (result.events?.length) { showResult(result.events[0]); $("recording-choice").scrollIntoView({behavior: "smooth", block: "start"}); } }
  catch (e) { error(e.message); $("prediction-status").textContent = "The recording could not be analyzed."; }
  finally { clearInterval(ticker); $("run-progress").hidden = true; state.busy = false; $("predict-button").disabled = false; $("audio-file").disabled = false; $("model-choice").disabled = false; }
});
(async () => { try { state.config = await api("/api/status"); initializeModelChoice(); $("speech-status").textContent = `Assistance phrases: ${pretty(state.config.speech?.status || "unavailable")}${state.config.speech?.reason ? ` · ${state.config.speech.reason}` : " · English, experimental"}`; renderModelChoice(); await refresh(); setInterval(() => { if (!document.hidden && !state.busy) refresh(); }, 30000); } catch (e) { error(e.message); } })();

// View-only capture metadata never changes saved model decisions or cloud data.
const formatRate = value => Number.isFinite(value) ? value.toFixed(2) : "—";
const formatPercent = value => Number.isFinite(value) ? `${value.toFixed(1)}%` : "—";
function resultAnalysis(record) { return ClinicalEarsAnalytics.analyze(record, state.clocks.get(record.event_id) || {}); }
function loadClock(record) {
  const value = state.clocks.get(record.event_id);
  $("recording-start").value = value?.localValue || "";
  $("recording-zone").value = value?.timeZone || "Asia/Kolkata";
  $("clock-status").classList.remove("clock-error");
  $("sound-filter").value = "all";
}
function selectedSound(analysis) { return analysis.sounds.find(sound => sound.label === $("sound-filter").value); }
function renderPatterns(record) {
  const analysis = resultAnalysis(record), prior = $("sound-filter").value;
  $("sound-filter").replaceChildren(new Option("All detected sounds", "all"));
  analysis.sounds.forEach(sound => $("sound-filter").append(new Option(pretty(sound.label), sound.label)));
  if (analysis.sounds.some(sound => sound.label === prior)) $("sound-filter").value = prior;
  const selected = selectedSound(analysis), data = selected || analysis;
  const count = data.regionCount, active = data.activeSeconds;
  const rates = selected ? selected.ratePerMinute : analysis.regionCount === 0 && analysis.observedSeconds > 0 ? 0 : analysis.sounds.length && analysis.sounds.every(sound => Number.isFinite(sound.ratePerMinute)) ? analysis.sounds.reduce((total, sound) => total + sound.ratePerMinute, 0) : null;
  const longest = selected ? selected.longestSeconds : analysis.sounds.length && analysis.sounds.every(sound => Number.isFinite(sound.longestSeconds)) ? Math.max(...analysis.sounds.map(sound => sound.longestSeconds)) : null;
  $("metric-count").textContent = count ?? "—"; $("metric-rate").textContent = formatRate(rates);
  $("metric-active").textContent = seconds(active); $("metric-longest").textContent = seconds(longest);
  const percent = analysis.observedSeconds > 0 && Number.isFinite(active) ? active / analysis.observedSeconds * 100 : null;
  $("metric-share").textContent = percent !== null ? `${formatPercent(percent)} of observed time` : "Observation coverage unavailable";
  $("coverage-note").textContent = `Observed ${seconds(analysis.observedSeconds)}${analysis.durationSeconds ? ` / ${seconds(analysis.durationSeconds)} recorded` : ""} · unavailable ${seconds(analysis.unavailableSeconds)}. Rates exclude missing and invalid audio.`;
  const label = selected ? pretty(selected.label) : "All detected sounds";
  const repeated = data.repeatedCount, sustained = data.sustainedCount;
  let insight = analysis.regionCount === null ? "This earlier result contains window decisions only. Individual regions, repeat counts and region frequency cannot be recovered from it." : count === 0 ? "No accepted acoustic regions in this sample. This does not prove the sound was absent: quiet, uncertain and missed activity remain distinct." : `${label}: ${count} acoustic region${count === 1 ? "" : "s"}, with ${seconds(active)} of active support. ${selected && !selected.groupCount ? "No episode groups were reported for this sound." : `${repeated} repeated group${repeated === 1 ? "" : "s"} and ${sustained} sustained group${sustained === 1 ? "" : "s"} reported by the backend.`}`;
  $("pattern-insight").textContent = [insight, ...analysis.warnings].join(" ");
  $("sound-metrics-body").replaceChildren();
  if (!analysis.sounds.length) { const row = element("tr"), cell = element("td", "No accepted sound regions to measure. See quiet/background states and uncertainty above."); cell.colSpan = 6; row.append(cell); $("sound-metrics-body").append(row); }
  analysis.sounds.forEach(sound => {
    const row = element("tr", undefined, selected?.label === sound.label ? "is-selected" : ""), title = element("td");
    title.append(element("strong", pretty(sound.label)), element("small", sound.legacy ? "Legacy window support" : "Experimental acoustic timing"));
    row.append(title, element("td", sound.regionCount ?? "—"), element("td", formatRate(sound.ratePerMinute)), element("td", seconds(sound.activeSeconds)), element("td", seconds(sound.longestSeconds)), element("td", sound.groupCount ? `${sound.repeatedCount} / ${sound.sustainedCount}` : "Not reported")); $("sound-metrics-body").append(row);
  });
  renderHours(analysis);
}
function inFocus(hour) { const start = Number($("focus-start").value), end = Number($("focus-end").value); return start === end || (start < end ? hour >= start && hour < end : hour >= start || hour < end); }
function renderHours(analysis) {
  const selected = selectedSound(analysis), clock = analysis.clock;
  $("clock-status").textContent = clock.enabled ? `${clock.timeZone} · supplied recording start ${state.clocks.get(state.selected.event_id)?.localValue || ""}. Applies only to this result in this tab; export metrics to retain it.` : clock.reason;
  $("hour-chart").replaceChildren(); $("hour-body").replaceChildren();
  let focusObserved = 0, focusActive = 0, focusStarts = 0, focusCountsKnown = true;
  for (const bin of analysis.hourly) {
    const observed = bin.observedSeconds, values = selected ? bin.bySound[selected.label] : bin;
    const active = values?.activeSeconds, starts = values?.regionStarts, rate = values?.ratePerMinute;
    const known = Number.isFinite(observed) && observed > 0;
    const ratio = known && Number.isFinite(active) ? Math.min(100, Math.max(0, active / observed * 100)) : null;
    const focus = inFocus(bin.hour), column = element("div", undefined, `hour-column${focus ? " focus-hour" : ""}${known ? "" : " unobserved"}`);
    column.title = `${bin.label} ${clock.timeZone}: ${known ? `${seconds(active)} active / ${seconds(observed)} observed; ${starts ?? "unknown"} region starts` : "Not observed"}`;
    column.append(element("span", known ? `${Math.round(ratio || 0)}%` : "—", "hour-value"));
    const track = element("div", undefined, "hour-track");
    if (ratio !== null) {
      const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg"), bar = document.createElementNS(svg.namespaceURI, "rect");
      svg.setAttribute("viewBox", "0 0 10 100"); svg.setAttribute("preserveAspectRatio", "none"); svg.setAttribute("aria-hidden", "true");
      bar.setAttribute("x", "0"); bar.setAttribute("y", String(100-ratio)); bar.setAttribute("width", "10"); bar.setAttribute("height", String(ratio)); svg.append(bar); track.append(svg);
    }
    column.append(track, element("span", String(bin.hour).padStart(2, "0"), "hour-label")); $("hour-chart").append(column);
    if (known) {
      const row = element("tr"); [bin.label, seconds(observed), seconds(active), starts ?? "—", formatRate(rate)].forEach(value => row.append(element("td", value))); $("hour-body").append(row);
      if (focus) { focusObserved += observed; focusActive += active || 0; focusStarts += starts || 0; focusCountsKnown &&= Number.isFinite(starts); }
    }
  }
  if (!clock.enabled || !analysis.hourly.some(bin => bin.observedSeconds > 0)) { const row = element("tr"), cell = element("td", "No timed observation coverage available for an hour-of-day summary."); cell.colSpan = 5; row.append(cell); $("hour-body").append(row); }
  $("hour-chart").setAttribute("aria-label", `Hourly active share for ${selected ? pretty(selected.label) : "all sounds"}. ${clock.enabled ? "Unobserved hours are marked with a dash. Exact values are in the hourly table." : "Recording start time required."}`);
  const focusLabel = `${$("focus-start").selectedOptions[0].text}–${$("focus-end").selectedOptions[0].text}`;
  $("hour-insight").textContent = !clock.enabled ? "Add a recording time to distinguish night from day. No hours have been assumed." : focusObserved > 0 ? `Within ${focusLabel}: ${seconds(focusObserved)} observed, ${seconds(focusActive)} active (${formatPercent(focusActive / focusObserved * 100)})${focusCountsKnown ? `, ${focusStarts} region start${focusStarts === 1 ? "" : "s"}` : ""}. ${selected ? pretty(selected.label) : "All detected sounds"} · a descriptive sample, not a full-period total.` : `No valid audio was observed within ${focusLabel}. This means no coverage, not zero sound activity.`;
}
function downloadJSON(value, filename) {
  const url = URL.createObjectURL(new Blob([JSON.stringify(value, null, 2)], {type: "application/json"}));
  const link = element("a"); link.href = url; link.download = filename; link.click(); setTimeout(() => URL.revokeObjectURL(url), 1000);
}
$("sound-filter").addEventListener("change", () => { if (state.selected) renderPatterns(state.selected); });
$("clock-form").addEventListener("submit", event => {
  event.preventDefault(); if (!state.selected) return;
  try {
    const localValue = $("recording-start").value, timeZone = $("recording-zone").value.trim();
    const recordingStart = ClinicalEarsAnalytics.parseRecordingStart(localValue, timeZone);
    state.clocks.set(state.selected.event_id, {recordingStart, timeZone, localValue, provenance: "user_supplied_capture_time"});
    $("clock-status").classList.remove("clock-error"); renderPatterns(state.selected);
  } catch (error) { $("clock-status").textContent = error.message; $("clock-status").classList.add("clock-error"); }
});
$("clear-clock").addEventListener("click", () => { if (!state.selected) return; state.clocks.delete(state.selected.event_id); loadClock(state.selected); renderPatterns(state.selected); });
["focus-start", "focus-end"].forEach((id, index) => { for (let hour = 0; hour < 24; hour++) $(id).append(new Option(`${String(hour).padStart(2, "0")}:00`, String(hour))); $(id).value = index === 0 ? "22" : "6"; $(id).addEventListener("change", () => { if (state.selected) renderPatterns(state.selected); }); });
const supportedZones = typeof Intl.supportedValuesOf === "function" ? Intl.supportedValuesOf("timeZone") : ["Asia/Kolkata", "Europe/London", "America/New_York"];
[...new Set(["UTC", "Asia/Kolkata", Intl.DateTimeFormat().resolvedOptions().timeZone, ...supportedZones])].forEach(zone => $("time-zones").append(new Option(zone, zone)));
$("export-metrics").addEventListener("click", () => {
  if (!state.selected) return; const record = state.selected;
  const summary = resultAnalysis(record);
  downloadJSON({schema: "clinical-ears-descriptive-analytics-v1", event_id: record.event_id, model_id: record.model_id, count_unit: summary.countMode, capture_context: state.clocks.get(record.event_id) || null, focus_hours: {start: Number($("focus-start").value), end: Number($("focus-end").value)}, selected_sound: $("sound-filter").value, analytics: summary, limitations: "Acoustic region estimates, not individual physiological events, medical severity or a full-night total. Processing timestamps are not capture times."}, `clinical-ears-metrics-${String(record.event_id).replace(/[^a-zA-Z0-9_-]/g, "").slice(0,64)}.json`);
});

function initializeModelChoice() {
  const choices = (state.config.available_models || []).filter(model => model && typeof model.id === "string" && model.id.length <= 64);
  $("model-choice-controls").hidden = !choices.length; $("model-choice").replaceChildren();
  choices.forEach(model => { const option = new Option(model.label || model.id, model.id); option.disabled = model.available === false; $("model-choice").append(option); });
  if (choices.some(model => model.id === state.config.default_model && model.available !== false)) $("model-choice").value = state.config.default_model;
  else if (choices.some(model => model.id === "stable" && model.available !== false)) $("model-choice").value = "stable";
  renderModelChoice();
}
function renderModelChoice() {
  if (!state.config) return;
  const selected = (state.config.available_models || []).find(model => model.id === $("model-choice").value);
  const model = selected || state.config.model;
  $("model-id").textContent = model.available === false ? "Model bundle missing" : selected ? (selected.model_id || selected.label || selected.id) : model.id;
  $("model-classes").textContent = Array.isArray(model.classes) ? model.classes.map(pretty).join(" · ") : "Sound coverage will be reported with the selected model’s result.";
  $("model-choice-note").textContent = selected?.description || "";
  if (!state.selected) renderCapabilities(selected?.capabilities || state.config.capabilities, selected?.capabilities ? `Coverage for the next analysis · ${selected.label || selected.id}` : "Coverage for the server’s default model. Experimental model coverage is reported with its result.");
}
$("model-choice").addEventListener("change", renderModelChoice);
