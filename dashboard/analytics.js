/* Pure analysis of the dashboard's saved-result contract. No model thresholds.
 * Counts below are backend acoustic regions, never individual physiological
 * coughs/sneezes. A result timestamp is processing time, not capture time.
 *
 * analyze(result, {recordingStart: ISO-with-offset, timeZone: IANA-zone})
 * returns durationSeconds, observedSeconds (union of usable timed windows),
 * states, regions, episodes, sounds, and 24 hourly bins. Unobserved bins and
 * unknown rates use null. Sound durations union reported region intervals;
 * coveragePercent uses their intersection with usable observation coverage.
 * Where windows exist, activity is intersected with usable observation coverage.
 * reportedActiveSeconds retains raw region support for auditing contradictions.
 * Backend episode kinds are retained; the frontend does not create thresholds.
 */
(function (root, factory) {
  const api = factory();
  if (typeof module === "object" && module.exports) module.exports = api;
  if (root) root.ClinicalEarsAnalytics = api;
})(typeof globalThis === "object" ? globalThis : this, function () {
  "use strict";
  const LIMIT = 10000, EPSILON = 1e-7;
  const STATE_ORDER = ["unavailable", "uncertain", "target_activity", "background", "quiet"];
  const finite = value => typeof value === "number" && Number.isFinite(value);
  const validScore = value => finite(value) && value >= 0 && value <= 1;
  const object = value => value && typeof value === "object" && !Array.isArray(value);
  const sum = intervals => intervals.reduce((total, pair) => total + pair[1] - pair[0], 0);
  const total = groups => [...groups.values()].reduce((n, values) => n + sum(unionIntervals(values)), 0);
  const add = (groups, key, interval) => {
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push(interval);
  };

  function unionIntervals(intervals) {
    const sorted = intervals.filter(pair => Array.isArray(pair) && pair.length === 2 && finite(pair[0]) && finite(pair[1]) && pair[0] >= 0 && pair[1] > pair[0]).map(pair => pair.slice()).sort((a,b) => a[0]-b[0] || a[1]-b[1]);
    const merged = [];
    for (const pair of sorted) {
      const last = merged[merged.length-1];
      if (last && pair[0] <= last[1] + EPSILON) last[1] = Math.max(last[1], pair[1]);
      else merged.push(pair);
    }
    return merged;
  }

  function intersectIntervals(a, b) {
    a = unionIntervals(a); b = unionIntervals(b);
    const result = []; let i = 0, j = 0;
    while (i < a.length && j < b.length) {
      const start = Math.max(a[i][0], b[j][0]), end = Math.min(a[i][1], b[j][1]);
      if (end > start) result.push([start,end]);
      if (a[i][1] < b[j][1]) i++; else j++;
    }
    return result;
  }

  function interval(row, duration) {
    const start = row.start_seconds, end = row.end_seconds;
    if (!finite(start) || !finite(end) || start < 0 || end <= start || end > 1000000) return null;
    // Never quietly accept a duration outside the explicitly recorded file.
    if (duration !== null && (start >= duration || end > duration + .0011)) return null;
    return [start, duration === null ? end : Math.min(end,duration)];
  }

  function stateOf(row) {
    if (["stream_unavailable", "resource_stop", "error"].includes(row.status) || row.audio_state === "unavailable") return "unavailable";
    if (row.status === "uncertain" || row.audio_state === "uncertain") return "uncertain";
    if (row.status === "target_detected") return row.label ? "target_activity" : "uncertain";
    if (row.status === "no_target_detected") {
      if (["quiet", "silence"].includes(row.audio_state) || /silence|quiet/.test(row.reason || "")) return "quiet";
      return "background";
    }
    return null;
  }

  function identity(row) {
    if (row.event_id || row.id) return JSON.stringify(["id",row.event_id || row.id,row.session_id,row.stream_epoch,row.device_id]);
    return JSON.stringify([row.start_seconds, row.end_seconds, row.label, row.status, row.reason, row.kind, row.source, row.stream_epoch, row.session_id]);
  }

  function uniqueRows(rows) {
    const seen = new Set(), result = [];
    for (const row of (Array.isArray(rows) ? rows : []).slice(0,LIMIT)) {
      if (!object(row)) continue;
      const key = identity(row);
      if (!seen.has(key)) { seen.add(key); result.push(row); }
    }
    return result;
  }

  function segment(row, record) {
    return JSON.stringify([row.session_id ?? record.session_id ?? "", row.stream_epoch ?? record.stream_epoch ?? "", row.device_id ?? record.device_id ?? ""]);
  }

  // Conservative precedence gives each sample exactly one state even when
  // imported legacy windows overlap. Unavailable input never supplies coverage.
  function partitionWindows(windows, record, duration) {
    const points = new Map(), invalid = [], unsupported = [];
    for (const row of windows) {
      const span = interval(row,duration), state = stateOf(row);
      if (!span) { invalid.push(row); continue; }
      if (!state) { unsupported.push(row); continue; }
      const key = segment(row,record);
      if (!points.has(key)) points.set(key, []);
      points.get(key).push([span[0],state,1], [span[1],state,-1]);
    }
    const coverage = new Map(), states = Object.fromEntries(STATE_ORDER.map(state => [state,0]));
    for (const [key, changes] of points) {
      changes.sort((a,b) => a[0]-b[0]);
      const counts = Object.fromEntries(STATE_ORDER.map(state => [state,0]));
      let previous = changes[0][0], index = 0;
      while (index < changes.length) {
        const now = changes[index][0], state = STATE_ORDER.find(name => counts[name] > 0);
        if (now > previous && state) {
          states[state] += now-previous;
          if (state !== "unavailable") add(coverage,key,[previous,now]);
        }
        while (index < changes.length && changes[index][0] === now) {
          counts[changes[index][1]] += changes[index][2]; index++;
        }
        previous = now;
      }
    }
    for (const [key, values] of coverage) coverage.set(key,unionIntervals(values));
    return {coverage, states, invalid, unsupported, segmentCount: points.size};
  }

  function formatter(timeZone) {
    return new Intl.DateTimeFormat("en-CA", {timeZone, year:"numeric", month:"2-digit", day:"2-digit", hour:"2-digit", minute:"2-digit", second:"2-digit", hourCycle:"h23"});
  }

  function partsAt(date, format) {
    return Object.fromEntries(format.formatToParts(date).filter(part => part.type !== "literal").map(part => [part.type,part.value]));
  }

  /** Convert datetime-local to a precise ISO instant. Reject DST gaps/overlaps. */
  function parseRecordingStart(value, timeZone = "UTC") {
    if (typeof value !== "string" || !value.trim()) throw new Error("Enter the recording start time.");
    const format = formatter(timeZone); // also validates the IANA zone
    if (/T.*(?:Z|[+-]\d{2}:?\d{2})$/i.test(value)) {
      const date = new Date(value);
      if (!Number.isFinite(date.getTime())) throw new Error("Recording start time is invalid.");
      return date.toISOString();
    }
    const match = /^(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2})(?::(\d{2}))?$/.exec(value);
    if (!match) throw new Error("Use a complete date and recording start time.");
    const desired = match.slice(1).map(Number); desired[5] ||= 0;
    const wall = Date.UTC(desired[0],desired[1]-1,desired[2],desired[3],desired[4],desired[5]);
    const offsets = new Set();
    // Sampling both sides finds both UTC offsets around a DST transition.
    for (const delta of [-172800000,-86400000,0,86400000,172800000]) {
      const instant = wall + delta, p = partsAt(instant,format);
      offsets.add(Date.UTC(+p.year,+p.month-1,+p.day,+p.hour,+p.minute,+p.second)-instant);
    }
    const matches = [];
    for (const offset of offsets) {
      const candidate = wall-offset, p = partsAt(candidate,format);
      if ([+p.year,+p.month,+p.day,+p.hour,+p.minute,+p.second].every((value,index) => value === desired[index])) matches.push(candidate);
    }
    if (matches.length !== 1) throw new Error(matches.length ? "This local time occurs twice because clocks change. Enter an ISO time with an explicit UTC offset." : "This local time does not exist or is invalid. Check the date, time, and time zone.");
    return new Date(matches[0]).toISOString();
  }

  function analyze(record, options = {}) {
    if (!object(record)) throw new TypeError("Analysis requires one saved result object.");
    const warnings = [], duration = finite(record.duration_seconds) && record.duration_seconds > 0 ? record.duration_seconds : null;
    const windowSource = Array.isArray(record.windows) ? record.windows : (record.analysis_version ? [] : [record]);
    const windows = uniqueRows(windowSource), hasRegions = Array.isArray(record.events);
    const regions = uniqueRows(record.events).filter(row => typeof row.label === "string" && row.label && (!row.status || row.status === "target_detected"));
    const episodes = uniqueRows(record.episodes).filter(row => typeof row.label === "string" && row.label);
    const evidence = partitionWindows(windows,record,duration), observed = total(evidence.coverage);
    const coverageKnown = evidence.segmentCount > 0;
    const recognizedWindows = windows.filter(row => stateOf(row) === "target_activity");
    const active = new Map(), soundMap = new Map(); let invalidRegionCount = 0;
    function soundFor(label) {
      if (!soundMap.has(label)) soundMap.set(label,{label,regionCount:hasRegions ? 0 : null,boutCount:hasRegions ? 0 : null,groupCount:0,repeatedCount:0,sustainedCount:0,windowCount:0,activeSeconds:null,longestSeconds:null,longestRegionSeconds:null,ratePerMinute:null,coveragePercent:null,percentCoverage:null,peakScore:null,meanScore:null,experimental:false,legacy:!hasRegions,source:[], _intervals:new Map(),_scores:[],_invalid:0});
      return soundMap.get(label);
    }
    for (const row of regions) {
      const sound = soundFor(row.label), span = interval(row,duration), key = segment(row,record);
      sound.regionCount++; sound.boutCount++; sound.experimental ||= !!row.experimental;
      if (row.source && !sound.source.includes(row.source)) sound.source.push(row.source);
      const raw = validScore(row.score) ? row.score : validScore(row.peak_score) ? row.peak_score : null;
      if (raw !== null) sound._scores.push(raw);
      if (!span) { sound._invalid++; invalidRegionCount++; continue; }
      add(sound._intervals,key,span); add(active,key,span);
      sound.longestSeconds = Math.max(sound.longestSeconds ?? 0,span[1]-span[0]);
    }
    for (const row of recognizedWindows) {
      const sound = soundFor(row.label); sound.windowCount++;
      if (!hasRegions) {
        const span = interval(row,duration);
        if (span) { add(sound._intervals,segment(row,record),span); add(active,segment(row,record),span); }
        if (validScore(row.score)) sound._scores.push(row.score);
      }
    }
    for (const row of episodes) {
      const sound = soundFor(row.label); sound.groupCount++;
      if (row.kind === "repeated") sound.repeatedCount++;
      if (row.kind === "sustained") sound.sustainedCount++;
    }
    let inconsistentSpans = false;
    for (const sound of soundMap.values()) {
      sound.reportedActiveSeconds = sound._intervals.size ? total(sound._intervals) : null;
      let covered = 0;
      for (const [key, spans] of sound._intervals) covered += sum(intersectIntervals(spans,evidence.coverage.get(key) || []));
      sound.observedActiveSeconds = coverageKnown ? covered : null;
      sound.activeSeconds = coverageKnown ? (observed > 0 && sound.reportedActiveSeconds !== null ? covered : null) : sound.reportedActiveSeconds;
      if (observed > 0 && sound.reportedActiveSeconds !== null) sound.coveragePercent = sound.percentCoverage = covered / observed * 100;
      const fullyCovered = sound.reportedActiveSeconds !== null && Math.abs(covered-sound.reportedActiveSeconds) < EPSILON && !sound._invalid;
      if (coverageKnown && sound.reportedActiveSeconds !== null && !fullyCovered) { sound.longestSeconds = null; inconsistentSpans = true; }
      sound.longestRegionSeconds = sound.longestSeconds;
      if (hasRegions && observed > 0 && fullyCovered) sound.ratePerMinute = sound.regionCount / (observed/60);
      if (sound._scores.length) {
        sound.peakScore = Math.max(...sound._scores);
        sound.meanScore = sound._scores.reduce((a,b) => a+b,0)/sound._scores.length;
      }
    }
    const hourly = Array.from({length:24},(_,hour) => ({hour,key:`hour-${hour}`,label:`${String(hour).padStart(2,"0")}:00`,dates:[],observedSeconds:null,activeSeconds:null,regionStarts:null,ratePerMinute:null,bySound:Object.create(null)}));
    const timeZone = options.timeZone || "UTC", clock = {enabled:false,reason:"Set the actual recording start time to inspect hours of day.",timeZone};
    const explicitStart = options.recordingStart || record.recording_start;
    let startMs = null, format = null;
    if (explicitStart) {
      try { startMs = Date.parse(parseRecordingStart(explicitStart,timeZone)); format = formatter(timeZone); clock.enabled = true; clock.reason = "Hours use the supplied capture start; saved processing timestamps are ignored."; }
      catch (error) { clock.reason = error.message; }
    }
    if (clock.enabled && evidence.segmentCount > 1) { clock.enabled = false; clock.reason = "Multiple stream epochs or sessions need separate recording start times."; }
    // Split at every absolute minute to preserve local hour boundaries in IANA
    // zones with 30/45-minute offsets and DST. Work is bounded by row/time limits.
    function split(spans, apply) {
      for (const [start,end] of unionIntervals(spans)) {
        let cursor = startMs+start*1000, stop = startMs+end*1000;
        while (cursor < stop) {
          const boundary = Math.min(stop,(Math.floor(cursor/60000)+1)*60000), parts = partsAt(cursor,format), bin = hourly[+parts.hour];
          const date = `${parts.year}-${parts.month}-${parts.day}`;
          if (!bin.dates.includes(date)) bin.dates.push(date);
          apply(bin,(boundary-cursor)/1000); cursor = boundary;
        }
      }
    }
    if (clock.enabled) {
      for (const spans of evidence.coverage.values()) split(spans,(bin,seconds) => { bin.observedSeconds = (bin.observedSeconds ?? 0)+seconds; });
      for (const bin of hourly) if (bin.observedSeconds !== null) { bin.activeSeconds = 0; bin.regionStarts = hasRegions ? 0 : null; }
      for (const [key, spans] of active) split(intersectIntervals(spans,evidence.coverage.get(key) || []),(bin,seconds) => { bin.activeSeconds += seconds; });
      for (const sound of soundMap.values()) {
        for (const bin of hourly) if (bin.observedSeconds !== null) bin.bySound[sound.label] = {activeSeconds:0,regionStarts:hasRegions ? 0 : null,ratePerMinute:null};
        for (const [key,spans] of sound._intervals) split(intersectIntervals(spans,evidence.coverage.get(key) || []),(bin,seconds) => { bin.bySound[sound.label].activeSeconds += seconds; });
      }
      for (const row of regions) {
        const span = interval(row,duration), covered = evidence.coverage.get(segment(row,record)) || [];
        if (!span || !covered.some(([a,b]) => span[0] >= a && span[0] < b)) continue;
        const bin = hourly[+partsAt(startMs+span[0]*1000,format).hour];
        bin.regionStarts++; bin.bySound[row.label].regionStarts++;
      }
      for (const bin of hourly) if (bin.observedSeconds > 0 && hasRegions) {
        bin.ratePerMinute = bin.regionStarts/(bin.observedSeconds/60);
        for (const sound of Object.values(bin.bySound)) sound.ratePerMinute = sound.regionStarts/(bin.observedSeconds/60);
      }
    }
    if (!hasRegions) warnings.push("Legacy window results: durations show window support; region counts and individual sound counts are unavailable.");
    if (!coverageKnown) warnings.push("No usable timed windows establish monitoring coverage; frequency rates are unavailable.");
    if (inconsistentSpans) warnings.push("Some reported regions extend beyond usable window coverage. Activity uses only observed support; their rates and longest durations are unavailable.");
    if (invalidRegionCount || evidence.invalid.length) warnings.push(`${invalidRegionCount + evidence.invalid.length} item(s) have missing or invalid intervals; no zero-length timing was invented.`);
    if (evidence.unsupported.length) warnings.push("Unknown window states do not establish observation coverage.");
    if (Math.max(windowSource.length,(record.events || []).length,(record.episodes || []).length) > LIMIT) warnings.push(`Analysis is bounded to ${LIMIT} items per collection.`);
    const sounds = [...soundMap.values()].sort((a,b) => (b.regionCount ?? b.windowCount)-(a.regionCount ?? a.windowCount) || a.label.localeCompare(b.label));
    for (const sound of sounds) { delete sound._intervals; delete sound._scores; delete sound._invalid; }
    let observedActivity = 0;
    for (const [key,spans] of active) observedActivity += sum(intersectIntervals(spans,evidence.coverage.get(key) || []));
    return {durationSeconds:duration,observedSeconds:coverageKnown ? observed : null,coverageKnown,coveragePercent:duration && evidence.segmentCount <= 1 && coverageKnown ? observed/duration*100 : null,unavailableSeconds:evidence.states.unavailable,states:evidence.states,activeSeconds:coverageKnown ? (observed > 0 ? observedActivity : null) : active.size ? total(active) : null,reportedActiveSeconds:active.size ? total(active) : null,regionCount:hasRegions ? regions.length : null,groupCount:episodes.length,repeatedCount:episodes.filter(row => row.kind === "repeated").length,sustainedCount:episodes.filter(row => row.kind === "sustained").length,recognizedWindowCount:recognizedWindows.length,invalidRegionCount,hasTimedRegions:regions.some(row => interval(row,duration)),countMode:hasRegions ? "Acoustic regions; not individual physiological sounds" : "Legacy window support only; region count unavailable",sounds,regions,episodes,hourly,clock,warnings};
  }

  return {analyze,parseRecordingStart,unionIntervals,intersectIntervals,stateOf};
});
