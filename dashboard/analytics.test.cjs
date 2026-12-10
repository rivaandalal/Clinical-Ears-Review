"use strict";
const test = require("node:test");
const assert = require("node:assert/strict");
const {analyze,parseRecordingStart,unionIntervals} = require("./analytics.js");

function window(start,end,status="target_detected",label="Coughing_Audios",extra={}) {
  return {start_seconds:start,end_seconds:end,status,label,score:.9,...extra};
}
function event(start,end,label="Coughing_Audios",extra={}) {
  return {start_seconds:start,end_seconds:end,label,score:.85,experimental:true,source:"acoustic_window_bout",...extra};
}
function recording(extra={}) {
  return {analysis_version:2,duration_seconds:10,windows:[window(0,10)],events:[event(0,10)],episodes:[],...extra};
}
const clock = {recordingStart:"2026-10-11T23:59:55+05:30",timeZone:"Asia/Kolkata"};

test("uses cell intervals, never overlapping classifier context, for duration",() => {
  const result = analyze(recording({windows:[window(0,1,undefined,undefined,{context_start_seconds:0,context_end_seconds:3}),window(1,2,undefined,undefined,{context_start_seconds:0,context_end_seconds:4})],duration_seconds:2,events:[event(0,2)]}));
  assert.equal(result.observedSeconds,2);
  assert.equal(result.sounds[0].activeSeconds,2);
  assert.equal(result.sounds[0].ratePerMinute,30);
  assert.equal(result.sounds[0].coveragePercent,100);
});

test("deduplicates event IDs and support overlaps without treating windows as coughs",() => {
  const result = analyze(recording({windows:[window(0,8),window(2,10),window(0,8)],events:[event(0,5,undefined,{event_id:"a"}),event(0,5,undefined,{event_id:"a"}),event(4,8,undefined,{event_id:"b"})]}));
  assert.equal(result.observedSeconds,10);
  assert.equal(result.regionCount,2);
  assert.equal(result.activeSeconds,8);
  assert.equal(result.sounds[0].activeSeconds,8);
  assert.equal(result.sounds[0].longestSeconds,5);
  assert.equal(result.sounds[0].ratePerMinute,12);
  assert.equal(result.sounds[0].coveragePercent,80);
});

test("backend repeated/sustained definitions survive without frontend thresholds",() => {
  const result = analyze(recording({events:[event(0,1),event(3,4),event(6,10,"Snoring")],episodes:[{label:"Coughing_Audios",kind:"repeated",start_seconds:0,end_seconds:4,event_count:2},{label:"Snoring",kind:"sustained",start_seconds:6,end_seconds:10,event_count:1}]}));
  assert.equal(result.groupCount,2); assert.equal(result.repeatedCount,1); assert.equal(result.sustainedCount,1);
  assert.equal(result.sounds.find(sound=>sound.label === "Coughing_Audios").groupCount,1);
  assert.equal(result.sounds.find(sound=>sound.label === "Snoring").longestSeconds,4);
});

test("acquisition failures are removed from exposure and overlapping states partition",() => {
  const result = analyze(recording({windows:[window(0,10),window(2,4,"stream_unavailable",null),window(4,6,"uncertain",null)],events:[event(0,2),event(6,10)]}));
  assert.equal(result.observedSeconds,8);
  assert.deepEqual(result.states,{unavailable:2,uncertain:2,target_activity:6,background:0,quiet:0});
  assert.equal(result.sounds[0].ratePerMinute,15);
  assert.equal(result.sounds[0].coveragePercent,75);
});

test("unknown coverage never becomes a frequency denominator",() => {
  const result = analyze(recording({windows:[],events:[event(0,2)]}));
  assert.equal(result.observedSeconds,null); assert.equal(result.sounds[0].ratePerMinute,null);
  assert.equal(result.sounds[0].activeSeconds,2);
  assert.equal(result.sounds[0].coveragePercent,null);
});

test("invalid or missing times remain unknown, not zero-length measurements",() => {
  const result = analyze(recording({events:[event(null,2),event(4,3,"Sneezing_Audios"),event(0,Infinity,"Snoring")]}));
  assert.equal(result.invalidRegionCount,3);
  for (const sound of result.sounds) {
    assert.equal(sound.activeSeconds,null); assert.equal(sound.longestSeconds,null); assert.equal(sound.ratePerMinute,null);
  }
  assert.equal(result.regionCount,3);
  assert.ok(result.warnings.some(text=>text.includes("invalid intervals")));
});

test("processing timestamp does not create a recording clock",() => {
  const result = analyze(recording({timestamp:"2026-10-11T23:59:55+05:30"}));
  assert.equal(result.clock.enabled,false);
  assert.ok(result.hourly.every(bin=>bin.observedSeconds === null && bin.activeSeconds === null));
});

test("split capture coverage and region duration across midnight in a half-hour zone",() => {
  const result = analyze(recording(),clock);
  assert.equal(result.clock.enabled,true);
  assert.equal(result.hourly[23].observedSeconds,5);
  assert.equal(result.hourly[0].observedSeconds,5);
  assert.equal(result.hourly[23].activeSeconds,5);
  assert.equal(result.hourly[0].activeSeconds,5);
  assert.equal(result.hourly[23].regionStarts,1);
  assert.equal(result.hourly[0].regionStarts,0);
  assert.deepEqual(result.hourly[0].dates,["2026-10-12"]);
  assert.equal(result.hourly[1].observedSeconds,null);
});

test("quiet sampled hours show measured zero activity but missing hours stay null",() => {
  const result = analyze(recording({windows:[window(0,10,"no_target_detected",null,{reason:"silence"})],events:[]}),clock);
  assert.equal(result.hourly[23].activeSeconds,0);
  assert.equal(result.hourly[23].ratePerMinute,0);
  assert.equal(result.hourly[22].activeSeconds,null);
  assert.equal(result.states.quiet,10);
});

test("legacy records expose window support, not fabricated region counts",() => {
  const result = analyze(window(0,10),clock);
  assert.equal(result.regionCount,null); assert.equal(result.sounds[0].regionCount,null);
  assert.equal(result.sounds[0].activeSeconds,10); assert.equal(result.sounds[0].ratePerMinute,null);
  assert.equal(result.sounds[0].legacy,true);
  assert.equal(result.hourly[23].regionStarts,null);
});

test("separate epochs never collapse coverage or inherit a single capture clock",() => {
  const result = analyze(recording({windows:[window(0,5,undefined,undefined,{stream_epoch:1}),window(0,5,undefined,undefined,{stream_epoch:2})],events:[event(0,2,undefined,{stream_epoch:1}),event(0,2,undefined,{stream_epoch:2})]}),clock);
  assert.equal(result.observedSeconds,10); assert.equal(result.regionCount,2); assert.equal(result.activeSeconds,4);
  assert.equal(result.clock.enabled,false);
});

test("raw scores remain exact and pretrained context never creates detected regions",() => {
  const result = analyze(recording({events:[event(0,2,undefined,{score:.7123})],pretrained_context_scores:{Snoring:.9999}}));
  assert.equal(result.sounds.length,1); assert.equal(result.sounds[0].peakScore,.7123);
  assert.equal(result.sounds[0].meanScore,.7123);
});

test("out-of-coverage regions cannot inflate measured rate",() => {
  const result = analyze(recording({windows:[window(0,2)],events:[event(5,7)]}));
  assert.equal(result.sounds[0].activeSeconds,0); assert.equal(result.sounds[0].reportedActiveSeconds,2); assert.equal(result.sounds[0].coveragePercent,0);
  assert.equal(result.sounds[0].ratePerMinute,null);
});

test("contradictory regions exclude acquisition failure support and disclose missing duration",() => {
  const result = analyze(recording({duration_seconds:3,windows:[window(0,1),window(1,2,"stream_unavailable",null),window(2,3)],events:[event(0,3)]}));
  assert.equal(result.activeSeconds,2); assert.equal(result.sounds[0].activeSeconds,2);
  assert.equal(result.sounds[0].reportedActiveSeconds,3); assert.equal(result.sounds[0].longestSeconds,null);
  assert.equal(result.sounds[0].ratePerMinute,null);
  assert.ok(result.warnings.some(text=>text.includes("beyond usable window coverage")));
});

test("entirely unavailable recording has zero observation, unknown activity",() => {
  const result = analyze(recording({windows:[window(0,10,"stream_unavailable",null)],events:[]}),clock);
  assert.equal(result.observedSeconds,0); assert.equal(result.activeSeconds,null);
  assert.equal(result.coveragePercent,0); assert.equal(result.hourly[23].activeSeconds,null);
});

test("local capture entry respects IANA offsets and rejects invalid/DST ambiguous dates",() => {
  assert.equal(parseRecordingStart("2026-10-11T23:59:55","Asia/Kolkata"),"2026-10-11T18:29:55.000Z");
  assert.equal(parseRecordingStart("2026-10-11T23:59","Asia/Kathmandu"),"2026-10-11T18:14:00.000Z");
  assert.throws(()=>parseRecordingStart("2026-02-30T12:00","UTC"));
  assert.throws(()=>parseRecordingStart("2026-03-08T02:30","America/New_York"),/does not exist/);
  assert.throws(()=>parseRecordingStart("2026-11-01T01:30","America/New_York"),/occurs twice/);
  assert.equal(parseRecordingStart("2026-11-01T01:30-04:00","America/New_York"),"2026-11-01T05:30:00.000Z");
});

test("DST transitions split by real captured exposure instead of invented missing hours",() => {
  const result = analyze(recording(),{recordingStart:"2026-03-08T01:59:55-05:00",timeZone:"America/New_York"});
  assert.equal(result.hourly[1].observedSeconds,5); assert.equal(result.hourly[2].observedSeconds,null); assert.equal(result.hourly[3].observedSeconds,5);
});

test("interval union rejects nonfinite, negative and reversed bounds",() => {
  assert.deepEqual(unionIntervals([[0,2],[1,3],[3,4],[7,8],[-1,0],[5,2],[0,Infinity]]),[[0,4],[7,8]]);
});
