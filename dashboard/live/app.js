'use strict';
const SOUNDS = [
 ['Coughing_Audios','Cough','cough'],['Sneezing_Audios','Sneeze','sneeze'],
 ['Throat_Clearing_Audios','Throat clearing','throat'],['Crying_Audios','Crying','cry'],
 ['Screaming_Audios','Screaming','scream'],['Snoring_Audios','Snoring','snore'],
 ['Moaning_Audios','Moaning','moan'],['Gasp_Audios','Gasping','gasp'],['Panting_Audios','Panting','pant']
];
const NAMES = Object.fromEntries(SOUNDS.map(([id,name])=>[id,name]));
const COLORS = Object.fromEntries(SOUNDS.map(([id,,color])=>[id,color]));
const EXPERTS = {'nonverbal-v1':'Core','candidate':'Augmented vocal','vocal-expanded-v1':'Gasp specialist'};
const MODEL = 'combined-augmented-weighted-7-3-v1';
const scoreText = n => typeof n==='number' && Number.isFinite(n) ? n.toFixed(3) : '—';
function viewDecision(event, routes={}) {
 if(event.accepted_labels) return event;
 const experts=Object.fromEntries((event.specialist_results||[]).map(row=>[row.model_id,row]));
 return {...event,accepted_labels:(event.detections||[]).map(row=>row.label),
  scores:Object.fromEntries(Object.entries(routes).flatMap(([label,expert])=>{
   const value=experts[expert]?.scores?.[label];return typeof value==='number'?[[label,value]]:[];
  })), background_scores:Object.fromEntries(Object.entries(experts).flatMap(([id,row])=>typeof row.scores?.background==='number'?[[id,row.scores.background]]:[])),
  background_accepted:Object.entries(experts).filter(([,row])=>row.status==='no_target_detected'&&row.reason!=='silence').map(([id])=>id)};
}
function labelOf(decision) {
 if(decision.accepted_labels?.length) return decision.accepted_labels.map(id=>NAMES[id]||id).join(' + ');
 if(decision.status==='stream_unavailable'||decision.status==='resource_stop') return 'Audio unavailable';
 if(decision.reason==='silence'||decision.display_reason==='quiet_audio') return 'Quiet';
 if(decision.status==='no_target_detected') return 'Background';
 if(decision.record_kind!=='window' && !('start_seconds' in decision)) return decision.reason?.replaceAll('_',' ')||'Device status';
 return 'Uncertain';
}
function colorsOf(decision) {
 if(decision.accepted_labels?.length) return decision.accepted_labels.map(id=>COLORS[id]||'uncertain');
 const label=labelOf(decision);return [label==='Quiet'?'quiet':label==='Background'?'background':label==='Audio unavailable'?'unavailable':'uncertain'];
}
function scoreRows(decision, policy, routes, record={}) {
 const cutoff=record.class_cutoffs||{};
 const rows=SOUNDS.map(([id,name,color])=>({id,name,color,score:decision.scores?.[id],
  cutoff:cutoff[id]??policy.experts?.[routes[id]]?.thresholds?.[id],accepted:decision.accepted_labels?.includes(id)}));
 for(const [id,expert] of Object.entries(policy.experts||{})) rows.push({id:'background:'+id,
  name:'Background · '+(EXPERTS[id]||id),color:'background',score:decision.background_scores?.[id],
  cutoff:record.background_cutoffs?.[id]??expert.thresholds.background,
  accepted:decision.background_accepted?.includes(id),background:true});
 return rows;
}
function activity(event,label) {
 if(!event.timeline?.length) return '—';
 const count=event.timeline.filter(c=>c.accepted_labels?.includes(label)).length;
 if(count) return '~'+count+' s';
 if(event.timeline.some(c=>!c.coverage_complete)) return 'Unavailable';
 return (event.detections||[]).some(d=>d.label===label)?'Not localized':'No accepted blocks';
}
function timeText(stamp,short=false) {
 if(!stamp) return '—';const d=new Date(stamp);if(Number.isNaN(d.valueOf()))return '—';
 return d.toLocaleString(undefined,short?{hour:'2-digit',minute:'2-digit',second:'2-digit',hour12:false}:
 {month:'short',day:'2-digit',hour:'2-digit',minute:'2-digit',second:'2-digit',fractionalSecondDigits:3,hour12:false,timeZoneName:'short'});
}
if(typeof module!=='undefined') module.exports={viewDecision,labelOf,colorsOf,scoreRows,activity,scoreText};
if(typeof document!=='undefined') {
 const $=id=>document.getElementById(id);
 const node=(tag,text,cls)=>{const n=document.createElement(tag);if(text!==undefined)n.textContent=text;if(cls)n.className=cls;return n;};
 let status={}, token='', records=new Map(), selected=null, cell=null, following=true, busy=false, cursor=null;
 function swatches(decision){const n=node('span',undefined,'swatches');for(const c of colorsOf(decision))n.append(node('span',undefined,'swatch '+c));return n;}
 function sorted(){return [...records.values()].sort((a,b)=>b.sequence-a.sequence);}
 function merge(rows){for(const row of rows)records.set(row.event.event_id,row);const all=sorted();for(const row of all.slice(600))records.delete(row.event.event_id);}
 function choose(id,index=null){selected=id;cell=index;following=false;render();}
 function renderScores(event,decision) {
  const body=$('scores');body.replaceChildren();
  for(const item of scoreRows(decision,status.decision_policy||{},status.routes||{},event||{})){
   const tr=node('tr',undefined,item.background?'background-row':'');const name=node('td');const title=node('span',undefined,'sound-name');
   title.append(node('i',undefined,'dot '+item.color),node('span',item.name));name.append(title);
   const score=node('td');score.append(node('span',scoreText(item.score),'score-value'));
   if(typeof item.score==='number'){const meter=node('meter');meter.min=0;meter.max=1;meter.value=item.score;meter.setAttribute('aria-label',item.name+' confidence');score.append(meter);}
   const cut=node('td',typeof item.cutoff==='number'?item.cutoff.toFixed(6):'—','cutoff');if(typeof item.cutoff==='number')cut.title='Exact saved cutoff: '+item.cutoff;
   const decisionText=typeof item.score!=='number'?'Not scored':item.accepted?'Accepted':item.score>=item.cutoff?'Above cutoff · not selected':'Below cutoff';
   tr.append(name,score,cut,node('td',decisionText,item.accepted?'accepted':'muted'));body.append(tr);
  }
 }
 function render(){
  const all=sorted();const windows=all.filter(r=>r.event.record_kind==='window'&&r.event.model_id===MODEL&&r.event.decision_policy_id===status.decision_policy?.id);
  if(following) {selected=windows[0]?.event.event_id||null;cell=null;}
  const row=records.get(selected),event=row?.event;const whole=event?viewDecision(event,status.routes):{};
  const decision=cell===null?whole:event?.timeline?.[cell]||whole;
  $('follow').textContent=following?'Following latest':'Return to latest';$('whole').disabled=!event||cell===null;
  $('sequence').replaceChildren();
  if(!windows.length)$('sequence').append(node('p','Completed 10-second recordings will appear here.','empty'));
  for(const r of [...windows.slice(0,30)].reverse()){
   const d=viewDecision(r.event,status.routes);const button=node('button',undefined,r.event.event_id===selected?'selected':'');
   button.title=timeText(r.event.host_receive_end)+' · '+labelOf(d);button.append(swatches(d),node('b',timeText(r.event.host_receive_end,true)),node('span',labelOf(d)));
   button.addEventListener('click',()=>choose(r.event.event_id));$('sequence').append(button);
  }
  if(following)$('sequence').scrollLeft=$('sequence').scrollWidth;
  $('recording-title').textContent=event?'10-second recording':'Waiting for audio';
  $('recording-time').textContent=event?timeText(event.host_receive_start)+' → '+timeText(event.host_receive_end):'A result appears after all 10 seconds have arrived and processing completes.';
  $('source').textContent=row?(row.publication==='verified'?'Verified Firebase read-back':row.publication==='failed'?'Saved locally · cloud retry':'Saved locally · upload pending'):'No result yet';
  $('result').textContent=event?labelOf(whole):'—';
  $('duration').textContent=event?'Cough '+activity(event,'Coughing_Audios')+' · Sneeze '+activity(event,'Sneezing_Audios'):'—';
  const delay=row?.verified_at&&event?.host_receive_end?(new Date(row.verified_at)-new Date(event.host_receive_end))/1000:null;
  $('latency').textContent=typeof delay==='number'?Math.max(0,delay).toFixed(2)+' s':event?.inference_seconds?event.inference_seconds.toFixed(2)+' s processing · cloud pending':'—';
  $('timeline').replaceChildren();
  if(!event?.timeline?.length)$('timeline').append(node('p',event?'This historical record has no saved one-second detail checks.':'No detail checks yet.','empty'));
  for(const [i,c] of (event?.timeline||[]).entries()){
   const b=node('button',undefined,colorsOf(c)[0]+(cell===i?' selected':''));b.append(node('span',`${i}–${i+1} s`,'range'),swatches(c),node('span',labelOf(c),'cell-label'));
   b.title=labelOf(c)+' · received '+(c.host_receive_start||'unknown')+' → '+(c.host_receive_end||'unknown');
   b.setAttribute('aria-label',`${i} to ${i+1} seconds: ${labelOf(c)}`);b.addEventListener('click',()=>choose(selected,i));$('timeline').append(b);
  }
  $('scores-title').textContent=cell===null?'Scores for the full 10 seconds':`Scores for ${cell}–${cell+1} seconds`;
  renderScores(event,decision);
  $('timestamps').replaceChildren();
  const detail=[['Received start',decision.host_receive_start||event?.host_receive_start],['Received end',decision.host_receive_end||event?.host_receive_end],['Inference completed',event?.timestamp],['Firebase verified',row?.verified_at],['Recording ID',event?.event_id],['Session / segment',event?event.session_id+' / '+event.segment_id:null],['Model',event?.model_id||status.model_id],['Policy checksum',event?.decision_policy_id||status.decision_policy?.id]];
  for(const [name,value]of detail){$('timestamps').append(node('dt',name),node('dd',value||'—'));}
  $('history').replaceChildren();
  for(const r of all.filter(r=>r.event.record_kind==='window')){const e=r.event,d=viewDecision(e,status.routes),tr=node('tr'),stamp=node('td',timeText(e.host_receive_end||e.timestamp));stamp.title=e.host_receive_end||e.timestamp;
   const label=node('td',labelOf(d));const splits=node('td');const strip=node('span',undefined,'mini-sequence');
   for(const c of e.timeline||[]){const dot=node('span',undefined,'dot '+colorsOf(c)[0]);dot.title=`${c.start_seconds}–${c.end_seconds} s: ${labelOf(c)}`;strip.append(dot);}splits.append(strip);
   const pub=node('td',r.publication==='verified'?'Cloud verified':r.publication==='failed'?'Retrying':'Pending','publication '+(r.publication==='verified'?'good':'attention'));
   const action=node('td');if(e.record_kind==='window'&&e.model_id===MODEL&&e.decision_policy_id===status.decision_policy?.id){const b=node('button','View','secondary');b.addEventListener('click',()=>{choose(e.event_id);$('recording-title').scrollIntoView({behavior:'smooth',block:'start'});});action.append(b);}else if(e.record_kind==='window')label.append(node('small',' · Earlier configuration','muted'));
   tr.append(stamp,label,splits,pub,action);$('history').append(tr);
  }
  $('connection-log').replaceChildren();
  for(const r of all.filter(r=>r.event.record_kind!=='window').slice(0,20)){
   const e=r.event;const text=e.reason==='host_receive_gap'?`Audio arrival gap (${e.receive_gap_seconds?.toFixed(2)} s); incomplete clip discarded`:e.reason==='websocket_connected'?'Microphone reconnected':e.reason==='device_disconnected_or_unreachable'?'Microphone disconnected; retrying':e.reason==='segment_ended_before_full_window'?'Connection ended before a full 10-second recording':e.reason?.replaceAll('_',' ');
   $('connection-log').append(node('p',timeText(e.timestamp)+' · '+text));
  }
 }
 function renderStatus(){
  $('start').disabled=busy||status.running||status.stoppable||!status.start_allowed;$('stop').disabled=busy||!status.stoppable;
  const connected=status.device==='capturing';
  $('device-state').textContent=connected?'Connected · receiving':status.running?'Disconnected · retrying':status.device==='resource_stop'?'Memory guard stopped':'Stopped';
  $('device-state').className=connected?'good':'attention';
  $('last-capture').textContent=status.last_capture?'Last audio '+timeText(status.last_capture,true):'No audio received';
  $('inference-state').textContent=status.inference==='waiting_for_audio'?'Ready for next recording':status.inference==='starting'?'Loading finalized model':status.inference?.replaceAll('_',' ')||'Checking…';
  const remainder=(status.receive_offset_seconds||0)%10;
  $('capture-progress').textContent=connected?`${remainder.toFixed(1)} / 10 seconds received · ${status.backlog_windows||0} queued · ${status.gap_count||0} gaps`:status.message||'Waiting for audio';
  $('cloud-state').textContent=status.firebase?.startsWith('connected')?'Connected':status.firebase?.replaceAll('_',' ')||'Checking…';
  $('cloud-state').className=status.firebase?.startsWith('connected')?'good':'attention';
  $('last-cloud').textContent=status.last_verified?'Verified '+timeText(status.last_verified,true):'No verified update in this session';
 }
 async function refresh(){try{const response=await fetch('api/device',{cache:'no-store'});if(!response.ok)throw Error('Dashboard connection unavailable');const data=await response.json();status=data.status;token=data.csrf_token;merge(data.records);renderStatus();render();$('error').hidden=true;}catch(error){$('error').textContent=error.message;$('error').hidden=false;$('device-state').textContent='Dashboard unreachable';$('inference-state').textContent='Status unavailable';$('start').disabled=true;$('stop').disabled=true;}finally{setTimeout(refresh,1500);}}
 async function control(action){busy=true;renderStatus();try{const response=await fetch('api/device',{method:'POST',headers:{'Content-Type':'application/json','X-CE-Token':token},body:JSON.stringify({action})});const data=await response.json();if(!response.ok)throw Error(data.error);status=data.status;}catch(error){$('error').textContent=error.message;$('error').hidden=false;}finally{busy=false;renderStatus();}}
 $('start').addEventListener('click',()=>control('start'));$('stop').addEventListener('click',()=>control('stop'));
 $('whole').addEventListener('click',()=>{cell=null;render();});$('follow').addEventListener('click',()=>{following=true;render();});
 $('older').addEventListener('click',async()=>{try{const all=sorted().filter(r=>r.event.record_kind==='window');cursor=all.at(-1)?.sequence;const response=await fetch('api/history'+(cursor?'?before='+cursor:''));if(!response.ok)throw Error('History could not be loaded');const data=await response.json();merge(data.records);render();$('older').disabled=data.records.length<50;$('older').textContent=data.records.length?'Load earlier records':'All retained records loaded';}catch(error){$('error').textContent=error.message;$('error').hidden=false;}});
 for(const [,name,color]of [...SOUNDS,['background','Background','background'],['quiet','Quiet','quiet'],['uncertain','Uncertain','uncertain'],['unavailable','Unavailable','unavailable']]){const item=node('span');item.append(node('i',undefined,'dot '+color),node('span',name));$('legend').append(item);}
 renderScores(null,{});refresh();
}
