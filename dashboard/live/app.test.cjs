const test=require('node:test');const assert=require('node:assert/strict');
const {viewDecision,labelOf,scoreRows,colorsOf,activity,scoreText}=require('./app.js');
test('all routed scores and separate background cutoffs stay distinct',()=>{
 const routes={Coughing_Audios:'core',Sneezing_Audios:'vocal'};
 const p={experts:{core:{thresholds:{Coughing_Audios:.380135715007782,background:.3}},vocal:{thresholds:{Sneezing_Audios:.33355090022087097,background:.4}}}};
 const d=viewDecision({status:'target_detected',detections:[{label:'Coughing_Audios'}],specialist_results:[{model_id:'core',scores:{Coughing_Audios:.9,background:.1}},{model_id:'vocal',scores:{Sneezing_Audios:.2,background:.7}}]},routes);
 const rows=scoreRows(d,p,routes);assert.equal(rows.length,11);assert.equal(rows[0].score,.9);assert.equal(rows[0].cutoff,.380135715007782);assert.equal(rows[1].accepted,false);assert.equal(rows[10].score,.7);assert.equal(rows[10].cutoff,.4);
});
test('quiet missing audio and uncertain remain separate; no invented zero scores',()=>{
 assert.equal(labelOf({status:'no_target_detected',reason:'silence'}),'Quiet');
 assert.equal(labelOf({status:'stream_unavailable'}),'Audio unavailable');
 assert.equal(labelOf({status:'uncertain',record_kind:'window'}),'Uncertain');assert.equal(scoreText(undefined),'—');
});
test('simultaneous detections and coarse activity are retained',()=>{
 const e={accepted_labels:['Coughing_Audios','Sneezing_Audios']};assert.equal(labelOf(e),'Cough + Sneeze');assert.deepEqual(colorsOf(e),['cough','sneeze']);
 assert.equal(activity({timeline:[{accepted_labels:['Coughing_Audios'],coverage_complete:true},{accepted_labels:[],coverage_complete:true}]},'Coughing_Audios'),'~1 s');
});
test('each background specialist displays its own accepted decision',()=>{
 const d=viewDecision({specialist_results:[{model_id:'core',status:'no_target_detected',reason:'trained_background_class',scores:{background:.8}}]},{});
 const rows=scoreRows(d,{experts:{core:{thresholds:{background:.3}}}},{});
 assert.equal(rows.at(-1).accepted,true);
});
