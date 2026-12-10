"""Isolated Clinical Ears packet, schema, persistence and HTTP checks. No physical audio."""
import asyncio
import copy
import json
from pathlib import Path
import queue
import tempfile
import threading
import unittest
from unittest.mock import patch
from urllib.request import Request,urlopen
from urllib.error import HTTPError
from http.server import ThreadingHTTPServer
import numpy as np
from clinical_ears.combined import CombinedBackend
from dashboard.device import Monitor,ROOT
from dashboard.device_bundle import device_bundle
from dashboard.device_store import Outbox
from dashboard.monitor_timeline import analyze_packet,compact
from dashboard.monitor_records import normalize_event
from dashboard.monitor_live import handler_class
from test_monitor_cloud import MemoryFirebase

SELECTION=device_bundle(ROOT,{})

def decision(label='Coughing_Audios'):
    experts={}
    for name,policy in SELECTION['policy']['experts'].items():
        scores={key: .12 for key in policy['thresholds']}
        scores['background']=.2
        if label in scores:scores[label]=.85
        experts[name]=dict(status='uncertain',reason='fixture_only',scores=scores)
    return dict(status='target_detected',reason='assigned_expert_accepted',label=label,
                coverage_complete=True,experts=experts,
                detections=[dict(label=label,model_id=SELECTION['routes'][label],score=.85)])

class FakeBackend:
    def __init__(self):
        original=CombinedBackend(ROOT/SELECTION['directory'])
        self.configs=original.configs;self.bundle=original.bundle;self.calls=[]
    def classify(self,raw,sr):
        self.calls.append(np.copy(raw))
        return decision('Coughing_Audios' if len(self.calls)%2 else 'Sneezing_Audios')
    def _early(self,result):
        return dict(result,coverage_complete=False,experts={},detections=[])


def fixture(**changes):
    d=decision();b=FakeBackend();raw=np.sin(np.arange(160000)/50).astype('float32')*.1
    detail=analyze_packet(raw,16000,d,b,lambda:None)
    r=dict(event_id='monitor-fixture',timestamp='2026-10-13T10:00:11.123456+00:00',device_id='TEST-FIXTURE',
           model_id=SELECTION['model_id'],decision_policy_id=SELECTION['policy']['id'],
           bundle_sha256=SELECTION['bundle_sha256'],session_id='fixture-session',segment_id='fixture-segment',
           record_kind='window',host_receive_start='2026-10-13T10:00:00.123456+00:00',
           host_receive_end='2026-10-13T10:00:10.123456+00:00',window_seconds=10,hop_seconds=10,
           segment_offset_start=0,segment_offset_end=10,**{k:v for k,v in d.items() if k!='experts'},
           specialist_results=[dict(model_id=k,**v) for k,v in d['experts'].items()],**detail)
    r.update(changes);return r

class TimelineTests(unittest.TestCase):
    def test_ten_real_nonoverlapping_calls_preserve_all_scores_cutoffs(self):
        raw=np.arange(160000,dtype='float32')/160000;b=FakeBackend();calls=[]
        times=[dict(host_receive_start=f'2026-10-13T10:00:{i:02d}.123456+00:00',host_receive_end=f'2026-10-13T10:00:{i:02d}.999999+00:00') for i in range(10)]
        result=analyze_packet(raw,16000,decision(),b,lambda:calls.append(1),times)
        self.assertEqual(len(b.calls),10)
        np.testing.assert_array_equal(np.concatenate(b.calls),raw)
        self.assertEqual([c['start_seconds'] for c in result['timeline']],list(range(10)))
        self.assertEqual(result['timeline'][4]['host_receive_end'],times[4]['host_receive_end'])
        self.assertEqual(set(result['timeline'][0]['scores']),set(SELECTION['routes']))
        self.assertEqual(len(result['timeline'][0]['background_scores']),3)
        self.assertEqual(result['class_cutoffs']['Sneezing_Audios'],.33355090022087097)
        self.assertEqual(len(calls),11)
    def test_incomplete_packet_and_memory_guard_fail_without_partial_result(self):
        b=FakeBackend()
        with self.assertRaises(ValueError):analyze_packet(np.ones(159999),16000,{},b,lambda:None)
        with self.assertRaisesRegex(RuntimeError,'pressure'):
            analyze_packet(np.arange(160000),16000,{},b,lambda:(_ for _ in ()).throw(RuntimeError('pressure')))
        self.assertEqual(b.calls,[])
    def test_constant_audio_is_unavailable_not_background(self):
        b=FakeBackend();r=analyze_packet(np.zeros(160000),16000,{},b,lambda:None)
        self.assertTrue(all(c['status']=='stream_unavailable' for c in r['timeline']))
        self.assertEqual(b.calls,[])
    def test_final_model_and_threshold_overrides_cannot_be_changed(self):
        for c in [{'class_threshold_override':.5},{'combined_bundle':'models/combined-v1'},{'combined_bundle_sha256':'0'*64}]:
            with self.subTest(c=c),self.assertRaises(ValueError):device_bundle(ROOT,c)
    def test_cloud_roundtrip_retains_cells_empty_scores_and_microseconds(self):
        r=fixture();r['timeline'][3].update(scores={},background_scores={},accepted_labels=[],status='no_target_detected',reason='silence')
        r['timeline'][3]['host_receive_start']='2026-10-13T10:00:03.123456+00:00'
        clean=normalize_event(r);client=MemoryFirebase();key,returned=client.publish_verified(clean)
        self.assertEqual(returned,clean);self.assertEqual(len(returned['timeline']),10)
        self.assertEqual(returned['timeline'][3]['scores'],{})
        self.assertEqual(returned['timeline'][3]['accepted_labels'],[])
        self.assertEqual(returned['timeline'][3]['host_receive_start'],r['timeline'][3]['host_receive_start'])
        client.publish_verified(clean);self.assertEqual(len(client.database),1)
    def test_private_fields_removed_and_malformed_timeline_not_saved(self):
        r=fixture();r['timeline'][0]['patient']='PRIVATE';r['raw_audio']='PRIVATE';r['class_cutoffs']['private']='PRIVATE'
        self.assertNotIn('PRIVATE',json.dumps(normalize_event(r)))
        r['timeline'][2]['start_seconds']=99;self.assertNotIn('timeline',normalize_event(r))
    def test_persistent_history_readback_and_pagination(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'outbox.sqlite3';store=Outbox(path);client=MemoryFirebase()
            for i in range(3):
                e=store.append(fixture(event_id=f'fixture-{i}'));key,returned=client.publish_verified(e);store.verified(e,key,returned)
            store.db.close();store=Outbox(path);recent=store.recent(2)
            self.assertEqual([r['event']['event_id'] for r in recent],['fixture-2','fixture-1'])
            self.assertEqual(store.recent(2,recent[-1]['sequence'])[0]['event']['event_id'],'fixture-0')
            self.assertEqual(recent[0]['source'],'firebase_readback');self.assertEqual(len(recent[0]['event']['timeline']),10)
            self.assertLess(len(json.dumps(recent[0]['event'])),32000);store.db.close()

class WorkerTests(unittest.TestCase):
    def test_whole_packet_and_ten_details_pass_through_one_loaded_worker(self):
        from dashboard.device import worker
        instances=[]
        class Backend(FakeBackend):
            root=ROOT;model_dir=ROOT/SELECTION['directory'];bundle_sha256=SELECTION['bundle_sha256']
            def __init__(self,*args,**kwargs):
                super().__init__();self.loads=0;instances.append(self)
            def load(self):self.loads+=1
        stop=threading.Event()
        class Output(queue.Queue):
            def put(self,value,*args,**kwargs):
                super().put(value,*args,**kwargs)
                if value[0] in {'result','error','resource_error'}:stop.set()
        outgoing=Output();incoming=queue.Queue()
        r=fixture(sample_rate=16000);raw=(np.arange(160000,dtype=np.int16)%100).tobytes()
        incoming.put((r,raw))
        with patch('dashboard.monitor_resources.claim_inference'),patch('dashboard.monitor_resources.guard'),patch('clinical_ears.combined.CombinedBackend',Backend):
            worker(incoming,outgoing,stop,SELECTION['policy'])
        self.assertEqual(outgoing.get(),('ready',SELECTION['policy']['id']))
        kind,result=outgoing.get();self.assertEqual(kind,'result',result)
        self.assertEqual(len(instances),1);self.assertEqual(instances[0].loads,1)
        self.assertEqual([len(x) for x in instances[0].calls],[160000]+[16000]*10)
        self.assertEqual(len(result['timeline']),10);self.assertEqual(result['decision_policy_id'],SELECTION['policy']['id'])
        self.assertEqual(result['observation_coverage'],[{'start_seconds':0,'end_seconds':10}])
        clean=normalize_event(result);_,returned=MemoryFirebase().publish_verified(clean);self.assertEqual(returned,clean)

class CaptureTests(unittest.IsolatedAsyncioTestCase):
    async def test_only_complete_ten_seconds_enqueue_then_distinct_next_packet(self):
        with tempfile.TemporaryDirectory() as d:
            m=Monitor({},MemoryFirebase(),path=d);m.active.set();m.incoming=queue.Queue(4);m.state['session_id']='fixture'
            class Socket:
                count=0
                async def __aenter__(self):return self
                async def __aexit__(self,*args):pass
                async def recv(self):
                    self.count+=1
                    if self.count==500:self.test_before=m.incoming.qsize();self_outer.assertEqual(self.test_before,0)
                    if self.count==501:self_outer.assertEqual(m.incoming.qsize(),1)
                    if self.count==1001:
                        self_outer.assertEqual(m.incoming.qsize(),2);m.active.clear()
                    return np.full(320,self.count%30000,dtype='<i2').tobytes()
            self_outer=self
            try:
                with patch('websockets.connect',return_value=Socket()):
                    m.config['endpoint']='ws://127.0.0.1:9';await asyncio.wait_for(m._capture(),4)
                a,apcm=m.incoming.get();b,bpcm=m.incoming.get()
                self.assertEqual((a['segment_offset_start'],a['segment_offset_end']),(0,10))
                self.assertEqual((b['segment_offset_start'],b['segment_offset_end']),(10,20))
                self.assertEqual(len(apcm),320000);self.assertEqual(len(bpcm),320000)
                self.assertEqual(np.frombuffer(apcm,dtype='<i2')[0],1);self.assertEqual(np.frombuffer(bpcm,dtype='<i2')[0],501)
                self.assertEqual(len(a['_split_receive_times']),10)
            finally:m.active.clear();m.shutdown.set();m.publisher.join(2);m.store.db.close();m.tally.db.close()

class HttpTests(unittest.TestCase):
    def test_api_history_css_origin_and_no_capture_on_get(self):
        with tempfile.TemporaryDirectory() as d:
            m=Monitor({},MemoryFirebase(),path=d);m.store.append(fixture())
            server=ThreadingHTTPServer(('127.0.0.1',0),handler_class(m,'test-token'));t=threading.Thread(target=server.serve_forever,daemon=True);t.start()
            base=f'http://127.0.0.1:{server.server_port}'
            try:
                page=urlopen(base+'/').read().decode();self.assertIn('href="style.css"',page);self.assertNotIn('href="/style.css"',page)
                self.assertIn(b'background',urlopen(base+'/style.css').read())
                state=json.load(urlopen(base+'/api/device'));self.assertFalse(state['status']['running']);self.assertEqual(state['status']['model_id'],SELECTION['model_id'])
                history=json.load(urlopen(base+'/api/history'));self.assertEqual(len(history['records'][0]['event']['timeline']),10)
                with self.assertRaises(HTTPError) as error:urlopen(Request(base+'/api/device',data=b'{"action":"start"}',headers={'Content-Type':'application/json'}))
                self.assertEqual(error.exception.code,403);self.assertIsNone(m.process)
                self.assertEqual(json.load(urlopen(base+'/history.json'))['model']['policy'],SELECTION['policy'])
            finally:server.shutdown();server.server_close();t.join(2);m.shutdown.set();m.publisher.join(2);m.store.db.close();m.tally.db.close()

if __name__=='__main__':unittest.main()
