import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import soundfile as sf
from clinical_ears.analysis import analyze_file
from clinical_ears.core import DecisionConfig


class FakeBackend:
    model_dir = Path('models/fake')
    metadata = {'classes':['Coughing_Audios','background']}
    calls = 0
    def predict(self, audio, sample_rate):
        self.calls += 1
        return np.array([.01,.99]), self.metadata['classes']


class AnalysisTests(unittest.TestCase):
    def run_audio(self, samples):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'sample.wav'
            sf.write(path,samples,16000,subtype='FLOAT')
            backend = FakeBackend()
            args = SimpleNamespace(audio=path,guard_resources=False,no_speech=True)
            with patch('clinical_ears.runtime.settings',return_value=(backend,DecisionConfig())):
                return analyze_file(args), backend

    def test_quiet_never_loads_classifier(self):
        result, backend = self.run_audio(np.zeros(40000,dtype=np.float32))
        self.assertEqual(result['audio_state'],'quiet')
        self.assertEqual(backend.calls,0)
        self.assertEqual(result['summary']['quiet_seconds'],2.5)

    def test_explicit_background_with_partitioned_timeline(self):
        x = (.02*np.sin(np.arange(72000)*.08)).astype(np.float32)
        result, backend = self.run_audio(x)
        self.assertEqual(result['audio_state'],'background')
        self.assertEqual(result['summary']['background_seconds'],4.5)
        self.assertEqual(result['events'],[])
        self.assertEqual(backend.calls,5)
        self.assertEqual(result['windows'][0]['context_end_seconds'],2)

    def test_bad_channel_not_hidden_by_downmix(self):
        x=np.stack([np.ones(16000),-np.ones(16000)],axis=1).astype(np.float32)
        result,backend=self.run_audio(x)
        self.assertEqual(result['audio_state'],'unavailable')
        self.assertEqual(backend.calls,0)

    def test_antiphase_not_reported_as_quiet(self):
        x=(.02*np.sin(np.arange(16000)*.08)).astype(np.float32)
        result,backend=self.run_audio(np.stack([x,-x],axis=1))
        self.assertEqual(result['audio_state'],'uncertain')
        self.assertEqual(backend.calls,0)

    def test_partial_invalid_recording_retains_quality_warning(self):
        x=(.02*np.sin(np.arange(80000)*.08)).astype(np.float32)
        x[:16000]=1.0
        result,_=self.run_audio(x)
        self.assertEqual(result['quality'],'partial_invalid')
        self.assertTrue(result['warnings'])
        self.assertGreaterEqual(result['summary']['unavailable_seconds'],1)

    def test_per_model_short_signal_minimum_preserves_v1(self):
        from clinical_ears.runtime import classify
        x=(.02*np.sin(np.arange(8000)*.08)).astype(np.float32)
        old=FakeBackend()
        self.assertEqual(classify(x,16000,old,DecisionConfig())['reason'],'audio_too_short_for_model')
        new=FakeBackend();new.metadata=dict(new.metadata,minimum_audio_seconds=.25)
        self.assertEqual(classify(x,16000,new,DecisionConfig())['reason'],'trained_background_class')


if __name__ == '__main__': unittest.main()
