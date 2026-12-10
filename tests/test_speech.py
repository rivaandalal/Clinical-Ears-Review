import unittest
from clinical_ears.speech import request_candidates


def recognition(text, score=.95):
    return {'result':[{'word': word, 'conf':score, 'start':i*.2, 'end':i*.2+.18}
                      for i, word in enumerate(text.split())]}


class SpeechRuleTests(unittest.TestCase):
    def test_requests_and_word_offsets(self):
        for text in ('help', 'help me', 'please help me', 'can you help me please',
                     'please call a nurse', 'i need a doctor', 'nurse please'):
            self.assertEqual(len(request_candidates(recognition(text))),1,text)
        match = request_candidates(recognition('please call a nurse'))[0]
        self.assertEqual(match['phrase'], 'call a nurse')
        self.assertEqual(match['start_seconds'], .2)

    def test_negation_and_conversational_mentions(self):
        for text in ('i do not need a doctor', 'the doctor said hello', 'i can help you',
                     'say help me', 'the word nurse', 'we spoke about a doctor', 'helpful people'):
            self.assertEqual(request_candidates(recognition(text)), [], text)

    def test_uncertain_words_and_invalid_scores_rejected(self):
        for score in (.7, float('nan'), 1.1):
            self.assertEqual(request_candidates(recognition('help',score)), [])

    def test_no_full_transcript_is_returned(self):
        result = request_candidates(recognition('please help me now'))[0]
        self.assertNotIn('text', result)
        self.assertNotIn('transcript', result)
        self.assertEqual(result['phrase'], 'help me')

    def test_repeated_standalone_calls_keep_original_offsets(self):
        for text in ('help help help', 'nurse nurse', 'doctor doctor'):
            matches=request_candidates(recognition(text))
            self.assertEqual(len(matches),len(text.split()))
            self.assertEqual(matches[-1]['start_seconds'],(len(text.split())-1)*.2)
        self.assertEqual(len(request_candidates(recognition('help me help me'))),2)

    def test_invalid_and_excluded_audio_do_not_load_asr(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        import numpy as np
        import soundfile as sf
        from clinical_ears.speech import analyze_requests
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'audio.wav'
            for samples,excluded in [(np.ones(16000),()),(.02*np.sin(np.arange(16000)*.08),((0,1),))]:
                sf.write(path,samples,16000,subtype='FLOAT')
                with patch('clinical_ears.speech.availability',return_value={'status':'experimental'}),patch.dict('sys.modules',{'vosk':None}):
                    calls,_=analyze_requests(path,enabled_guard=False,excluded_intervals=excluded)
                    self.assertEqual(calls,[])


if __name__ == '__main__': unittest.main()
