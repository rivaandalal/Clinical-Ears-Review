"""Optional offline English request candidates; never a distress diagnosis.

Uses unrestricted pretrained ASR, not a forced help-only vocabulary. Only the
matched phrase is returned. Full transcripts are ephemeral and never logged.
Negated/quoted requests and low word scores are rejected conservatively. TV,
accents and incidental speech still require real-world validation.
"""
import importlib.util
import hashlib
import json
import math
from pathlib import Path
import re
import numpy as np
from clinical_ears.selection import ROOT

MODEL_DIR = ROOT / '.cache/vosk-model-small-en-us-0.15'
MODEL_SPEC = ROOT / 'models/speech_model.json'
NEGATIONS = {'no', 'not', "don't", 'dont', 'never', 'without', 'cannot', "can't", 'stop'}
MENTIONS = {'word', 'words', 'said', 'says', 'saying', 'say', 'quote', 'called', 'spelled', 'means', 'meaning'}
REQUEST = re.compile(r'\b(?:help(?: me| us)?|(?:call|need|send|get|fetch)(?: me| us)?(?: a| the)? (?:nurse|doctor)|(?:nurse|doctor)(?: please)?)\b')


def directory_hash(directory):
    from clinical_ears.artifacts import sha256_file
    root = Path(directory).resolve()
    digest = hashlib.sha256()
    for path in sorted(root.rglob('*')):
        if path.is_symlink():
            raise ValueError('Speech model may not contain symlinks')
        if path.is_file():
            digest.update(path.relative_to(root).as_posix().encode()+b'\0')
            digest.update(sha256_file(path).encode()+b'\n')
    return digest.hexdigest()


def request_candidates(recognition, minimum_word_score=.80):
    words = recognition.get('result', [])
    if not isinstance(words, list) or not words:
        return []
    tokens = [str(w.get('word', '')).lower() for w in words]
    if len(tokens) > 18 or set(tokens) & (NEGATIONS | MENTIONS):
        return []
    # Repeated standalone calls remain requests. Process each word with its
    # original timestamp; do not broaden ordinary-conversation matching.
    if len(tokens)>1 and len(set(tokens))==1 and tokens[0] in {'help','nurse','doctor'}:
        return [candidate for word in words for candidate in
                request_candidates({'result':[word]}, minimum_word_score)]
    repeated_units = {'help me', 'help us', 'nurse please', 'doctor please', 'call a nurse', 'call a doctor'}
    for width in (2,3):
        if (len(tokens)>width and len(tokens)%width==0 and ' '.join(tokens[:width]) in repeated_units
                and tokens==tokens[:width]*(len(tokens)//width)):
            return [candidate for start in range(0,len(words),width) for candidate in
                    request_candidates({'result':words[start:start+width]},minimum_word_score)]
    text = ' '.join(tokens)
    matches = []
    for match in REQUEST.finditer(text):
        # A bare professional title is a request only when it is the utterance,
        # optionally with 'please'; it is otherwise ordinary conversation.
        phrase = match.group()
        prefix, suffix = text[:match.start()].strip(), text[match.end():].strip()
        if prefix not in {'', 'please', 'can you', 'could you', 'someone', 'somebody',
                          'please someone', 'please somebody', 'i need', 'we need', 'i', 'we'}:
            continue
        if suffix not in {'', 'please', 'now', 'quickly', 'right now', 'please now'}:
            continue
        if phrase.startswith(('nurse', 'doctor')) and text not in {phrase, 'please '+phrase}:
            continue
        first = text[:match.start()].count(' ')
        length = len(phrase.split())
        selected = words[first:first+length]
        try:
            score = min(float(w['conf']) for w in selected)
            start, end = float(selected[0]['start']), float(selected[-1]['end'])
        except (KeyError, ValueError, TypeError, IndexError):
            continue
        if not all(math.isfinite(v) for v in (score, start, end)) or not minimum_word_score <= score <= 1 or not 0 <= start < end:
            continue
        matches.append(dict(label='Assistance_request', phrase=phrase, start_seconds=start,
                            end_seconds=end, score=score, source='vosk_english_request_rule',
                            experimental=True, probability_calibrated=False))
    return matches


def availability(model_dir=MODEL_DIR, specification=MODEL_SPEC):
    if importlib.util.find_spec('vosk') is None:
        return dict(status='unavailable', reason='Install requirements-speech.txt')
    if not Path(model_dir).is_dir() or not Path(specification).is_file():
        return dict(status='unavailable', reason='Run scripts/fetch_speech_model.py')
    spec = json.loads(Path(specification).read_text())
    if directory_hash(model_dir) != spec['directory_sha256']:
        return dict(status='unavailable', reason='Speech model checksum mismatch; fetch again')
    return dict(status='experimental', model=spec['model'], language='English',
                method='Pretrained Vosk plus request phrase rules', transcript_saved=False,
                limitation='Not trained or validated on bedside requests; may miss accents or respond to TV.')


def analyze_requests(path, activity_monitor=False, enabled_guard=True, excluded_intervals=()):
    import soundfile as sf
    from clinical_ears.resources import guard
    from clinical_ears.core import inspect_audio
    from clinical_ears.backends import resample
    ready = availability()
    if ready['status'] == 'unavailable':
        return [], ready
    recognizer = None
    calls = []
    with sf.SoundFile(path) as source:
        if source.channels not in (1, 2) or not 0 < len(source)/source.samplerate <= 300:
            raise ValueError('Speech analysis supports mono/stereo audio up to 300 seconds')
        for offset in range(0, len(source), source.samplerate):
            if enabled_guard:
                guard(activity_monitor)
            raw = source.read(source.samplerate, dtype='float32', always_2d=True)
            interval = (offset/source.samplerate, (offset+len(raw))/source.samplerate)
            checks = [inspect_audio(raw[:, c], source.samplerate) for c in range(raw.shape[1])]
            mono = raw.mean(axis=1)
            downmix = inspect_audio(mono, source.samplerate)
            invalid = any(c and c['status']=='stream_unavailable' for c in checks)
            cancelled = downmix and not all(c and c['reason']=='silence' for c in checks)
            excluded = any(interval[0]<end and interval[1]>start for start,end in excluded_intervals)
            if invalid or cancelled or excluded:
                # Break recognition across corrupt audio; maintain timebase.
                recognizer = None
                continue
            if recognizer is None and all(c and c['reason']=='silence' for c in checks):
                continue
            if recognizer is None:
                from vosk import Model, KaldiRecognizer, SetLogLevel
                SetLogLevel(-1)
                # Loaded lazily; silence and invalid audio do not load ASR.
                if 'model' not in locals():
                    model = Model(str(MODEL_DIR))
                recognizer = KaldiRecognizer(model, 16000)
                recognizer.SetWords(True)
                segment_offset = offset/source.samplerate
            waveform = resample(raw.mean(axis=1), source.samplerate, 16000)
            pcm = (np.clip(waveform, -1, 1)*32767).astype('<i2').tobytes()
            if recognizer.AcceptWaveform(pcm):
                for item in request_candidates(json.loads(recognizer.Result())):
                    item['start_seconds'] += segment_offset
                    item['end_seconds'] += segment_offset
                    calls.append(item)
        if recognizer is not None:
            for item in request_candidates(json.loads(recognizer.FinalResult())):
                item['start_seconds'] += segment_offset
                item['end_seconds'] += segment_offset
                calls.append(item)
    return calls, ready
