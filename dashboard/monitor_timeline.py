"""One-second detail checks after a complete ten-second packet is received.

The native ten-second decision is unchanged. Detail checks are separate model
calls with identical weights/policies, not interpolated scores or event counts.
"""
import numpy as np


def compact(decision, routes):
    experts = decision.get('experts', {})
    return dict(status=decision['status'], reason=decision['reason'],
                scores={label: experts.get(expert, {}).get('scores', {})[label]
                        for label, expert in routes.items()
                        if label in experts.get(expert, {}).get('scores', {})},
                background_scores={name: item['scores']['background'] for name, item in experts.items()
                                   if 'background' in item.get('scores', {})},
                background_accepted=[name for name, item in experts.items()
                                     if item.get('status') == 'no_target_detected' and item.get('reason') != 'silence'],
                accepted_labels=[d['label'] for d in decision.get('detections', [])],
                coverage_complete=decision.get('coverage_complete', False))


def analyze_packet(raw, sample_rate, primary, backend, guard, receive_times=()):
    if raw.ndim != 1 or sample_rate != 16000 or len(raw) != sample_rate * 10:
        raise ValueError('Clinical Ears detail analysis requires exactly ten seconds of mono 16 kHz PCM')
    routes = backend.bundle['routes']
    cutoffs = {label: backend.configs[expert].class_thresholds[label] for label, expert in routes.items()}
    timeline = []
    for index in range(10):
        guard()
        audio = raw[index*sample_rate:(index+1)*sample_rate]
        # Preserve the acquisition check used for the primary recording.
        if np.ptp(audio) == 0:
            from clinical_ears.core import result
            decision = backend._early(result('stream_unavailable', 'constant_pcm_check_microphone'))
        else:
            decision = backend.classify(audio, sample_rate)
        cell = dict(start_seconds=index, end_seconds=index+1, **compact(decision, routes))
        if len(receive_times) == 10:
            cell.update(receive_times[index])
        timeline.append(cell)
    guard()
    return dict(timeline=timeline, detail_resolution_seconds=1,
                detail_method='native_1s_same_model_v1', class_cutoffs=cutoffs,
                background_cutoffs={name: config.class_thresholds['background']
                                    for name, config in backend.configs.items()})
