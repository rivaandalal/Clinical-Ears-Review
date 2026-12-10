"""User-selected ambient targets; historical classifier artifacts stay intact."""

EXCLUDED_TARGETS = frozenset({'Wheezing_Audios', 'wheeze', 'crackle', 'both'})
EXCLUDED_CONTEXT = frozenset({'Wheeze'})
SCOPE_ID = 'ambient-microphone-only-2026-10-12'


def apply_scope(decision):
    result = dict(decision)
    if result.get('status') == 'target_detected' and result.get('label') in EXCLUDED_TARGETS:
        # Keep raw scores as audit evidence. Do not renormalize or promote a runner-up.
        result.update(status='uncertain', reason='target_excluded_from_ambient_scope', label=None)
    if isinstance(result.get('pretrained_context_scores'), dict):
        result['pretrained_context_scores'] = {
            k: v for k, v in result['pretrained_context_scores'].items() if k not in EXCLUDED_CONTEXT}
    return result
