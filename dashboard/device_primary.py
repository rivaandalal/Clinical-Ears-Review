"""Single-label presentation of the retained ambient specialist decisions."""
import math

MODE='highest_accepted_target_v1'

def valid_score(value):
    return type(value) in (int,float) and math.isfinite(value) and 0 <= value <= 1


def primary_decision(decision):
    """Targets take priority; background needs every specialist's background decision.

    Cross-head maximum is a display heuristic, not joint probability calibration.
    Every original specialist result remains in the saved record.
    """
    common=dict(classification_mode=MODE)
    if decision.get('status')=='stream_unavailable' or decision.get('coverage_complete') is False:
        return dict(common,display_label='unavailable',display_reason='audio_unavailable')
    accepted=[d for d in decision.get('detections',[]) if valid_score(d.get('score'))]
    if accepted:
        chosen=max(accepted,key=lambda d:(d['score'],d['label']))
        return dict(common,display_label=chosen['label'],display_score=chosen['score'],
                    display_model_id=chosen['model_id'],display_reason='highest_accepted_target')
    experts=decision.get('experts',{})
    if len(experts)==3 and all(e.get('status')=='no_target_detected' for e in experts.values()):
        if all(e.get('reason')=='silence' for e in experts.values()):
            return dict(common,display_label='background',display_reason='quiet_audio')
        scores=[(e.get('scores',{}).get('background'),name) for name,e in experts.items()]
        if all(valid_score(score) for score,_ in scores):
            score,name=min(scores)
            return dict(common,display_label='background',display_score=score,
                        display_model_id=name,display_reason='all_experts_background')
    return dict(common,display_label='uncertain',display_reason='no_accepted_class')
