"""Resource checks before loading the single CPU model."""
import sys

def guard(activity_monitor=False):
    if sys.platform != 'darwin':
        return
    from scripts.check_memory import memory_snapshot
    pressure = memory_snapshot()['pressure']
    if pressure in ('warning', 'critical'):
        raise RuntimeError('Memory pressure is ' + pressure + '. Stop and retry after it returns to normal.')
    if pressure == 'unknown' and not activity_monitor:
        raise RuntimeError('Memory pressure is unavailable. Use --activity-monitor only while watching Activity Monitor.')
