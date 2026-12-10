"""Final Clinical Ears entry points: one sealed ensemble, with no model/policy overrides."""
import asyncio
import sys
from clinical_ears.selection import require_selected


def run_final(args):
    from clinical_ears import runtime
    from clinical_ears.combined import CombinedBackend, analyze_combined, format_combined_summary
    from clinical_ears.console import should_show_summary
    from clinical_ears.resources import guard

    if args.command == 'respiratory' or getattr(args, 'recording_type', 'ambient') != 'ambient':
        raise ValueError('Clinical Ears uses only the finalized ambient model; respiratory models remain archived')
    requested = getattr(args, 'bundle_dir', None) or getattr(args, 'model_dir', None)
    args.bundle_dir = require_selected(requested)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.command == 'stream':
        configured = runtime.parser().parse_args([
            'stream', '--url', args.url, '--sample-rate', str(args.sample_rate),
            '--seconds', str(args.seconds), '--window', '10', '--hop', '2'])
        configured.output = args.output
        configured.guard_resources = True
        configured.activity_monitor = args.activity_monitor
        guard(args.activity_monitor)
        backend = CombinedBackend(args.bundle_dir, args.yamnet_dir)
        asyncio.run(runtime.monitor(configured, combined_backend=backend))
        return 0
    args.recording_type = 'ambient'
    record = analyze_combined(args)
    runtime.emit(record, args.output)
    if should_show_summary(args, sys.stdout):
        print(format_combined_summary(record), flush=True)
    return 0
