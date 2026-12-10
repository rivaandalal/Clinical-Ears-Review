"""One entry point for prediction, ESP32 streaming, and the local dashboard."""
import argparse
import asyncio
import sys
from pathlib import Path
from clinical_ears.selection import ROOT, selected_model, final_selection


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == 'dashboard':
        if final_selection():
            from dashboard.monitor_live import main as dashboard_main
        else:
            from dashboard.server import main as dashboard_main
        return dashboard_main(argv[1:])
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('doctor', help='Check installed libraries without loading the model')
    for name in ('predict', 'analyze', 'stream'):
        p = commands.add_parser(name)
        if name in ('predict', 'analyze'):
            p.add_argument('audio', type=Path)
        else:
            p.add_argument('--url', required=True)
            p.add_argument('--sample-rate', type=int, default=16000)
            p.add_argument('--seconds', type=float, default=60)
            p.add_argument('--confirm-pcm16', action='store_true', required=True,
                           help='Confirm firmware sends signed little-endian PCM16 mono')
        p.add_argument('--model-dir', type=Path, help='Explicit alternative versioned checkpoint')
        p.add_argument('--yamnet-dir', type=Path, default=ROOT / '.cache/yamnet')
        p.add_argument('--output', type=Path, help='Append local JSONL decisions')
        p.add_argument('--activity-monitor', action='store_true')
        if name == 'analyze':
            p.add_argument('--no-speech', action='store_true', help='Disable optional local English request matching')
            display = p.add_mutually_exclusive_group()
            display.add_argument('--summary', action='store_true',
                                 help='Append a readable summary after JSON (automatic in a terminal)')
            display.add_argument('--json-only', action='store_true',
                                 help='Print JSON only, including when running in a terminal')
    combined = commands.add_parser('combined', help='Run the pinned sound specialists together with one shared encoder')
    combined.add_argument('audio', type=Path)
    combined.add_argument('--recording-type', choices=['ambient', 'auscultation'], default='ambient')
    combined.add_argument('--yamnet-dir', type=Path, default=ROOT / '.cache/yamnet')
    combined.add_argument('--bundle-dir', type=Path, default=None,
                          help='Must match the finalized active bundle on Clinical Ears')
    combined.add_argument('--output', type=Path, help='Append detailed local JSONL results')
    display = combined.add_mutually_exclusive_group()
    display.add_argument('--summary', action='store_true', help='Append a readable combined summary')
    display.add_argument('--json-only', action='store_true', help='Print detailed JSON only')
    respiratory = commands.add_parser('respiratory', help='Experimental wheeze/crackle analysis for auscultation recordings')
    respiratory.add_argument('audio', type=Path)
    respiratory.add_argument('--recording-type', required=True, choices=['auscultation'],
                             help='Confirm this is a chest/tracheal recording; room microphone audio is not validated')
    respiratory.add_argument('--model-dir', type=Path, help='Explicit alternative respiratory checkpoint')
    respiratory.add_argument('--yamnet-dir', type=Path, default=ROOT / '.cache/yamnet',
                             help='Local verified YAMNet for an explicitly selected fusion checkpoint')
    respiratory.add_argument('--start', type=float, help='Beginning of one explicit segment, in seconds')
    respiratory.add_argument('--end', type=float, help='End of one explicit segment, in seconds')
    respiratory.add_argument('--output', type=Path, help='Append local JSONL results')
    respiratory.add_argument('--activity-monitor', action='store_true')
    display = respiratory.add_mutually_exclusive_group()
    display.add_argument('--summary', action='store_true', help='Append a readable summary after JSON (automatic in a terminal)')
    display.add_argument('--json-only', action='store_true', help='Print JSON only, including in a terminal')
    args = parser.parse_args(argv)
    try:
        from clinical_ears import runtime
        if args.command == 'doctor':
            return runtime.doctor()
        if final_selection():
            from clinical_ears.monitor import run_final
            return run_final(args)
        if args.command == 'combined':
            from clinical_ears.combined import analyze_combined, format_combined_summary
            from clinical_ears.console import should_show_summary
            record = analyze_combined(args)
            if args.output:
                args.output.parent.mkdir(parents=True, exist_ok=True)
            runtime.emit(record, args.output)
            if should_show_summary(args, sys.stdout):
                print(format_combined_summary(record), flush=True)
            return 0
        if args.command == 'respiratory':
            from clinical_ears.respiratory import analyze_respiratory, format_respiratory_summary
            from clinical_ears.console import should_show_summary
            record = analyze_respiratory(args)
            if args.output:
                args.output.parent.mkdir(parents=True, exist_ok=True)
            runtime.emit(record, args.output)
            if should_show_summary(args, sys.stdout):
                print(format_respiratory_summary(record), flush=True)
            return 0
        from clinical_ears.policy import prediction_arguments
        from clinical_ears.resources import guard
        model_dir = args.model_dir or selected_model()
        options = prediction_arguments(getattr(args, 'audio', Path('unused.wav')), model_dir, args.yamnet_dir)
        if args.command == 'stream':
            options = ['stream', '--url', args.url, '--sample-rate', str(args.sample_rate),
                       '--seconds', str(args.seconds)] + options[2:]
        if args.output:
            options += ['--output', str(args.output)]
        configured = runtime.parser().parse_args(options)
        configured.guard_resources = True
        configured.apply_ambient_scope = True
        configured.activity_monitor = args.activity_monitor
        guard(args.activity_monitor)
        if args.command == 'analyze':
            from clinical_ears.analysis import analyze_file
            configured.no_speech = args.no_speech
            record = analyze_file(configured)
            runtime.emit(record, configured.output)
            from clinical_ears.console import format_analysis_summary, should_show_summary
            if should_show_summary(args, sys.stdout):
                print(format_analysis_summary(record), flush=True)
        elif args.command == 'predict':
            runtime.predict_file(configured)
        else:
            asyncio.run(runtime.monitor(configured))
        return 0
    except KeyboardInterrupt:
        return 130
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        print('Clinical Ears could not run: ' + str(error), file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
