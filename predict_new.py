"""CSV prediction CLI; preserves `from predict_new import predict`."""
import argparse
from pathlib import Path
from rc_sfrc.prediction import predict, predict_source, FAMILIES, GROUPS, TARGETS
from rc_sfrc.io import read_input_csv, write_predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--mode', choices=['sfrc', 'source'], default='sfrc')
    parser.add_argument('--family', choices=FAMILIES, default=FAMILIES[0])
    parser.add_argument('--variant', choices=['TO', 'HTL'], default='HTL')
    parser.add_argument('--group', choices=GROUPS, default='Group2')
    parser.add_argument('--target', choices=TARGETS, default='Vu_kN')
    parser.add_argument('--source-mode', choices=['auto', 'manual'], default='auto')
    parser.add_argument('--run', type=Path,
                        help='Trusted model directory produced by train.py (defaults to the repository root).')
    args = parser.parse_args()
    runtime = {}
    if args.run is not None:
        root = args.run.expanduser().resolve()
        if not root.is_dir():
            parser.error(f'Run directory not found: {args.run}')
        runtime['root'] = root
    try:
        if Path(args.input).resolve() == Path(args.output).resolve():
            raise ValueError('Input and output paths must differ.')
        frame = read_input_csv(Path(args.input).read_bytes())
        if args.mode == 'source' and args.source_mode != 'auto':
            raise ValueError('RC source-only prediction uses automatic mode.')
        result = (predict_source(frame, args.target, **runtime) if args.mode == 'source' else
                  predict(frame, args.family, args.variant, args.group, args.target, source_mode=args.source_mode, **runtime))
        write_predictions(result, Path(args.output))
    except (ValueError, OSError, RuntimeError) as ex:
        parser.exit(2, f'Error: {ex}\n')
    print(args.output)


if __name__ == '__main__':
    main()
