"""Evaluate a base or adapted model on an audio-video benchmark."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from cafd.evaluation.evaluation_resume import validate_output_directory
from workflow import ROOT, BENCHMARKS, METHODS, nonempty_path


def resolve(args):
    backend = 'seats' if args.method == 'seats' else 'prellm'
    protocol = json.loads((ROOT / 'configs/evaluation.json').read_text())
    dataset = json.loads(args.datasets.read_text())[args.benchmark]
    data_path = Path(dataset['data_path']).expanduser()
    video_dir = Path(dataset['video_dir']).expanduser()
    if not data_path.is_absolute():
        data_path = ROOT / data_path
    if not video_dir.is_absolute():
        video_dir = ROOT / video_dir
    budget = '100' if args.method == 'full' else f'{args.retained_ratio * 100:g}'
    output = args.output_dir.resolve()
    values = dict(benchmark=args.benchmark, model_path=str(args.model_path.resolve()),
                  data_path=str(data_path.resolve()), video_dir=str(video_dir.resolve()),
                  device=args.device, log_path=str(output.parent), run_name=output.name,
                  quality_metrics='option_logits', load_lora_separately=0)
    values.update(protocol['benchmarks'][args.benchmark])
    values.update(protocol['budgets'][args.method][budget])
    if args.limit != 'all':
        limit = int(args.limit)
        if limit <= 0:
            raise ValueError('--limit must be all or a positive integer')
        values['mini_test_num'] = limit
    for key in ['model_path', 'data_path', 'video_dir']:
        if not Path(values[key]).exists():
            raise FileNotFoundError(values[key])
    command = [sys.executable, '-u', '-m', f'cafd.evaluation.{backend}_benchmark']
    for key, value in values.items():
        if value is not None:
            command.extend(['--' + key.replace('_', '-'), str(value)])
    if args.resume == 'true':
        command.append('--resume')
    return dict(command=command, cwd=str(ROOT), environment={}, resolved_evaluation_arguments=values,
                subset_execution_check=args.limit != 'all')


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--method', choices=['full', *METHODS], required=True)
    parser.add_argument('--benchmark', choices=['all', *BENCHMARKS], required=True)
    parser.add_argument('--retained-ratio', type=float, required=True)
    parser.add_argument('--model-path', type=nonempty_path, required=True, help='Base or merged model directory')
    parser.add_argument('--datasets', type=nonempty_path, required=True, help='Benchmark paths')
    parser.add_argument('--output-dir', type=nonempty_path, required=True, help='New run directory or existing directory to resume')
    parser.add_argument('--resume', choices=['false', 'true'], default='false',
                        help='Resume an interrupted single-benchmark evaluation (default: false)')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--limit', required=True, help='Evaluate all samples (all) or the first N samples')
    parser.add_argument('--dry-run', action='store_true', help='Print the resolved command')
    return parser


def main():
    args = build_parser().parse_args()
    resume = args.resume == 'true'
    if args.benchmark == 'all' and resume:
        raise SystemExit('error: Resume is only supported for a single benchmark.')
    validate_output_directory(args.output_dir, resume)
    benchmarks = BENCHMARKS if args.benchmark == 'all' else [args.benchmark]
    for benchmark in benchmarks:
        selected = argparse.Namespace(**vars(args))
        selected.benchmark = benchmark
        if args.benchmark == 'all':
            selected.output_dir = args.output_dir / benchmark
        launch = resolve(selected)
        if args.dry_run:
            print(json.dumps(launch, indent=2), flush=True)
            continue
        values = launch['resolved_evaluation_arguments']
        print(f'Evaluating {args.method} on {benchmark}\nOutput: '
              f'{Path(values["log_path"]) / values["run_name"]}', flush=True)
        subprocess.run(launch['command'], cwd=launch['cwd'], check=True,
                       env={**os.environ, **launch['environment'], 'PYTHONDONTWRITEBYTECODE':'1', 'TOKENIZERS_PARALLELISM':'false'})


if __name__ == '__main__':
    main()
