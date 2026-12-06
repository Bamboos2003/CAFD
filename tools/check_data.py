"""Report benchmark sizes and check that their media files are available."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cafd.evaluation.benchmark_adapters import load_benchmark


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--datasets', type=Path, default=ROOT / 'configs/datasets.json')
    args = parser.parse_args()
    configured = json.loads(args.datasets.read_text())
    for benchmark in ['worldsense', 'dailyomni', 'avut', 'omnivideobench', 'videomme']:
        config = configured[benchmark]
        data_path = ROOT / Path(config['data_path']).expanduser()
        video_dir = ROOT / Path(config['video_dir']).expanduser()
        samples = load_benchmark(benchmark, str(data_path), str(video_dir))
        missing = sorted({r['video_path'] for r in samples if not Path(r['video_path']).is_file()})
        if missing:
            raise FileNotFoundError(f'{benchmark}: {len(missing)} missing media; first: {missing[0]}')
        print(f'PASS {benchmark}: {len(samples)} ordered questions, {len({r["video_id"] for r in samples})} videos')


if __name__ == '__main__':
    main()
