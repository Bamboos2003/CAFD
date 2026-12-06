"""Prepare the paper's media repairs in a separate output directory, never in place."""

import argparse
import hashlib
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def avut_human_sources(source_dir, output_dir):
    rows = json.loads((source_dir / 'AV_Human_data.json').read_text())
    names = {Path(row['video_path']).name for row in rows}
    sources = {}
    for path in source_dir.rglob('*.mp4'):
        name = path.name
        if name not in names or path.is_relative_to(output_dir) or not path.is_file():
            continue
        # The paper used the root copy, not the different one in interview/.
        if name == 'Mph7knrCED8.mp4' and path.parent != source_dir:
            continue
        if name in sources:
            raise ValueError(f'Ambiguous AVUT Human video: {sources[name]} and {path}')
        sources[name] = path
    missing = sorted(names - sources.keys())
    if missing:
        raise FileNotFoundError(f'Missing {len(missing)} AVUT Human videos in {source_dir}; first: {missing[0]}')
    return sources


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(4 * 1024**2), b''):
            digest.update(block)
    return digest.hexdigest()


def probe(path):
    result = subprocess.run(['ffprobe', '-v', 'error', '-show_streams', '-show_format',
                             '-of', 'json', str(path)], capture_output=True, text=True, check=True)
    return json.loads(result.stdout)


def audio_md5(path):
    result = subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-i', str(path),
                             '-map', '0:a:0', '-c:a', 'pcm_s16le', '-f', 'md5', '-'],
                            capture_output=True, text=True, check=True)
    return result.stdout.strip()


def verify(source, target):
    before, after = probe(source), probe(target)
    a = next(s for s in before['streams'] if s['codec_type'] == 'video')
    b = next(s for s in after['streams'] if s['codec_type'] == 'video')
    if b['codec_name'] != 'h264':
        raise RuntimeError('Output is not H.264')
    for key in ['width', 'height', 'r_frame_rate']:
        if a[key] != b[key]:
            raise RuntimeError(f'Video {key} changed')
    if abs(float(before['format']['duration']) - float(after['format']['duration'])) > 0.1:
        raise RuntimeError('Media duration changed')
    original_audio = [s.get('codec_name') for s in before['streams'] if s['codec_type'] == 'audio']
    new_audio = [s.get('codec_name') for s in after['streams'] if s['codec_type'] == 'audio']
    if original_audio != new_audio:
        raise RuntimeError('Audio streams changed')
    audio = None
    if original_audio:
        audio = audio_md5(source)
        if not audio or audio != audio_md5(target):
            raise RuntimeError('Decoded audio is not bit-identical')
    subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-xerror', '-i', str(target),
                    '-f', 'null', '-'], capture_output=True, check=True)
    return dict(audio_pcm_md5=audio, resolution_unchanged=True,
                frame_rate_unchanged=True, duration_unchanged=True, full_decode_pass=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=['avut', 'omnivideobench'], required=True)
    parser.add_argument('--input-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--work-dir', type=Path, default=Path('/tmp'),
                        help='Node-local directory for FFmpeg staging (default: /tmp)')
    parser.add_argument('--only', help='Prepare one named video for verification; this is not a complete benchmark directory')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    source_dir, output_dir = args.input_dir.resolve(), args.output_dir.resolve()
    if source_dir == output_dir:
        parser.error('Input and output must differ; source media are never overwritten')
    name = 'avutbench' if args.dataset == 'avut' else 'omnivideobench'
    protocol = json.loads((ROOT / f'datasets/data_preparation/{name}_transcodes.json').read_text())
    recipes = {r['video_filename']:r for r in protocol['transcoded']}
    if args.dataset == 'avut':
        sources = avut_human_sources(source_dir, output_dir)
    else:
        sources = {p.name: p for p in source_dir.glob('*.mp4') if p.is_file()}
        if not args.only:
            missing = sorted(recipes.keys() - sources.keys())
            if missing:
                parser.error(f'Missing OmniVideoBench source video: {source_dir / missing[0]}')
    names = sorted(sources)
    if args.only:
        if args.only not in sources:
            parser.error('--only must name an MP4 used by the selected dataset')
        names = [args.only]
    report = dict(dataset=args.dataset, subset_only=bool(args.only),
                  ffmpeg=subprocess.check_output(['ffmpeg', '-version'], text=True), videos=[])
    for name in names:
        source, target = sources[name], output_dir / name
        if not source.is_file():
            raise FileNotFoundError(source)
        if target.exists():
            raise FileExistsError(f'Refusing to overwrite existing media: {target}')
        recipe = recipes.get(name)
        temporary = args.work_dir / 'cafd-media-preview' / source.name
        command = None
        if recipe:
            command = ['ffmpeg', '-nostdin', '-v', 'error', '-n', '-i', str(source),
                       '-c:v', recipe['video_codec'], '-crf', str(recipe['crf']),
                       '-preset', recipe['preset'], '-c:a', recipe['audio_codec']]
            if recipe['faststart']:
                command += ['-movflags', '+faststart']
            command.append(str(temporary))
        print(json.dumps(dict(video=name, action='transcode' if recipe else 'copy',
                              command=command)), flush=True)
        if args.dry_run:
            continue
        output_dir.mkdir(parents=True, exist_ok=True)
        original_hash = sha(source)
        record = dict(video_filename=name, input_sha256=original_hash)
        if recipe:
            # MP4 faststart rewrites the file; stage on local storage, not OFS.
            with tempfile.TemporaryDirectory(prefix='cafd-media-', dir=args.work_dir) as directory:
                temporary = Path(directory) / source.name
                command[-1] = str(temporary)
                subprocess.run(command, check=True)
                record.update(verify(source, temporary))
                record['output_sha256'] = sha(temporary)
                shutil.copyfile(temporary, target)
            if sha(target) != record['output_sha256']:
                raise RuntimeError('Copy from local staging failed its integrity check')
        else:
            shutil.copyfile(source, target)
            record['output_sha256'] = sha(target)
            if record['output_sha256'] != original_hash:
                raise RuntimeError('Copy integrity check failed')
        report['videos'].append(record)
        (output_dir / 'media_preparation_report.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
