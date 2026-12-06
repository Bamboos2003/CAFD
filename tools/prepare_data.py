"""Prepare paper-5700 or full-MCQ training manifests from OmniVideo-100K."""

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cafd.data.omnivideo import _question_and_options
from workflow import nonempty_path


def read_json(path):
    return json.loads(Path(path).read_text())


def write_rows(path, rows):
    with path.open('w', encoding='utf-8') as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(',', ':')) + '\n')


def prepare(annotation, video_dir, output, subset='paper_5700'):
    annotation, video_dir = Path(annotation).resolve(), Path(video_dir).resolve()
    digest = hashlib.sha256(annotation.read_bytes()).hexdigest()
    raw = [json.loads(line) for line in annotation.read_text().splitlines() if line]
    by_id = {str(r['question_id']): r for r in raw}
    if len(by_id) != len(raw):
        raise ValueError('Duplicate question IDs')
    output = Path(output).resolve()
    excluded = Counter()
    if subset == 'paper_5700':
        identities = read_json(ROOT / 'datasets/data_preparation/train_seed42.json')['rows']
    else:
        identities = []
        for row in raw:
            question, texts = _question_and_options(row)
            if row['task'] == 'event_sequence_ordering' and len(texts) == 2:
                excluded['two_option_event_sequence_ordering'] += 1
                continue
            if len(set(texts)) != len(texts):
                excluded['duplicate_option_text'] += 1
                continue
            if question.strip() == '...':
                excluded['invalid_ellipsis_question'] += 1
                continue
            identities.append(dict(sample_id=str(row['question_id']),
                video_id=str(row['video_id']), video_filename=Path(row['video_path']).name))
    rows = []
    for identity in identities:
        row = by_id[identity['sample_id']]
        if str(row['video_id']) != identity['video_id']:
            raise ValueError('Video identity mismatch')
        media_path = video_dir / identity['video_filename']
        if not media_path.is_file():
            raise FileNotFoundError(media_path)
        question, texts = _question_and_options(row)
        labels = [chr(ord('A') + i) for i in range(len(texts))]
        answer = str(row['answer']).strip()
        rows.append(dict(sample_id=str(row['question_id']), video_id=str(row['video_id']),
            video_path=str(media_path), duration=float(row['duration']), task=str(row['task']),
            subtask=str(row.get('subtask') or ''), question=question,
            options=[dict(label=label, text=text) for label, text in zip(labels, texts)],
            answer_label=answer, answer_text=texts[labels.index(answer)],
            analysis_connections=str(row['analysis']['connections'])))
    output.mkdir(parents=True)
    write_rows(output / 'train.jsonl', rows)
    write_rows(output / 'train_question_only.jsonl', [
        {k:r[k] for k in ['sample_id', 'video_id', 'video_path', 'question']} for r in rows])
    generic = [dict(exposure_id=f'omnivideo_mcq_row_{i:05d}', video_id=r['video_id'],
                    video_path=r['video_path']) for i, r in enumerate(rows)]
    write_rows(output / 'train_fixed_generic.jsonl', generic)
    report = dict(subset=subset, source_annotation_sha256=digest, train_rows=len(generic),
                  cleaning_exclusions=dict(excluded),
                  train_unique_videos=len({r['video_id'] for r in generic}),
                  generic_media_is_exact_ordered_mcq_projection=True,
                  file_sha256={name:hashlib.sha256((output / name).read_bytes()).hexdigest()
                               for name in ['train.jsonl', 'train_question_only.jsonl', 'train_fixed_generic.jsonl']})
    (output / 'manifest_audit.json').write_text(json.dumps(report, indent=2) + '\n')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--subset', choices=['paper_5700', 'full_mcq'], default='paper_5700')
    parser.add_argument('--annotation', type=nonempty_path, required=True)
    parser.add_argument('--video-dir', type=nonempty_path, required=True)
    parser.add_argument('--output-dir', type=nonempty_path, required=True)
    args = parser.parse_args()
    print(json.dumps(prepare(args.annotation, args.video_dir, args.output_dir, args.subset), indent=2))


if __name__ == '__main__':
    main()
