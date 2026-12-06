"""Resume an evaluation from its existing result files."""
import json
from pathlib import Path
import signal


def _terminate(signum, frame):
    raise KeyboardInterrupt('SIGTERM received; keep sample journal for resume')


def validate_output_directory(directory, resume):
    directory = Path(directory)
    if not resume:
        if directory.exists() or directory.is_symlink():
            raise SystemExit(f'error: Output directory already exists: {directory}')
        return

    if all((directory / name).is_file() for name in
           ('evaluation_results.json', 'accuracy_metrics.json')):
        raise SystemExit(f'error: Evaluation is already complete: {directory}')
    journal = directory / 'evaluation_results.partial.jsonl'
    if not journal.is_file() or journal.stat().st_size == 0:
        raise SystemExit(f'error: No interrupted evaluation to resume in: {directory}')


def prepare_evaluation_run(directory, resume=False):
    directory = Path(directory)
    validate_output_directory(directory, resume)
    if not resume:
        directory.mkdir(parents=True)
    signal.signal(signal.SIGTERM, _terminate)


def preserve_attempt_history(manifest_path, current):
    path = Path(manifest_path)
    if path.is_file():
        previous = json.loads(path.read_text())
        current['created_at_utc'] = previous.get('created_at_utc', current['created_at_utc'])
        current['resume_count'] = previous.get('resume_count', 0) + 1
    return current
