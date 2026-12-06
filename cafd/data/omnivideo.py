import hashlib
from pathlib import Path
from typing import Dict, List, Tuple


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _question_and_options(row: Dict[str, object]) -> Tuple[str, List[str]]:
    if row["task"] == "event_sequence_ordering":
        question = row["question_textual"]
        options = row["options_textual"]
    else:
        question = row["question"]
        options = row["options"]
    return str(question), [str(option) for option in options]

