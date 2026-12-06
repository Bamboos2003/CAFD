import json
import os
import logging
import time


class ResultJournal:
    def __init__(self, path):
        self.path = path
        self.results = self._load_existing() if os.path.exists(path) else []
        self._handle = open(path, "a", encoding="utf-8")

    @staticmethod
    def _sample_key(sample):
        if sample.get("sample_id") not in (None, ""):
            return f"{sample.get('benchmark', '')}:{sample['sample_id']}"
        return f"{sample.get('video', '')}:{sample.get('question', '')}"

    def _load_existing(self):
        results = []
        with open(self.path, "rb+") as handle:
            while True:
                offset = handle.tell()
                line = handle.readline()
                if not line:
                    break
                try:
                    record = json.loads(line)
                except (ValueError, UnicodeDecodeError):
                    if line.endswith(b"\n") or handle.read(1):
                        raise RuntimeError(f"Corrupt committed journal row: {self.path}:{len(results)}")
                    # Only an incomplete final line may be removed, after backup.
                    backup = f"{self.path}.torn_tail.{time.time_ns()}.bak"
                    with open(backup, "xb") as output:
                        output.write(line)
                        output.flush()
                        os.fsync(output.fileno())
                    handle.seek(offset)
                    handle.truncate()
                    handle.flush()
                    os.fsync(handle.fileno())
                    logging.warning("Backed up incomplete final journal row to %s; rerun sample %d", backup, len(results))
                    break
                results.append(record["result"])
                if not line.endswith(b"\n"):
                    handle.seek(0, os.SEEK_END)
                    handle.write(b"\n")
                    handle.flush()
                    os.fsync(handle.fileno())
                    break
        return results

    def append(self, sample_index, sample, result):
        record = {
            "sample_index": sample_index,
            "sample_key": self._sample_key(sample),
            "result": result,
        }
        self._handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        self._handle.flush()
        os.fsync(self._handle.fileno())

    def close(self):
        self._handle.close()
