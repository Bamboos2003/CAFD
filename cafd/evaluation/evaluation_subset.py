import json


def load_indexed_subset(samples, indices_path):
    with open(indices_path, "r", encoding="utf-8") as handle:
        indices = json.load(handle)
    if not isinstance(indices, list) or not all(isinstance(index, int) for index in indices):
        raise ValueError("sample indices file must contain a JSON list of integers")
    if len(indices) != len(set(indices)):
        raise ValueError("sample indices must be unique")
    if any(index < 0 or index >= len(samples) for index in indices):
        raise IndexError(f"sample index is outside [0, {len(samples)})")
    return [samples[index] for index in indices]
