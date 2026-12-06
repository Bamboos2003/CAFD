"""Shared names, paths and compression budgets for the public entry points."""

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
METHODS = ['uniform', 'divprune', 'divprune_merge_weighted', 'omnizip', 'seats']
PROMPT_MODES = ['default', 'question_only', 'fixed_generic', 'with_reference']
BENCHMARKS = ['worldsense', 'dailyomni', 'avut', 'omnivideobench', 'videomme']


def compression_arguments(method, retained_ratio):
    protocol = json.loads((ROOT / 'configs/evaluation.json').read_text())
    budget = f'{retained_ratio * 100:g}'
    return dict(protocol['budgets'][method][budget])


def training_tag(method, retained_ratio, training_type, prompt_mode):
    variant = 'sft' if training_type == 'sft' else prompt_mode
    return f'{method}_{retained_ratio * 100:g}_{variant}'


def nonempty_path(value):
    if not value.strip():
        raise argparse.ArgumentTypeError('path must not be empty')
    return Path(value)
