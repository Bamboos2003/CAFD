"""Portable entry point using the unchanged paper prompt builders and trainer."""

import argparse
import sys
from pathlib import Path

def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--prompt-mode', choices=['question_only', 'fixed_generic'], required=True)
    parser.add_argument('--compression-method', required=True)
    options, remaining = parser.parse_known_args()
    if options.compression_method == 'seats':
        from cafd.training.seats_entry import parse_args
        from cafd.training import seats_trainer as trainer
    else:
        from cafd.training.prellm_entry import parse_args
        from cafd.training import prellm_trainer as trainer
    from cafd.data import prompt_modes
    remaining.extend(['--compression-method', options.compression_method])
    sys.argv = [sys.argv[0], *remaining]
    args = parse_args()
    builder = (prompt_modes.build_question_only_conversation if options.prompt_mode == 'question_only'
               else prompt_modes.build_fixed_generic_conversation)
    trainer.build_student_conversation = builder
    trainer.build_teacher_conversation = builder
    original = trainer.build_experiment_config

    def build_config(*config_args, **kwargs):
        config = original(*config_args, **kwargs)
        config.update(prompt_version=prompt_modes.PROMPT_VERSION,
                      prompt_mode='question_only' if options.prompt_mode == 'question_only' else 'fixed_generic_omnivideo',
                      prompt_sha256=trainer.sha256_file(Path(prompt_modes.__file__)))
        return config

    trainer.build_experiment_config = build_config
    trainer.run_training(args)


if __name__ == '__main__':
    main()
