"""Train CAFD or its supervision and prompt controls."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from workflow import ROOT, METHODS, PROMPT_MODES, compression_arguments, training_tag, nonempty_path


def resolve(args):
    backend = 'seats' if args.method == 'seats' else 'prellm'
    configs = json.loads((ROOT / 'configs/training.json').read_text())
    config = {**configs['defaults'], **configs['methods'][args.method]}
    mode = 'sft' if args.training_type == 'sft' else args.prompt_mode
    world_size = args.gpus
    if world_size < 1:
        raise ValueError('--gpus must be positive')
    model = args.model_path.resolve()
    if not model.is_dir():
        raise FileNotFoundError('Download the base model first and pass its local directory')
    tag = training_tag(args.method, args.retained_ratio, args.training_type, args.prompt_mode)
    output = args.output_dir.resolve()
    data = args.data_dir.resolve()
    suffix = {'question_only': '_question_only', 'fixed_generic': '_fixed_generic'}.get(mode, '')
    train_manifest = data / f'train{suffix}.jsonl'
    if not train_manifest.is_file():
        raise FileNotFoundError(train_manifest)
    entry = f'{backend}_sft_entry' if mode == 'sft' else 'prompt_entry' if suffix else f'{backend}_entry'
    values = dict(model_path=str(model), train_manifest=str(train_manifest),
                  video_dir=str(args.video_dir.resolve()),
                  compression_method=args.method, output_dir=str(output),
                  run_name=f'cafd_{tag}',
                  deepspeed=str(args.deepspeed.resolve()))
    if not Path(values['deepspeed']).is_file():
        raise FileNotFoundError(values['deepspeed'])
    shared = ['target_fps', 'max_num_frames', 'video_min_pixels', 'video_max_pixels',
              'use_audio_in_video', 'learning_rate', 'num_train_epochs',
              'per_device_train_batch_size', 'gradient_accumulation_steps',
              'dataloader_drop_last', 'warmup_ratio', 'max_grad_norm', 'bf16',
              'gradient_checkpointing', 'attention_implementation', 'save_steps',
              'logging_steps', 'evaluation_strategy', 'load_best_model_at_end', 'seed',
              'max_steps', 'lora_alpha', 'lora_dropout', 'lora_target_scope', 'lora_target_leaf_modules']
    for key in shared:
        if key in config:
            values[key] = config[key]
    values.update(compression_arguments(args.method, args.retained_ratio))
    for key in ['num_train_epochs', 'per_device_train_batch_size',
                'gradient_accumulation_steps', 'learning_rate', 'seed']:
        override = getattr(args, key, None)
        if override is not None:
            if key != 'seed' and not override > 0:
                raise ValueError(f'{key} must be positive')
            values[key] = override
    values['lora_r'] = config['lora_rank']
    if args.max_steps is not None:
        if args.max_steps <= 0:
            raise ValueError('--max-steps must be positive')
        values['max_steps'] = args.max_steps
    if mode == 'sft':
        values['max_assistant_length'] = 1536
        if args.method == 'seats':
            values['retained_ratio'] = args.retained_ratio
    else:
        for key in ['ema_decay', 'jsd_beta', 'distill_temperature', 'pointwise_divergence_clip',
                    'max_completion_length', 'rollout_temperature', 'rollout_top_p', 'rollout_top_k']:
            values[key] = config[key]
        values.update(teacher_privileged_information=int(mode == 'with_reference'),
                      enable_pointwise_divergence_clipping=1)
    if suffix:
        values['prompt_mode'] = mode
    if mode != 'sft' and args.max_completion_length is not None:
        if args.max_completion_length <= 0:
            raise ValueError('--max-completion-length must be positive')
        values['max_completion_length'] = args.max_completion_length
    command = [sys.executable, '-m', 'torch.distributed.run', '--standalone',
               '--nproc-per-node', str(world_size), '--module', f'cafd.training.{entry}']
    for key, value in values.items():
        if isinstance(value, bool):
            value = str(value).lower()
        if key == 'progressive_drop_layers' and isinstance(value, list):
            value = '-'.join(map(str, value))
        command.extend(['--' + key.replace('_', '-'), str(value)])
    environment = dict(TOKENIZERS_PARALLELISM='false', FLASH_ATTENTION_DETERMINISTIC='1',
                       CAFD_DISTILLATION_LOSS='jsd', PYTHONDONTWRITEBYTECODE='1')
    return dict(command=command, cwd=str(ROOT), environment=environment,
                world_size=world_size, training_type=args.training_type,
                prompt_mode='default' if mode == 'sft' else args.prompt_mode, retained_ratio=args.retained_ratio,
                resolved_training_arguments=values)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--method', choices=METHODS, default='divprune')
    parser.add_argument('--training-type', choices=['cafd', 'sft'], default='cafd')
    parser.add_argument('--prompt-mode', choices=PROMPT_MODES, default='default')
    parser.add_argument('--retained-ratio', type=float, default=0.05)
    parser.add_argument('--gpus', type=int, default=8, help='Number of GPUs (default: 8)')
    parser.add_argument('--epochs', dest='num_train_epochs', type=int, help='Training epochs (default: 2)')
    parser.add_argument('--batch-size', dest='per_device_train_batch_size', type=int, help='Per-GPU batch size (default: 1)')
    parser.add_argument('--grad-accum', dest='gradient_accumulation_steps', type=int, help='Gradient accumulation (default: 4)')
    parser.add_argument('--lr', dest='learning_rate', type=float, help='Learning rate (default: 5e-6)')
    parser.add_argument('--seed', type=int, help='Random seed (default: 42)')
    paths = parser.add_argument_group('paths')
    paths.add_argument('--model-path', type=nonempty_path, required=True, help='Base model directory')
    paths.add_argument('--video-dir', type=nonempty_path, required=True, help='Training videos')
    paths.add_argument('--data-dir', type=nonempty_path, required=True, help='Prepared training manifests')
    paths.add_argument('--output-dir', type=nonempty_path, required=True, help='New training-run directory')
    paths.add_argument('--deepspeed', type=nonempty_path, required=True, help='DeepSpeed configuration file')
    parser.add_argument('--max-steps', type=int, help='Stop after this many optimizer updates')
    parser.add_argument('--max-completion-length', type=int, help='Maximum CAFD rollout tokens (default: 512)')
    parser.add_argument('--dry-run', action='store_true', help='Print the resolved command')
    return parser


def main():
    args = build_parser().parse_args()
    launch = resolve(args)
    if args.dry_run:
        print(json.dumps(launch, indent=2), flush=True)
        return
    output = Path(launch['resolved_training_arguments']['output_dir'])
    if output.exists():
        raise FileExistsError(f'Choose a new output directory: {output}')
    output.mkdir(parents=True)
    (output / 'launch_config.json').write_text(json.dumps(launch, indent=2) + '\n')
    print(f'Training {args.method} / {args.training_type} / {args.prompt_mode} '
          f'on {launch["world_size"]} GPU(s)\nOutput: {output}', flush=True)
    subprocess.run(launch['command'], cwd=launch['cwd'],
                   env={**os.environ, **launch['environment']}, check=True)


if __name__ == '__main__':
    main()
