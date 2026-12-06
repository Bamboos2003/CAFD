"""Merge a saved Student adapter into Qwen2.5-Omni."""

import argparse
import json
import shutil

from workflow import nonempty_path


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=nonempty_path, required=True, help='Training run or checkpoint')
    parser.add_argument('--output-dir', type=nonempty_path, required=True, help='New merged-model directory')
    parser.add_argument('--model-path', type=nonempty_path, required=True, help='Base model used for training')
    parser.add_argument('--device', default='cuda:0')
    return parser


def main():
    args = build_parser().parse_args()
    source = args.run_dir.resolve()
    if (source / 'final_adapter').is_dir():
        source = source / 'final_adapter'
    metadata = source / 'experiment_config.json'
    config = json.loads(metadata.read_text()) if metadata.is_file() else {}
    adapter = source if (source / 'adapter_config.json').is_file() else source / 'student_lora'
    for name in ['adapter_config.json', 'adapter_model.safetensors']:
        if not (adapter / name).is_file():
            raise FileNotFoundError(adapter / name)
    output = args.output_dir.resolve()
    if output.exists():
        raise FileExistsError(f'Choose a new merge output directory: {output}')
    base = args.model_path.resolve()
    if not base.is_dir():
        raise FileNotFoundError(f'Base model unavailable; pass --model-path: {base}')

    import torch
    from peft import PeftModel
    from transformers import Qwen2_5OmniProcessor
    if config.get('compression_method') == 'seats':
        from cafd.models.qwen2_5_omni.modeling_qwen2_5_omni import Qwen2_5OmniForConditionalGeneration
    else:
        from cafd.models.prellm import Qwen2_5OmniForConditionalGeneration

    processor = Qwen2_5OmniProcessor.from_pretrained(base)
    model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
        base, torch_dtype=torch.bfloat16, device_map={'': args.device},
        attn_implementation='flash_attention_2', enable_audio_output=False)
    model.disable_talker()
    adapted = PeftModel.from_pretrained(
        model.thinker, adapter, is_trainable=False, autocast_adapter_dtype=False)
    adapted.eval()
    model.thinker = adapted.merge_and_unload()
    model.thinker.eval()
    output.mkdir(parents=True)
    model.save_pretrained(output, safe_serialization=True, max_shard_size='5GB')
    processor.save_pretrained(output)
    shutil.copy2(base / 'spk_dict.pt', output / 'spk_dict.pt')
    if metadata.is_file():
        shutil.copy2(metadata, output / 'experiment_config.json')
    print(f'Merged model saved to {output}', flush=True)


if __name__ == '__main__':
    main()
