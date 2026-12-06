import argparse


from cafd.training.prellm_sft_trainer import run_sft_training


def parse_bool(value):
    if value == "true":
        return True
    if value == "false":
        return False
    raise argparse.ArgumentTypeError("expected true or false")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--train-manifest", required=True)
    parser.add_argument("--video-dir", required=True)
    parser.add_argument(
        "--compression-method",
        choices=["none", "uniform", "divprune", "divprune_merge_weighted", "omnizip"],
        required=True,
    )
    parser.add_argument("--retained-ratio", type=float, required=True)
    parser.add_argument("--target-fps", type=float, default=2.0)
    parser.add_argument("--max-num-frames", type=int, default=128)
    parser.add_argument("--video-min-pixels", type=int, default=100352)
    parser.add_argument("--video-max-pixels", type=int, default=100352)
    parser.add_argument(
        "--use-audio-in-video", choices=["auto", "true", "false"], default="auto"
    )
    parser.add_argument("--divprune-window-mode", choices=["global"], default="global")
    parser.add_argument(
        "--divprune-av-group-mode", choices=["separate"], default="separate"
    )
    parser.add_argument(
        "--divprune-base-audio-retained-ratio", type=float, default=0.55
    )
    parser.add_argument(
        "--divprune-base-video-retained-ratio", type=float, default=0.20
    )
    parser.add_argument("--max-assistant-length", type=int, default=1536)
    parser.add_argument("--merge-anchor-weight", type=float, default=0.7)
    parser.add_argument("--omnizip-audio-favored-multiplier", type=float, default=3.0)
    parser.add_argument("--omnizip-contextual-to-video-ratio", type=float, default=0.2)
    parser.add_argument("--omnizip-g", type=int, default=3)
    parser.add_argument("--lora-r", type=int, default=64)
    parser.add_argument("--lora-alpha", type=int, default=128)
    parser.add_argument("--lora-dropout", type=float, default=0.0)
    parser.add_argument(
        "--lora-target-scope",
        choices=["thinker_text_decoder"],
        default="thinker_text_decoder",
    )
    parser.add_argument(
        "--lora-target-leaf-modules",
        default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj",
    )
    parser.add_argument("--learning-rate", type=float, default=5e-6)
    parser.add_argument("--num-train-epochs", type=int, default=2)
    parser.add_argument("--per-device-train-batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=4)
    parser.add_argument("--dataloader-drop-last", type=parse_bool, default=False)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--bf16", type=parse_bool, default=True)
    parser.add_argument("--gradient-checkpointing", type=parse_bool, default=True)
    parser.add_argument(
        "--attention-implementation",
        choices=["flash_attention_2"],
        default="flash_attention_2",
    )
    parser.add_argument("--save-steps", type=int, default=50)
    parser.add_argument("--logging-steps", type=int, default=1)
    parser.add_argument("--evaluation-strategy", choices=["no"], default="no")
    parser.add_argument("--load-best-model-at-end", type=parse_bool, default=False)
    parser.add_argument("--deepspeed", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--resume-from-checkpoint")
    parser.add_argument("--resume-tag")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--local-rank", type=int, default=-1)
    args = parser.parse_args()

    if args.compression_method == "none" and args.retained_ratio != 1.0:
        parser.error("Full-token SFT requires --retained-ratio 1.0")
    if args.per_device_train_batch_size != 1:
        parser.error("SFT requires per-device train batch size 1")
    if args.dataloader_drop_last:
        parser.error("SFT requires dataloader-drop-last false")
    if args.load_best_model_at_end:
        parser.error("SFT does not load a best checkpoint")
    if args.max_assistant_length <= 0:
        parser.error("--max-assistant-length must be positive")
    return args


if __name__ == "__main__":
    run_sft_training(parse_args())
