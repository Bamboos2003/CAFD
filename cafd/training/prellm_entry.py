import argparse
import math


from cafd.training.prellm_trainer import run_training


def parse_bool(value):
    if value == "true":
        return True
    if value == "false":
        return False
    raise argparse.ArgumentTypeError("expected true or false")


def parse_binary_bool(value):
    if value == "1":
        return True
    if value == "0":
        return False
    raise argparse.ArgumentTypeError("expected 0 or 1")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--train-manifest", required=True)
    parser.add_argument("--video-dir", required=True)
    parser.add_argument(
        "--compression-method",
        choices=["uniform", "divprune", "divprune_merge_weighted", "omnizip"],
        required=True,
    )
    parser.add_argument("--retained-ratio", type=float, required=True)
    parser.add_argument("--target-fps", type=float, default=2.0)
    parser.add_argument("--max-num-frames", type=int, default=128)
    parser.add_argument("--video-min-pixels", type=int, default=100352)
    parser.add_argument("--video-max-pixels", type=int, default=100352)
    parser.add_argument("--use-audio-in-video", choices=["auto", "true", "false"], default="auto")
    parser.add_argument("--divprune-window-mode", choices=["global"], default="global")
    parser.add_argument("--divprune-av-group-mode", choices=["separate"], default="separate")
    parser.add_argument("--divprune-base-audio-retained-ratio", type=float, default=0.65)
    parser.add_argument("--divprune-base-video-retained-ratio", type=float, default=0.30)
    parser.add_argument("--merge-anchor-weight", type=float, default=0.7)
    parser.add_argument("--omnizip-audio-favored-multiplier", type=float, default=3.0)
    parser.add_argument("--omnizip-contextual-to-video-ratio", type=float, default=0.2)
    parser.add_argument("--omnizip-g", type=int, default=3)
    parser.add_argument(
        "--teacher-privileged-information", type=parse_binary_bool, default=True
    )
    parser.add_argument("--ema-decay", type=float, default=0.999)
    parser.add_argument("--jsd-beta", type=float, default=0.5)
    parser.add_argument("--distill-temperature", type=float, default=1.0)
    parser.add_argument(
        "--enable-pointwise-divergence-clipping",
        type=parse_binary_bool,
        default=True,
    )
    parser.add_argument("--pointwise-divergence-clip", type=float, default=0.05)
    parser.add_argument("--max-completion-length", type=int, default=512)
    parser.add_argument("--rollout-temperature", type=float, default=1.0)
    parser.add_argument("--rollout-top-p", type=float, default=1.0)
    parser.add_argument("--rollout-top-k", type=int, default=20)
    parser.add_argument("--lora-r", type=int, default=64)
    parser.add_argument("--lora-alpha", type=int, default=128)
    parser.add_argument("--lora-dropout", type=float, default=0.0)
    parser.add_argument("--lora-target-scope", choices=["thinker_text_decoder"], default="thinker_text_decoder")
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
    parser.add_argument("--attention-implementation", choices=["flash_attention_2"], default="flash_attention_2")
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

    if args.per_device_train_batch_size != 1:
        parser.error("V1 requires per-device train batch size 1")
    if args.dataloader_drop_last:
        parser.error("V1 requires dataloader-drop-last false")
    if args.load_best_model_at_end:
        parser.error("V1 does not load a best checkpoint")
    if (
        args.pointwise_divergence_clip <= 0.0
        or not math.isfinite(args.pointwise_divergence_clip)
    ):
        parser.error("pointwise-divergence-clip must be positive")
    if args.omnizip_audio_favored_multiplier <= 0.0:
        parser.error("omnizip-audio-favored-multiplier must be positive")
    if args.omnizip_contextual_to_video_ratio < 0.0:
        parser.error("omnizip-contextual-to-video-ratio must be non-negative")
    if args.omnizip_g < 0:
        parser.error("omnizip-g must be non-negative")
    return args


if __name__ == "__main__":
    run_training(parse_args())
