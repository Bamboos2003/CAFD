import json
import math
import os
from pathlib import Path

import deepspeed
import peft
import torch
import torch.distributed as dist
import torch.nn.functional as F
import transformers
from moviepy import VideoFileClip
from peft import LoraConfig, TaskType, get_peft_model
from qwen_omni_utils import process_mm_info
from tqdm.auto import tqdm
from transformers import Qwen2_5OmniProcessor, get_linear_schedule_with_warmup

from ..models.prellm import Qwen2_5OmniForConditionalGeneration
from ..config import MediaSpec
from ..data.omnivideo import sha256_file
from ..data.prompts import build_student_conversation
from ..data.sft_prompts import PROMPT_VERSION as SFT_PROMPT_VERSION, build_sft_conversation
from .prellm_trainer import (
    BASE_MODEL_ID,
    _audio_duration_seconds,
    _base_thinker,
    _canonical_config_sha256,
    _compression_from_args,
    _move_inputs,
    _resolved_deepspeed_config,
    _resolved_model_path,
    _set_audio_max_seconds,
    _total_training_steps,
    _zero_trainable_loss,
    build_epoch_microbatches,
    capture_rng_state,
    group_microbatches,
    load_exact_trainable_state,
    load_jsonl,
    projected_compressed_prompt_length,
    restore_rng_state,
    select_completion_logits,
    set_seed,
    summarize_trainable_parameters,
)


def build_experiment_config(
    args, world_size, total_training_steps, warmup_steps, deepspeed_config
):
    deepspeed_config = json.loads(json.dumps(deepspeed_config))
    config = {
        "base_model_id": BASE_MODEL_ID,
        "base_model_path": _resolved_model_path(args.model_path),
        "compression_spec_version": 1,
        "compression_method": args.compression_method,
        "retained_ratio": args.retained_ratio,
        "target_fps": args.target_fps,
        "max_num_frames": args.max_num_frames,
        "video_min_pixels": args.video_min_pixels,
        "video_max_pixels": args.video_max_pixels,
        "use_audio_in_video": args.use_audio_in_video,
        "prompt_version": "avqa_opsd_v1",
        "prompt_sha256": sha256_file(
            Path(__file__).resolve().parents[1] / "data" / "prompts.py"
        ),
        "sft_prompt_version": SFT_PROMPT_VERSION,
        "sft_prompt_sha256": sha256_file(
            Path(__file__).resolve().parents[1] / "data" / "sft_prompts.py"
        ),
        "training_objective": "assistant_only_cross_entropy",
        "target_supervision": "analysis_connections_and_answer",
        "prompt_loss_masked": True,
        "assistant_termination_supervised": True,
        "max_assistant_length": args.max_assistant_length,
        "lora_rank": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "lora_dropout": args.lora_dropout,
        "lora_target_scope": args.lora_target_scope,
        "lora_target_leaf_modules": args.lora_target_leaf_modules,
        "seed": args.seed,
        "train_manifest": str(Path(args.train_manifest).resolve()),
        "train_manifest_sha256": sha256_file(Path(args.train_manifest)),
        "video_dir": str(Path(args.video_dir).resolve()),
        "learning_rate": args.learning_rate,
        "num_train_epochs": args.num_train_epochs,
        "max_steps": args.max_steps,
        "total_training_steps": total_training_steps,
        "warmup_steps": warmup_steps,
        "per_device_train_batch_size": args.per_device_train_batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "dataloader_drop_last": args.dataloader_drop_last,
        "world_size": world_size,
        "warmup_ratio": args.warmup_ratio,
        "max_grad_norm": args.max_grad_norm,
        "bf16": args.bf16,
        "gradient_checkpointing": args.gradient_checkpointing,
        "attention_implementation": args.attention_implementation,
        "flash_attention_deterministic": os.environ.get(
            "FLASH_ATTENTION_DETERMINISTIC", "0"
        )
        == "1",
        "nccl_proto": os.environ.get("NCCL_PROTO"),
        "save_steps": args.save_steps,
        "logging_steps": args.logging_steps,
        "evaluation_strategy": args.evaluation_strategy,
        "load_best_model_at_end": args.load_best_model_at_end,
        "deepspeed_config": deepspeed_config,
        "deepspeed_config_sha256": _canonical_config_sha256(deepspeed_config),
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "peft_version": peft.__version__,
        "deepspeed_version": deepspeed.__version__,
    }
    config.update(
        {
            "divprune_window_mode": args.divprune_window_mode,
            "divprune_av_group_mode": args.divprune_av_group_mode,
            "divprune_base_audio_retained_ratio": args.divprune_base_audio_retained_ratio,
            "divprune_base_video_retained_ratio": args.divprune_base_video_retained_ratio,
        }
    )
    if args.compression_method == "divprune_merge_weighted":
        config["merge_anchor_weight"] = args.merge_anchor_weight
    if args.compression_method == "omnizip":
        config.update(
            omnizip_audio_favored_multiplier=args.omnizip_audio_favored_multiplier,
            omnizip_contextual_to_video_ratio=args.omnizip_contextual_to_video_ratio,
            omnizip_g=args.omnizip_g,
        )
    return config


def assistant_suffix_token_ids(tokenizer, prompt_text, full_text):
    if not full_text.startswith(prompt_text):
        raise RuntimeError("SFT chat template does not preserve the generation prompt prefix")
    suffix_text = full_text[len(prompt_text) :]
    target_ids = tokenizer(
        suffix_text, add_special_tokens=False, return_tensors="pt"
    )["input_ids"]
    if target_ids.shape[1] == 0:
        raise RuntimeError("SFT assistant target is empty")
    return suffix_text, target_ids


def assistant_cross_entropy(model_logits, target_ids):
    completion_length = int(target_ids.shape[1])
    logits = select_completion_logits(model_logits, completion_length)
    loss = F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]).float(), target_ids.reshape(-1)
    )
    accuracy = (logits.detach().argmax(dim=-1) == target_ids).float().mean()
    return loss, accuracy


def full_token_stats(input_ids, attention_mask, config):
    valid = attention_mask[0].bool()
    token_ids = input_ids[0]
    num_audio = int((valid & (token_ids == config.audio_token_id)).sum().item())
    num_video = int((valid & (token_ids == config.video_token_id)).sum().item())
    num_av = num_audio + num_video
    return {
        "compression_method": "none",
        "requested_retained_ratio": 1.0,
        "num_audio_before": num_audio,
        "num_video_before": num_video,
        "num_av_before": num_av,
        "target_av_keep": num_av,
        "num_audio_after": num_audio,
        "num_video_after": num_video,
        "num_av_after": num_av,
        "actual_retained_ratio": 1.0,
        "pre_llm_compression_time_ms": 0.0,
    }


class SFTTrainer:
    def __init__(
        self,
        args,
        engine,
        processor,
        train_rows,
        experiment_config,
        compression,
    ):
        self.args = args
        self.engine = engine
        self.processor = processor
        self.train_rows = train_rows
        self.experiment_config = experiment_config
        self.compression = compression
        self.rank = dist.get_rank()
        self.world_size = dist.get_world_size()
        self.device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
        self.dtype = next(engine.module.parameters()).dtype
        self.base_thinker = _base_thinker(engine.module)
        self.context_length = int(
            self.base_thinker.config.get_text_config().max_position_embeddings
        )
        self.media = MediaSpec(
            target_fps=args.target_fps,
            max_num_frames=args.max_num_frames,
            video_min_pixels=args.video_min_pixels,
            video_max_pixels=args.video_max_pixels,
            use_audio_in_video=args.use_audio_in_video,
        )
        self.output_dir = Path(args.output_dir)
        self.checkpoint_dir = self.output_dir / "checkpoints"
        self.audio_cache = {}
        self.start_epoch = 0
        self.start_group = 0

    def _use_audio(self, video_path):
        if self.args.use_audio_in_video != "auto":
            return self.args.use_audio_in_video == "true"
        if video_path not in self.audio_cache:
            clip = VideoFileClip(video_path)
            try:
                self.audio_cache[video_path] = clip.audio is not None
            finally:
                clip.close()
        return self.audio_cache[video_path]

    def _prepare_sample(self, sample):
        prompt_conversation = build_student_conversation(sample, self.media)
        full_conversation = build_sft_conversation(sample, self.media)
        prompt_text = self.processor.apply_chat_template(
            prompt_conversation, add_generation_prompt=True, tokenize=False
        )
        full_text = self.processor.apply_chat_template(
            full_conversation, add_generation_prompt=False, tokenize=False
        )
        _, target_ids = assistant_suffix_token_ids(
            self.processor.tokenizer, prompt_text, full_text
        )
        target_length = int(target_ids.shape[1])
        if target_length > self.args.max_assistant_length:
            raise RuntimeError(
                f"SFT assistant target has {target_length} tokens, exceeding "
                f"--max-assistant-length {self.args.max_assistant_length}"
            )

        use_audio = self._use_audio(str(sample["video_path"]))
        audios, images, videos, video_kwargs = process_mm_info(
            full_conversation,
            use_audio_in_video=use_audio,
            return_video_kwargs=True,
        )
        video_sample_fps = video_kwargs["fps"][0]
        audio_seconds = _audio_duration_seconds(
            audios, self.processor.feature_extractor.sampling_rate
        )
        _set_audio_max_seconds(self.processor, audio_seconds)
        self.base_thinker.nframes = int(videos[0].shape[0])

        inputs = self.processor(
            text=full_text,
            audio=audios,
            images=images,
            videos=videos,
            return_tensors="pt",
            padding=True,
            use_audio_in_video=use_audio,
            fps=video_sample_fps,
        )
        input_tail = inputs["input_ids"][:, -target_length:]
        if not torch.equal(input_tail.cpu(), target_ids):
            raise RuntimeError("SFT assistant target does not match the processed input tail")
        inputs = _move_inputs(inputs, self.device, self.dtype)
        target_ids = target_ids.to(self.device)

        compressed_length = projected_compressed_prompt_length(
            inputs["input_ids"],
            inputs["attention_mask"],
            self.base_thinker.config,
            self.args.retained_ratio,
        )
        if compressed_length > self.context_length:
            raise RuntimeError("Compressed SFT sequence exceeds model context")
        return inputs, target_ids, use_audio, compressed_length

    def train_sample(self, sample):
        inputs, target_ids, use_audio, compressed_length = self._prepare_sample(sample)
        target_length = int(target_ids.shape[1])
        self.engine.module.train()
        self.base_thinker.compression = self.compression
        self.base_thinker._token_stats = {}
        if self.compression is None:
            self.base_thinker._token_stats = full_token_stats(
                inputs["input_ids"],
                inputs["attention_mask"],
                self.base_thinker.config,
            )
        torch.cuda.reset_peak_memory_stats(self.device)
        output = self.engine.module(
            **inputs,
            use_audio_in_video=use_audio,
            use_cache=False,
            return_dict=True,
            completion_logits_length=target_length + 1,
        )
        loss, target_accuracy = assistant_cross_entropy(output.logits, target_ids)
        stats = dict(self.base_thinker._token_stats)
        metrics = {
            "loss": float(loss.detach()),
            "assistant_length": float(target_length),
            "compressed_sequence_length": float(compressed_length),
            "target_token_accuracy": float(target_accuracy),
            "num_av_before": float(stats["num_av_before"]),
            "num_av_after": float(stats["num_av_after"]),
            "compression_time_ms": float(stats["pre_llm_compression_time_ms"]),
            "model_memory_peak_gb": torch.cuda.max_memory_allocated(self.device)
            / 1024**3,
        }
        del output, inputs, target_ids
        return loss, metrics

    def _gather_rng_states(self):
        states = [None for _ in range(self.world_size)]
        dist.all_gather_object(states, capture_rng_state())
        return states

    def save_checkpoint(self, tag, next_epoch, next_group):
        client_state = {
            "trainer_state": {
                "next_epoch": next_epoch,
                "next_group": next_group,
                "global_step": self.engine.global_steps,
            },
            "rng_states": self._gather_rng_states(),
        }
        self.engine.save_checkpoint(
            str(self.checkpoint_dir),
            tag=tag,
            client_state=client_state,
            exclude_frozen_parameters=True,
        )
        tag_dir = self.checkpoint_dir / tag
        if self.rank == 0:
            self.engine.module.save_pretrained(
                tag_dir / "student_lora", safe_serialization=True
            )
            with (tag_dir / "experiment_config.json").open(
                "w", encoding="utf-8"
            ) as handle:
                json.dump(self.experiment_config, handle, indent=2, sort_keys=True)
        dist.barrier()

    def load_checkpoint(self, load_dir, tag):
        tag_dir = Path(load_dir) / tag
        load_path, client_state = self.engine.load_checkpoint(
            str(load_dir),
            tag=tag,
            load_module_strict=False,
            load_optimizer_states=True,
            load_lr_scheduler_states=True,
            custom_load_fn=load_exact_trainable_state,
        )
        if load_path is None:
            raise RuntimeError(f"DeepSpeed failed to load checkpoint {tag_dir}")
        trainer_state = client_state["trainer_state"]
        if int(trainer_state["global_step"]) != self.engine.global_steps:
            raise RuntimeError("DeepSpeed and trainer checkpoint steps differ")
        if self.engine.lr_scheduler.last_epoch != self.engine.global_steps:
            raise RuntimeError("Scheduler and optimizer checkpoint steps differ")
        if self.engine.skipped_steps != 0:
            raise RuntimeError("Checkpoint contains skipped optimizer steps")
        rng_states = client_state["rng_states"]
        if len(rng_states) != self.world_size:
            raise RuntimeError("Checkpoint RNG world size mismatch")
        next_epoch = int(trainer_state["next_epoch"])
        next_group = int(trainer_state["next_group"])
        groups_per_epoch = len(
            group_microbatches(
                build_epoch_microbatches(
                    len(self.train_rows), self.world_size, self.args.seed, 0
                ),
                self.args.gradient_accumulation_steps,
            )
        )
        if not 0 <= next_epoch <= self.args.num_train_epochs:
            raise RuntimeError("Checkpoint next epoch is out of range")
        valid_group = (
            next_group == 0
            if next_epoch == self.args.num_train_epochs
            else 0 <= next_group < groups_per_epoch
        )
        expected_step = next_epoch * groups_per_epoch + next_group
        if not valid_group or expected_step != self.engine.global_steps:
            raise RuntimeError("Checkpoint data position and optimizer step differ")
        if self.engine.global_steps > self.experiment_config["total_training_steps"]:
            raise RuntimeError("Checkpoint step exceeds the training schedule")
        self.start_epoch = next_epoch
        self.start_group = next_group
        restore_rng_state(rng_states[self.rank])

    def _reduce_group_metrics(
        self, local_sums, local_count, local_memory_peak, optimizer_peak
    ):
        keys = sorted(local_sums)
        values = torch.tensor(
            [local_sums[key] for key in keys] + [local_count],
            dtype=torch.float64,
            device=self.device,
        )
        dist.all_reduce(values, op=dist.ReduceOp.SUM)
        count = float(values[-1].item())
        reduced = {
            key: float(values[index].item()) / count
            for index, key in enumerate(keys)
        }
        memory = torch.tensor(
            [local_memory_peak, optimizer_peak],
            dtype=torch.float64,
            device=self.device,
        )
        dist.all_reduce(memory, op=dist.ReduceOp.MAX)
        reduced["model_memory_peak_gb"] = float(memory[0].item())
        reduced["optimizer_memory_peak_gb"] = float(memory[1].item())
        reduced["sample_count"] = int(count)
        return reduced

    def _write_log(self, record):
        if self.rank == 0:
            with (self.output_dir / "training_log.jsonl").open(
                "a", encoding="utf-8"
            ) as handle:
                handle.write(json.dumps(record, sort_keys=True) + "\n")
            tqdm.write(json.dumps(record, sort_keys=True))

    def train(self):
        last_saved_step = None
        next_epoch_after_step = self.start_epoch
        next_group_after_step = self.start_group
        progress = tqdm(
            total=self.experiment_config["total_training_steps"],
            initial=self.engine.global_steps,
            desc="SFT Training",
            unit="step",
            disable=self.rank != 0,
        )
        for epoch in range(self.start_epoch, self.args.num_train_epochs):
            microbatches = build_epoch_microbatches(
                len(self.train_rows), self.world_size, self.args.seed, epoch
            )
            groups = group_microbatches(
                microbatches, self.args.gradient_accumulation_steps
            )
            group_start = self.start_group if epoch == self.start_epoch else 0
            for group_index in range(group_start, len(groups)):
                if 0 < self.args.max_steps <= self.engine.global_steps:
                    break
                group = groups[group_index]
                real_samples = sum(
                    index is not None for microbatch in group for index in microbatch
                )
                loss_scale = (
                    self.world_size * self.args.gradient_accumulation_steps / real_samples
                )
                local_sums = {
                    key: 0.0
                    for key in (
                        "loss",
                        "assistant_length",
                        "compressed_sequence_length",
                        "target_token_accuracy",
                        "num_av_before",
                        "num_av_after",
                        "compression_time_ms",
                    )
                }
                local_count = 0.0
                local_memory_peak = 0.0
                optimizer_peak = 0.0

                for microbatch_index, rank_indices in enumerate(group):
                    boundary = microbatch_index == len(group) - 1
                    self.engine.set_gradient_accumulation_boundary(boundary)
                    sample_index = rank_indices[self.rank]
                    local_error = None
                    loss = None
                    metrics = None
                    try:
                        if sample_index is None:
                            loss = _zero_trainable_loss(self.engine.module)
                        else:
                            loss, metrics = self.train_sample(
                                self.train_rows[sample_index]
                            )
                    except Exception as error:
                        local_error = f"rank {self.rank}: {type(error).__name__}: {error}"
                    errors = [None for _ in range(self.world_size)]
                    dist.all_gather_object(errors, local_error)
                    failures = [error for error in errors if error is not None]
                    if failures:
                        raise RuntimeError(
                            "Distributed sample failure: " + " | ".join(failures)
                        )

                    self.engine.backward(loss * loss_scale)
                    if metrics is not None:
                        metrics["model_memory_peak_gb"] = max(
                            metrics["model_memory_peak_gb"],
                            torch.cuda.max_memory_allocated(self.device) / 1024**3,
                        )
                        local_memory_peak = max(
                            local_memory_peak, metrics.pop("model_memory_peak_gb")
                        )
                        for key, value in metrics.items():
                            local_sums[key] += value
                        local_count += 1.0
                    del loss, metrics

                    if boundary:
                        torch.cuda.reset_peak_memory_stats(self.device)
                    self.engine.step()
                    if boundary:
                        optimizer_peak = (
                            torch.cuda.max_memory_allocated(self.device) / 1024**3
                        )
                        if not self.engine.was_step_applied():
                            raise RuntimeError("Optimizer step was skipped")
                    torch.cuda.empty_cache()

                record = self._reduce_group_metrics(
                    local_sums, local_count, local_memory_peak, optimizer_peak
                )
                record.update(
                    {
                        "step": self.engine.global_steps,
                        "epoch": epoch + 1,
                        "learning_rate": float(self.engine.get_lr()[0]),
                        "skipped_step_count": int(self.engine.skipped_steps),
                    }
                )
                if self.engine.global_steps % self.args.logging_steps == 0:
                    self._write_log(record)
                progress.update(1)
                progress.set_postfix(
                    epoch=epoch + 1,
                    loss=f"{record['loss']:.6f}",
                    refresh=False,
                )

                if group_index + 1 < len(groups):
                    next_epoch, next_group = epoch, group_index + 1
                else:
                    next_epoch, next_group = epoch + 1, 0
                next_epoch_after_step = next_epoch
                next_group_after_step = next_group
                if self.engine.global_steps % self.args.save_steps == 0:
                    tag = f"global_step{self.engine.global_steps}"
                    self.save_checkpoint(tag, next_epoch, next_group)
                    last_saved_step = self.engine.global_steps

            self.start_group = 0
            if 0 < self.args.max_steps <= self.engine.global_steps:
                break

        progress.close()
        if last_saved_step != self.engine.global_steps:
            self.save_checkpoint(
                f"global_step{self.engine.global_steps}",
                next_epoch_after_step,
                next_group_after_step,
            )
        if self.rank == 0:
            final_adapter = self.output_dir / "final_adapter"
            self.engine.module.save_pretrained(final_adapter, safe_serialization=True)
            with (final_adapter / "experiment_config.json").open(
                "w", encoding="utf-8"
            ) as handle:
                json.dump(self.experiment_config, handle, indent=2, sort_keys=True)
        dist.barrier()


def run_sft_training(args):
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    deepspeed.init_distributed(dist_backend="nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    set_seed(args.seed)

    train_rows = load_jsonl(args.train_manifest)
    total_steps = _total_training_steps(args, len(train_rows), world_size)
    warmup_steps = math.ceil(args.warmup_ratio * total_steps)
    deepspeed_config = _resolved_deepspeed_config(args, world_size)
    experiment_config = build_experiment_config(
        args, world_size, total_steps, warmup_steps, deepspeed_config
    )
    output_dir = Path(args.output_dir)
    if rank == 0:
        output_dir.mkdir(parents=True, exist_ok=True)
        with (output_dir / "experiment_config.json").open(
            "w", encoding="utf-8"
        ) as handle:
            json.dump(experiment_config, handle, indent=2, sort_keys=True)
    dist.barrier(device_ids=[local_rank])

    processor = Qwen2_5OmniProcessor.from_pretrained(args.model_path)
    full_model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16 if args.bf16 else torch.float32,
        low_cpu_mem_usage=True,
        attn_implementation=args.attention_implementation,
        enable_audio_output=False,
    )
    full_model.disable_talker()
    thinker = full_model.thinker
    full_model.thinker = None
    del full_model

    target_leaves = args.lora_target_leaf_modules.split(",")
    target_modules = [name for name, _ in thinker.named_modules()
                      if name.startswith("model.layers.") and name.rsplit(".", 1)[-1] in target_leaves]
    thinker = get_peft_model(
        thinker,
        LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            bias="none",
            task_type=TaskType.CAUSAL_LM,
            target_modules=target_modules,
        ),
    )
    if args.gradient_checkpointing:
        thinker.enable_input_require_grads()
        thinker.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    thinker.config.use_cache = False
    trainable_audit = summarize_trainable_parameters(thinker)
    if rank == 0:
        with (output_dir / "trainable_parameters.json").open(
            "w", encoding="utf-8"
        ) as handle:
            json.dump(trainable_audit, handle, indent=2)

    trainable_parameters = [
        parameter for parameter in thinker.parameters() if parameter.requires_grad
    ]
    optimizer = torch.optim.AdamW(
        trainable_parameters, lr=args.learning_rate, weight_decay=0.0
    )
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )
    engine, _, _, _ = deepspeed.initialize(
        model=thinker,
        model_parameters=trainable_parameters,
        optimizer=optimizer,
        lr_scheduler=scheduler,
        config=deepspeed_config,
    )
    set_seed(args.seed + rank)

    trainer = SFTTrainer(
        args=args,
        engine=engine,
        processor=processor,
        train_rows=train_rows,
        experiment_config=experiment_config,
        compression=_compression_from_args(args),
    )
    if args.resume_from_checkpoint is not None:
        tag = args.resume_tag
        if tag is None:
            tag = (Path(args.resume_from_checkpoint) / "latest").read_text().strip()
        trainer.load_checkpoint(args.resume_from_checkpoint, tag)
    trainer.train()
    dist.destroy_process_group()
