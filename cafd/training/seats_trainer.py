import hashlib
import json
import math
import os
import random
import time
from pathlib import Path

import deepspeed
import numpy as np
import peft
import torch
import torch.distributed as dist
import transformers
from moviepy import VideoFileClip
from peft import LoraConfig, TaskType, get_peft_model
from qwen_omni_utils import process_mm_info
from tqdm.auto import tqdm
from transformers import Qwen2_5OmniProcessor, get_linear_schedule_with_warmup

from cafd.models.qwen2_5_omni.modeling_qwen2_5_omni import (
    Qwen2_5OmniForConditionalGeneration,
)
from cafd.compressors.seats import get_recorded_seats_trace, seats as apply_seats, seats_runtime
from cafd.compressors.seats.ratio_decay_scheduler import block_wise_ratio_decay_schedule
from ..config import MediaSpec
from ..data.omnivideo import sha256_file
from ..data.prompts import build_student_conversation, build_teacher_conversation
from .ema import EMATeacher
from .jsd import generalized_jsd_loss


PROMPT_VERSION = "avqa_opsd_v1"
BASE_MODEL_ID = "Qwen/Qwen2.5-Omni-7B"


def load_jsonl(path):
    with Path(path).open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def build_epoch_microbatches(num_samples, world_size, seed, epoch):
    indices = list(range(num_samples))
    random.Random(seed + epoch).shuffle(indices)
    return [
        indices[start : start + world_size]
        + [None] * (world_size - len(indices[start : start + world_size]))
        for start in range(0, num_samples, world_size)
    ]


def group_microbatches(microbatches, gradient_accumulation_steps):
    return [
        microbatches[start : start + gradient_accumulation_steps]
        for start in range(0, len(microbatches), gradient_accumulation_steps)
    ]


def append_completion(prompt_inputs, completion_ids):
    scoring_inputs = dict(prompt_inputs)
    scoring_inputs["input_ids"] = torch.cat(
        [prompt_inputs["input_ids"], completion_ids], dim=1
    )
    scoring_inputs["attention_mask"] = torch.cat(
        [prompt_inputs["attention_mask"], torch.ones_like(completion_ids)], dim=1
    )
    return scoring_inputs


def select_completion_logits(logits, completion_length):
    selected = logits[:, -(completion_length + 1) : -1, :]
    if selected.shape[1] != completion_length:
        raise RuntimeError("Completion-logit causal alignment failed")
    return selected


def summarize_trainable_parameters(model):
    trainable = [
        (name, parameter.numel())
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    ]
    total = sum(numel for _, numel in trainable)
    return {"tensor_count": len(trainable), "element_count": total, "parameters": trainable}


def capture_rng_state():
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(),
    }


def restore_rng_state(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    torch.cuda.set_rng_state(state["cuda"])


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)


def _sha256_text(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _canonical_config_sha256(config):
    return _sha256_text(json.dumps(config, sort_keys=True, separators=(",", ":")))


def _resolved_model_path(model_path):
    path = Path(model_path)
    return str(path.resolve()) if path.exists() else model_path


def build_experiment_config(
    args, world_size, total_training_steps, warmup_steps, deepspeed_config
):
    deepspeed_config = json.loads(json.dumps(deepspeed_config))
    config = {
        "base_model_id": BASE_MODEL_ID,
        "base_model_path": _resolved_model_path(args.model_path),
        "compression_spec_version": 1,
        "compression_method": args.compression_method,
        "seats_video_ratio": args.seats_video_ratio,
        "seats_audio_ratio": args.seats_audio_ratio,
        "encoder_ratio_scale": args.encoder_ratio_scale,
        "grid_in_window": args.grid_in_window,
        "sec_in_audio_window": args.sec_in_audio_window,
        "progressive_drop_layers": args.progressive_drop_layers,
        "late_block_layer": args.late_block_layer,
        "progressive_schedule": args.progressive_schedule,
        "inter_window_softmax_temp": args.inter_window_softmax_temp,
        "target_fps": args.target_fps,
        "max_num_frames": args.max_num_frames,
        "video_min_pixels": args.video_min_pixels,
        "video_max_pixels": args.video_max_pixels,
        "use_audio_in_video": args.use_audio_in_video,
        "prompt_version": PROMPT_VERSION,
        "prompt_sha256": sha256_file(
            Path(__file__).resolve().parents[1] / "data" / "prompts.py"
        ),
        "teacher_mode": "ema",
        "teacher_privileged_information": args.teacher_privileged_information,
        "teacher_full_tokens": True,
        "ema_decay": args.ema_decay,
        "jsd_beta": args.jsd_beta,
        "distill_temperature": args.distill_temperature,
        "pointwise_divergence_clip": args.pointwise_divergence_clip,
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
        "rollout_temperature": args.rollout_temperature,
        "rollout_top_p": args.rollout_top_p,
        "rollout_top_k": args.rollout_top_k,
        "max_completion_length": args.max_completion_length,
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
    if not getattr(args, "enable_pointwise_divergence_clipping", True):
        config["pointwise_divergence_clipping_enabled"] = False
    return config


def load_exact_trainable_state(src, dst):
    expected = {
        name for name, parameter in dst.named_parameters() if parameter.requires_grad
    }
    actual = set(src)
    if actual != expected:
        raise RuntimeError(
            "Checkpoint trainable-state mismatch: "
            f"missing={sorted(expected - actual)}, unexpected={sorted(actual - expected)}"
        )
    incompatible = dst.load_state_dict(src, strict=False)
    expected_missing = set(dst.state_dict()) - actual
    if set(incompatible.missing_keys) != expected_missing or incompatible.unexpected_keys:
        raise RuntimeError(
            "Checkpoint trainable-state load failed: "
            f"missing={sorted(incompatible.missing_keys)}, "
            f"unexpected={sorted(incompatible.unexpected_keys)}"
        )


def _set_audio_max_seconds(processor, max_audio_seconds):
    feature_extractor = processor.feature_extractor
    sampling_rate = feature_extractor.sampling_rate
    hop_length = feature_extractor.hop_length
    num_samples = int(math.ceil(max_audio_seconds * sampling_rate / hop_length) * hop_length)
    feature_extractor.chunk_length = float(num_samples / sampling_rate)
    feature_extractor.n_samples = num_samples
    feature_extractor.nb_max_frames = num_samples // hop_length


def _audio_duration_seconds(audios, sampling_rate):
    if audios is None or len(audios) == 0:
        return 0.0
    return max(len(audio) / sampling_rate for audio in audios)


def _move_inputs(inputs, device, dtype):
    return {
        key: value.to(device=device, dtype=dtype if value.is_floating_point() else None)
        if torch.is_tensor(value)
        else value
        for key, value in inputs.items()
    }


def _base_thinker(model):
    return model.get_base_model() if hasattr(model, "get_base_model") else model


def _zero_trainable_loss(model):
    terms = [parameter.reshape(-1)[0].float() * 0.0 for parameter in model.parameters() if parameter.requires_grad]
    return torch.stack(terms).sum()


def _mean_sampled_token_log_probability(logits, token_ids):
    logits = logits.detach().float()
    selected = logits.gather(1, token_ids.reshape(-1, 1)).squeeze(1)
    return (selected - torch.logsumexp(logits, dim=-1)).mean()


class OPSDTrainer:
    def __init__(
        self,
        args,
        engine,
        processor,
        ema,
        train_rows,
        experiment_config,
    ):
        self.args = args
        self.engine = engine
        self.processor = processor
        self.ema = ema
        self.train_rows = train_rows
        self.experiment_config = experiment_config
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
        student_conversation = build_student_conversation(sample, self.media)
        student_text = self.processor.apply_chat_template(
            student_conversation, add_generation_prompt=True, tokenize=False
        )
        use_audio = self._use_audio(str(sample["video_path"]))
        audios, images, videos, video_kwargs = process_mm_info(
            student_conversation,
            use_audio_in_video=use_audio,
            return_video_kwargs=True,
        )
        video_sample_fps = video_kwargs["fps"][0]
        audio_seconds = _audio_duration_seconds(
            audios, self.processor.feature_extractor.sampling_rate
        )
        _set_audio_max_seconds(self.processor, audio_seconds)
        self.base_thinker.nframes = int(videos[0].shape[0])

        processor_kwargs = {
            "audio": audios,
            "images": images,
            "videos": videos,
            "return_tensors": "pt",
            "padding": True,
            "use_audio_in_video": use_audio,
            "fps": video_sample_fps,
        }
        student_inputs = _move_inputs(
            self.processor(text=student_text, **processor_kwargs), self.device, self.dtype
        )
        teacher_inputs = student_inputs
        if self.args.teacher_privileged_information:
            teacher_conversation = build_teacher_conversation(sample, self.media)
            teacher_text = self.processor.apply_chat_template(
                teacher_conversation, add_generation_prompt=True, tokenize=False
            )
            teacher_inputs = _move_inputs(
                self.processor(text=teacher_text, **processor_kwargs), self.device, self.dtype
            )
        return student_inputs, teacher_inputs, use_audio

    def _check_prompt_lengths(self, student_inputs, teacher_inputs):
        student_length = int(student_inputs["attention_mask"].sum().item())
        teacher_length = int(teacher_inputs["attention_mask"].sum().item())
        reserve = self.args.max_completion_length
        if student_length + reserve > self.context_length:
            raise RuntimeError(
                "Student prompt cannot reserve the configured completion length"
            )
        if teacher_length + reserve > self.context_length:
            raise RuntimeError(
                "Teacher prompt cannot reserve the configured completion length"
            )
        return student_length, teacher_length

    def _rollout(self, student_inputs, use_audio):
        self.engine.module.eval()
        self.base_thinker._token_stats = {}
        torch.cuda.reset_peak_memory_stats(self.device)
        with torch.no_grad(), seats_runtime(self.base_thinker, "record"):
            generated_ids = self.engine.module.generate(
                **student_inputs,
                do_sample=True,
                temperature=self.args.rollout_temperature,
                top_p=self.args.rollout_top_p,
                top_k=self.args.rollout_top_k,
                max_new_tokens=self.args.max_completion_length,
                stop_strings=["</answer>"],
                tokenizer=self.processor.tokenizer,
                use_audio_in_video=use_audio,
                use_cache=True,
                completion_logits_length=1,
            )
        trace = get_recorded_seats_trace(self.base_thinker)
        prompt_width = student_inputs["input_ids"].shape[1]
        completion_ids = generated_ids[:, prompt_width:].detach()
        if completion_ids.shape[1] == 0:
            raise RuntimeError("Student rollout generated an empty completion")
        forbidden = (completion_ids == self.base_thinker.config.audio_token_id) | (
            completion_ids == self.base_thinker.config.video_token_id
        )
        if bool(forbidden.any()):
            raise RuntimeError("Student completion contains a compressible media placeholder token")
        return (
            completion_ids,
            trace,
            dict(self.base_thinker._token_stats),
            torch.cuda.max_memory_allocated(self.device) / 1024**3,
        )

    def _student_rescore(
        self, student_inputs, completion_ids, trace, use_audio
    ):
        completion_length = int(completion_ids.shape[1])
        prompt_width = int(student_inputs["input_ids"].shape[1])
        prompt_cache_position = torch.arange(
            prompt_width, device=self.device, dtype=torch.long
        )

        prompt_kwargs = dict(student_inputs)
        prompt_kwargs["cache_position"] = prompt_cache_position
        with seats_runtime(self.base_thinker, "replay", trace):
            prompt_output = self.engine(
                **prompt_kwargs,
                use_audio_in_video=use_audio,
                use_cache=True,
                return_dict=True,
                completion_logits_length=1,
            )
        y1_logits = prompt_output.logits[:, -1:, :]
        prompt_cache_length = int(
            prompt_output.past_key_values.get_seq_length()
        )
        expected_cache_length = int(trace["final_prompt_sequence_length"])
        if prompt_cache_length != expected_cache_length:
            raise RuntimeError(
                "SEATS replay cache-length mismatch: "
                f"expected {expected_cache_length}, got {prompt_cache_length}"
            )

        if completion_length == 1:
            return y1_logits

        chunk_ids = completion_ids[:, :-1]
        chunk_attention_mask = torch.cat(
            [student_inputs["attention_mask"], torch.ones_like(chunk_ids)], dim=1
        )
        chunk_cache_position = torch.arange(
            prompt_width,
            prompt_width + chunk_ids.shape[1],
            device=self.device,
            dtype=torch.long,
        )
        chunk_output = self.engine(
            input_ids=chunk_ids,
            attention_mask=chunk_attention_mask,
            past_key_values=prompt_output.past_key_values,
            cache_position=chunk_cache_position,
            use_audio_in_video=use_audio,
            use_cache=True,
            return_dict=True,
            completion_logits_length=chunk_ids.shape[1],
        )
        remaining_logits = chunk_output.logits
        if remaining_logits.shape[1] != completion_length - 1:
            raise RuntimeError("Student completion chunk has the wrong logit length")
        return torch.cat([y1_logits, remaining_logits], dim=1)

    def _termination(self, completion_ids):
        text = self.processor.tokenizer.decode(
            completion_ids[0], skip_special_tokens=False
        )
        eos_token_ids = self.base_thinker.generation_config.eos_token_id
        if isinstance(eos_token_ids, int):
            eos_token_ids = [eos_token_ids]
        if "</answer>" in text:
            return "answer_tag", 0.0
        if eos_token_ids and int(completion_ids[0, -1]) in eos_token_ids:
            return "eos", 1.0
        return "max_length", 1.0

    def train_sample(self, sample):
        student_inputs, teacher_inputs, use_audio = self._prepare_sample(sample)
        student_prompt_length, teacher_prompt_length = self._check_prompt_lengths(
            student_inputs, teacher_inputs
        )
        completion_ids, rollout_trace, rollout_stats, rollout_peak = self._rollout(
            student_inputs, use_audio
        )
        completion_length = int(completion_ids.shape[1])
        if student_prompt_length + completion_length > self.context_length:
            raise RuntimeError("Compressed student scoring sequence exceeds model context")
        if teacher_prompt_length + completion_length > self.context_length:
            raise RuntimeError("Teacher scoring sequence exceeds model context")

        teacher_scoring_inputs = append_completion(teacher_inputs, completion_ids)
        self.engine.module.eval()
        torch.cuda.reset_peak_memory_stats(self.device)
        with (
            self.ema.apply(self.engine.module),
            torch.no_grad(),
            seats_runtime(self.base_thinker, "disabled"),
        ):
            teacher_output = self.engine.module(
                **teacher_scoring_inputs,
                use_audio_in_video=use_audio,
                use_cache=False,
                return_dict=True,
                completion_logits_length=completion_length + 1,
            )
            teacher_logits = select_completion_logits(
                teacher_output.logits, completion_length
            ).detach().contiguous()
        teacher_peak = torch.cuda.max_memory_allocated(self.device) / 1024**3
        del teacher_output, teacher_scoring_inputs, teacher_inputs

        self.engine.module.train()
        self.base_thinker._token_stats = {}
        torch.cuda.reset_peak_memory_stats(self.device)
        student_logits = self._student_rescore(
            student_inputs,
            completion_ids,
            rollout_trace,
            use_audio,
        )
        scoring_stats = dict(self.base_thinker._token_stats)
        for key in ("num_av_before", "num_av_after"):
            if rollout_stats.get(key) != scoring_stats.get(key):
                raise RuntimeError(f"Rollout/scoring SEATS mismatch for {key}")

        pointwise_clip = (
            self.args.pointwise_divergence_clip
            if getattr(self.args, "enable_pointwise_divergence_clipping", True)
            else None
        )
        loss, divergence_metrics = generalized_jsd_loss(
            student_logits.reshape(-1, student_logits.shape[-1]),
            teacher_logits.reshape(-1, teacher_logits.shape[-1]),
            beta=self.args.jsd_beta,
            temperature=self.args.distill_temperature,
            pointwise_clip=pointwise_clip,
        )
        if not bool(torch.isfinite(loss)):
            raise RuntimeError("Non-finite JSD loss")
        student_logp = _mean_sampled_token_log_probability(
            student_logits.reshape(-1, student_logits.shape[-1]), completion_ids
        )
        teacher_logp = _mean_sampled_token_log_probability(
            teacher_logits.reshape(-1, teacher_logits.shape[-1]), completion_ids
        )
        termination_reason, missing_answer = self._termination(completion_ids)
        metrics = {
            "loss": float(loss.detach()),
            "unclipped_divergence": float(
                divergence_metrics["unclipped_divergence_mean"]
            ),
            "clipped_divergence": float(
                divergence_metrics["clipped_divergence_mean"]
            ),
            "completion_length": float(completion_length),
            "missing_answer_tag": missing_answer,
            "sampled_token_logprob_difference": float(student_logp - teacher_logp),
            "num_av_before": float(scoring_stats["num_av_before"]),
            "num_av_after": float(scoring_stats["num_av_after"]),
            "compression_time_ms": float(
                scoring_stats["pre_llm_compression_time_ms"]
                + scoring_stats["inner_llm_compression_time_ms"]
            ),
            "student_memory_peak_gb": max(
                rollout_peak,
                torch.cuda.max_memory_allocated(self.device) / 1024**3,
            ),
            "teacher_memory_peak_gb": teacher_peak,
            "termination_answer_tag": float(termination_reason == "answer_tag"),
            "termination_eos": float(termination_reason == "eos"),
            "termination_max_length": float(termination_reason == "max_length"),
        }
        del (
            student_logits,
            teacher_logits,
            student_inputs,
            completion_ids,
        )
        return loss, metrics

    def _gather_rng_states(self):
        states = [None for _ in range(self.world_size)]
        dist.all_gather_object(states, capture_rng_state())
        return states

    def save_checkpoint(self, tag, next_epoch, next_group):
        rng_states = self._gather_rng_states()
        client_state = {
            "trainer_state": {
                "next_epoch": next_epoch,
                "next_group": next_group,
                "global_step": self.engine.global_steps,
            },
            "rng_states": rng_states,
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
            torch.save(self.ema.state_dict(), tag_dir / "ema.pt")
            with (tag_dir / "experiment_config.json").open("w", encoding="utf-8") as handle:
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
        ema_state = torch.load(tag_dir / "ema.pt", map_location="cpu", weights_only=False)
        self.ema.load_state_dict(ema_state, self.engine.module)
        trainer_state = client_state["trainer_state"]
        if int(trainer_state["global_step"]) != self.engine.global_steps:
            raise RuntimeError("DeepSpeed and trainer checkpoint steps differ")
        if self.ema.num_updates != self.engine.global_steps:
            raise RuntimeError("EMA and optimizer checkpoint steps differ")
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
        if next_epoch == self.args.num_train_epochs:
            valid_group = next_group == 0
        else:
            valid_group = 0 <= next_group < groups_per_epoch
        expected_step = next_epoch * groups_per_epoch + next_group
        if not valid_group or expected_step != self.engine.global_steps:
            raise RuntimeError("Checkpoint data position and optimizer step differ")
        if self.engine.global_steps > self.experiment_config["total_training_steps"]:
            raise RuntimeError("Checkpoint step exceeds the training schedule")
        self.start_epoch = next_epoch
        self.start_group = next_group
        restore_rng_state(rng_states[self.rank])

    def _reduce_group_metrics(
        self, local_sums, local_count, local_memory_peaks, optimizer_peak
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
        memory_keys = [
            "student_memory_peak_gb",
            "teacher_memory_peak_gb",
        ]
        memory = torch.tensor(
            [local_memory_peaks[key] for key in memory_keys]
            + [optimizer_peak],
            dtype=torch.float64,
            device=self.device,
        )
        dist.all_reduce(memory, op=dist.ReduceOp.MAX)
        for index, key in enumerate(memory_keys):
            reduced[key] = float(memory[index].item())
        reduced["optimizer_memory_peak_gb"] = float(memory[-1].item())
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
            desc="Training",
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
                        "unclipped_divergence",
                        "clipped_divergence",
                        "completion_length",
                        "missing_answer_tag",
                        "sampled_token_logprob_difference",
                        "num_av_before",
                        "num_av_after",
                        "compression_time_ms",
                        "termination_answer_tag",
                        "termination_eos",
                        "termination_max_length",
                    )
                }
                local_count = 0.0
                local_memory_peaks = {
                    "student_memory_peak_gb": 0.0,
                    "teacher_memory_peak_gb": 0.0,
                }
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
                        raise RuntimeError("Distributed sample failure: " + " | ".join(failures))

                    self.engine.backward(loss * loss_scale)
                    if metrics is not None:
                        metrics["student_memory_peak_gb"] = max(
                            metrics["student_memory_peak_gb"],
                            torch.cuda.max_memory_allocated(self.device) / 1024**3,
                        )
                        for key, value in metrics.items():
                            if key in local_memory_peaks:
                                local_memory_peaks[key] = max(
                                    local_memory_peaks[key], value
                                )
                            else:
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
                        self.ema.update(self.engine.module)
                    torch.cuda.empty_cache()

                record = self._reduce_group_metrics(
                    local_sums, local_count, local_memory_peaks, optimizer_peak
                )
                record.update(
                    {
                        "step": self.engine.global_steps,
                        "epoch": epoch + 1,
                        "learning_rate": float(self.engine.get_lr()[0]),
                        "ema_update_count": self.ema.num_updates,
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


def _resolved_deepspeed_config(args, world_size):
    with Path(args.deepspeed).open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    config["bf16"]["enabled"] = args.bf16
    config["gradient_accumulation_steps"] = args.gradient_accumulation_steps
    config["train_micro_batch_size_per_gpu"] = args.per_device_train_batch_size
    config["train_batch_size"] = (
        world_size
        * args.per_device_train_batch_size
        * args.gradient_accumulation_steps
    )
    config["gradient_clipping"] = args.max_grad_norm
    return config


def _total_training_steps(args, num_rows, world_size):
    steps_per_epoch = math.ceil(
        num_rows
        / (
            world_size
            * args.per_device_train_batch_size
            * args.gradient_accumulation_steps
        )
    )
    scheduled = steps_per_epoch * args.num_train_epochs
    return min(scheduled, args.max_steps) if args.max_steps > 0 else scheduled


def configure_seats(full_model, args):
    inner_llm_config = block_wise_ratio_decay_schedule(
        pretrained=BASE_MODEL_ID,
        video_ratio=args.seats_video_ratio,
        audio_ratio=args.seats_audio_ratio,
        video_encoder_ratio=args.seats_video_ratio * args.encoder_ratio_scale,
        audio_encoder_ratio=args.seats_audio_ratio * args.encoder_ratio_scale,
        progressive_drop_layers=args.progressive_drop_layers,
        late_block_layer=args.late_block_layer,
        progressive_schedule=args.progressive_schedule,
    )
    apply_seats(
        full_model,
        video_ratio=args.seats_video_ratio,
        audio_ratio=args.seats_audio_ratio,
        video_encoder_ratio=inner_llm_config["video_encoder_ratio"],
        audio_encoder_ratio=inner_llm_config["audio_encoder_ratio"],
        grid_in_window=args.grid_in_window,
        sec_in_audio_window=args.sec_in_audio_window,
        drop_layers=inner_llm_config["drop_layers"] or [],
        video_inner_progressive_ratio_list=inner_llm_config[
            "video_inner_progressive_ratio_list"
        ],
        audio_inner_progressive_ratio_list=inner_llm_config[
            "audio_inner_progressive_ratio_list"
        ],
        inter_window_softmax_temp=args.inter_window_softmax_temp,
        late_block_layer=args.late_block_layer,
    )


def run_training(args):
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
        with (output_dir / "experiment_config.json").open("w", encoding="utf-8") as handle:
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
    configure_seats(full_model, args)
    full_model.disable_talker()
    thinker = full_model.thinker
    full_model.thinker = None
    del full_model

    target_leaves = args.lora_target_leaf_modules.split(",")
    target_modules = [name for name, _ in thinker.named_modules()
                      if name.startswith("model.layers.") and name.rsplit(".", 1)[-1] in target_leaves]
    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
        target_modules=target_modules,
    )
    thinker = get_peft_model(thinker, lora_config)
    thinker.config.use_cache = True
    trainable_audit = summarize_trainable_parameters(thinker)
    if rank == 0:
        with (output_dir / "trainable_parameters.json").open("w", encoding="utf-8") as handle:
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
    ema = EMATeacher(engine.module, decay=args.ema_decay)
    set_seed(args.seed + rank)

    trainer = OPSDTrainer(
        args=args,
        engine=engine,
        processor=processor,
        ema=ema,
        train_rows=train_rows,
        experiment_config=experiment_config,
    )
    if args.resume_from_checkpoint is not None:
        tag = args.resume_tag
        if tag is None:
            tag = (Path(args.resume_from_checkpoint) / "latest").read_text().strip()
        trainer.load_checkpoint(args.resume_from_checkpoint, tag)
    trainer.train()
    dist.destroy_process_group()
