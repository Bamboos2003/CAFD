import json
import os
import logging
import tqdm
import sys
import time
import torch
from moviepy import VideoFileClip
from typing import Dict
from transformers import Qwen2_5OmniProcessor
import argparse
import math
import random
import numpy as np
from peft import PeftModel
from cafd.evaluation.option_metrics import calculate_option_metrics
from cafd.evaluation.accuracy_metrics import calculate_accuracy
from cafd.evaluation.benchmark_adapters import load_benchmark
from cafd.evaluation.provenance import (
    finalize_evaluation_manifest,
    write_evaluation_manifest,
)

parser = argparse.ArgumentParser()
parser.add_argument(
    '--benchmark',
    choices=['worldsense', 'avut', 'dailyomni', 'videomme', 'omnivideobench'],
    required=True,
)
parser.add_argument('--model-path', type=str, required=True, help="Path or HuggingFace ID of the model")
parser.add_argument('--load-lora-separately', type=int, choices=[0, 1], default=0)
parser.add_argument('--adapter-path', type=str, default=None)
parser.add_argument('--data-path', type=str, required=True, help="Path to benchmark annotations")
parser.add_argument('--video-dir', type=str, required=True, help="Path used to resolve benchmark videos")
parser.add_argument('--seed', type=int, default=42, help='Random seed')
parser.add_argument('--target-fps', type=float, default=2.0)
parser.add_argument('--max-num-frames', type=int, default=128)
parser.add_argument('--video-min-pixels', type=int, default=100352)
parser.add_argument('--video-max-pixels', type=int, default=100352)
parser.add_argument('--use-audio-in-video', choices=['auto', 'true', 'false'], default='auto')
parser.add_argument(
    '--audio-max-seconds',
    type=float,
    default=None,
    help="Keep only the first N seconds of audio; omit for full audio.",
)
parser.add_argument(
    '--compression-method',
    choices=['none', 'uniform', 'divprune', 'divprune_merge_weighted', 'omnizip'],
    required=True,
)
parser.add_argument('--retained-ratio', type=float, default=None)
parser.add_argument('--divprune-window-mode', choices=['global'], default='global')
parser.add_argument('--divprune-av-group-mode', choices=['separate'], default='separate')
parser.add_argument('--divprune-base-audio-retained-ratio', type=float, default=0.65)
parser.add_argument('--divprune-base-video-retained-ratio', type=float, default=0.30)
parser.add_argument('--merge-anchor-weight', type=float, default=0.7)
parser.add_argument('--omnizip-audio-favored-multiplier', type=float, default=3.0)
parser.add_argument('--omnizip-contextual-to-video-ratio', type=float, default=0.2)
parser.add_argument('--omnizip-g', type=int, default=3)
parser.add_argument('--mini-test-num', type=int, default=None, help="If set, only test this number of samples (mini test).")
parser.add_argument('--sample-indices-file', type=str, default=None)
parser.add_argument('--device', type=str, default='cuda:0')
parser.add_argument('--log-path', type=str, required=True)
parser.add_argument('--run-name', type=str, required=True)
parser.add_argument('--resume', action='store_true', help='Resume an interrupted evaluation.')
parser.add_argument(
    '--quality-metrics',
    choices=['accuracy_only', 'option_logits'],
    default='accuracy_only',
)
from cafd.evaluation.evaluation_resume import prepare_evaluation_run

args = parser.parse_args()
if args.compression_method != 'none' and args.retained_ratio is None:
    parser.error('--retained-ratio is required for compressed evaluation')
if args.load_lora_separately and args.adapter_path is None:
    parser.error('--adapter-path is required when --load-lora-separately 1')
if args.audio_max_seconds is not None and args.audio_max_seconds <= 0:
    parser.error('--audio-max-seconds must be positive when provided')
MODEL_PATH = args.model_path
BENCHMARK = args.benchmark
LOAD_LORA_SEPARATELY = bool(args.load_lora_separately)
ADAPTER_PATH = args.adapter_path
DATA_PATH = args.data_path
VIDEO_DIR = args.video_dir
SEED = args.seed
TARGET_FPS = args.target_fps
MAX_NUM_FRAMES = args.max_num_frames
VIDEO_MIN_PIXELS = args.video_min_pixels
VIDEO_MAX_PIXELS = args.video_max_pixels
USE_AUDIO_IN_VIDEO_POLICY = args.use_audio_in_video
AUDIO_MAX_SECONDS = args.audio_max_seconds
COMPRESSION_METHOD = args.compression_method
RETAINED_RATIO = args.retained_ratio
MINI_TEST_NUM = args.mini_test_num
SAMPLE_INDICES_FILE = args.sample_indices_file
DEVICE_MAP = args.device
LOG_PATH = args.log_path
RUN_NAME = args.run_name
QUALITY_METRICS = args.quality_metrics


def set_global_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

set_global_seed(SEED)


from cafd.models.prellm import Qwen2_5OmniForConditionalGeneration
from cafd.config import (
    DivPruneCompressionSpec,
    DivPruneMergeWeightedCompressionSpec,
    OmniZipCompressionSpec,
    UniformCompressionSpec,
)

from qwen_omni_utils import process_mm_info
from cafd.evaluation.result_journal import ResultJournal
from cafd.evaluation.evaluation_subset import load_indexed_subset
from cafd.evaluation.strict_video_reader import (
    StrictVideoDecodeError,
    install_strict_decord_reader,
)

install_strict_decord_reader()


def _to_tflops(flops):
    return flops / 1e12 if flops is not None else None


def _get_text_flops_dims(config):
    D = int(config.hidden_size)
    I = int(config.intermediate_size)
    num_heads = int(config.num_attention_heads)
    num_kv_heads = int(config.num_key_value_heads)
    head_dim = int(getattr(config, "head_dim", None) or (D // num_heads))
    D_kv = num_kv_heads * head_dim
    V = int(config.vocab_size)
    return D, D_kv, I, V


def _compute_llm_layer_flops(N, D, D_kv, I):
    return int(
        2 * N * D * D
        + 2 * N * D * D_kv
        + 2 * N * N * D
        + 3 * N * D * I
    )


def compute_prefill_flops_stats(seq_len, text_config):
    D, D_kv, I, V = _get_text_flops_dims(text_config)
    num_layers = int(text_config.num_hidden_layers)
    layer_flops = _compute_llm_layer_flops(seq_len, D, D_kv, I)
    layers_flops = num_layers * layer_flops

    lm_head_flops = int(seq_len * D * V)
    total_flops = layers_flops + lm_head_flops
    return {
        "prefill_llm_layers_flops": layers_flops,
        "prefill_llm_layers_tflops": _to_tflops(layers_flops),
        "prefill_lm_head_N": int(seq_len),
        "prefill_lm_head_D": D,
        "prefill_lm_head_V": V,
        "prefill_lm_head_flops": lm_head_flops,
        "prefill_lm_head_tflops": _to_tflops(lm_head_flops),
        "prefill_total_flops": total_flops,
        "prefill_total_tflops": _to_tflops(total_flops),
    }

def set_audio_max_seconds(processor, max_audio_seconds: float):
    fe = processor.feature_extractor
    sr = fe.sampling_rate          # usually 16000
    hop = fe.hop_length            # usually 160

    # 对齐到 hop_length 的整数倍，避免 mel frame 边界不整齐
    n_samples = int(math.ceil(max_audio_seconds * sr / hop) * hop)

    fe.chunk_length = float(n_samples / sr)
    fe.n_samples = n_samples
    fe.nb_max_frames = n_samples // hop

    return {
        "chunk_length": fe.chunk_length,
        "n_samples": fe.n_samples,
        "nb_max_frames": fe.nb_max_frames,
    }


def get_audio_duration_seconds(audios, sampling_rate=16000):
    if audios is None or len(audios) == 0:
        return 0.0
    return max(len(a) / sampling_rate for a in audios)


def truncate_audios(audios, max_seconds, sampling_rate=16000):
    if audios is None or max_seconds is None:
        return audios
    max_samples = int(math.floor(max_seconds * sampling_rate))
    return [audio[:max_samples] for audio in audios]


# new
def generate_with_prefill_timer(model, inputs, generate_kwargs, device, debug_prefill=False):
    """
    Measure:
    - prefill_time_ms:
        backward-compatible alias, same as prefill_time_ms_wall
    - prefill_time_ms_wall:
        wall-clock time of the first long-sequence text-model forward
    - time_to_first_token_s:
        model.generate start to the end of the first decode forward
    - model_generate_latency_s:
        instrumented model.generate wall-clock time, including audio/vision encoder + rope + prefill + decode
    - peak GPU memory during model.generate
    """

    # Hook the text LLM, not the whole thinker.
    target_module = model.thinker.model
    original_forward = target_module.forward

    state = {
        "prefill_time_ms": None,
        "prefill_time_ms_wall": None,
        "time_to_first_token_s": None,
        "generate_start_s": None,
        "prefill_flops_stats": {},
        "num_text_model_forward_calls": 0,
        "debug_forward_shapes": [],
    }

    def get_seq_len(args, kwargs):
        input_ids = kwargs.get("input_ids", None)
        inputs_embeds = kwargs.get("inputs_embeds", None)

        if input_ids is None and len(args) > 0 and torch.is_tensor(args[0]):
            input_ids = args[0]

        if inputs_embeds is not None:
            return int(inputs_embeds.shape[1]), "inputs_embeds", tuple(inputs_embeds.shape)

        if input_ids is not None:
            return int(input_ids.shape[1]), "input_ids", tuple(input_ids.shape)

        return None, "unknown", None

    def timed_forward(*args, **kwargs):
        state["num_text_model_forward_calls"] += 1

        seq_len, input_kind, input_shape = get_seq_len(args, kwargs)

        if debug_prefill:
            past_key_values = kwargs.get("past_key_values", None)
            state["debug_forward_shapes"].append({
                "call_idx": state["num_text_model_forward_calls"],
                "seq_len": seq_len,
                "input_kind": input_kind,
                "input_shape": input_shape,
                "past_key_values_is_none": past_key_values is None,
            })

        is_prefill = (
            state["prefill_time_ms_wall"] is None
            and seq_len is not None
            and seq_len > 1
        )
        is_first_decode = (
            state["prefill_time_ms_wall"] is not None
            and state["time_to_first_token_s"] is None
            and seq_len == 1
        )

        # 保持原始版本的行为：每一次 forward 前都同步
        torch.cuda.synchronize(device)

        if is_prefill:
            wall_t0 = time.perf_counter()

            out = original_forward(*args, **kwargs)

            torch.cuda.synchronize(device)
            wall_ms = (time.perf_counter() - wall_t0) * 1000

            state["prefill_time_ms_wall"] = wall_ms
            state["prefill_flops_stats"] = compute_prefill_flops_stats(seq_len, target_module.config)

            return out

        out = original_forward(*args, **kwargs)

        # 保持原始版本的行为：decode forward 后也同步
        torch.cuda.synchronize(device)
        if is_first_decode and state["generate_start_s"] is not None:
            state["time_to_first_token_s"] = time.perf_counter() - state["generate_start_s"]

        return out

    target_module.forward = timed_forward

    try:
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

        state["generate_start_s"] = time.perf_counter()

        # This is still an instrumented generate latency because the forward hook
        # is active. Use it as generate/debug latency, not as a perfectly clean
        # plain model.generate latency.
        cont = model.generate(**inputs, **generate_kwargs)

        torch.cuda.synchronize(device)
        model_generate_latency_s = time.perf_counter() - state["generate_start_s"]

        peak_mem_allocated_gb = torch.cuda.max_memory_allocated(device) / 1024**3
        peak_mem_reserved_gb = torch.cuda.max_memory_reserved(device) / 1024**3

    finally:
        target_module.forward = original_forward

    return {
        "cont": cont,

        # Explicit prefill timing fields.
        "prefill_time_ms_wall": state["prefill_time_ms_wall"],
        "time_to_first_token_s": state["time_to_first_token_s"],

        "model_generate_latency_s": model_generate_latency_s,
        "prefill_flops_stats": state["prefill_flops_stats"],

        "peak_mem_allocated_gb": peak_mem_allocated_gb,
        "peak_mem_reserved_gb": peak_mem_reserved_gb,
        "num_text_model_forward_calls": state["num_text_model_forward_calls"],
        "debug_forward_shapes": state["debug_forward_shapes"],
    }


# Configuration
OUTPUT_DIR = os.path.join(LOG_PATH, RUN_NAME)

print(f"------OUTPUT_DIR: {OUTPUT_DIR}------")

prepare_evaluation_run(OUTPUT_DIR, args.resume)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(os.path.join(OUTPUT_DIR, f'eval_{BENCHMARK}.log')),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

logger.info(args)


def load_checkpoint_metadata():
    metadata_path = os.path.join(
        ADAPTER_PATH if LOAD_LORA_SEPARATELY else MODEL_PATH,
        "experiment_config.json",
    )
    if os.path.isfile(metadata_path):
        with open(metadata_path, "r", encoding="utf-8") as handle:
            return json.load(handle)
    return None


CHECKPOINT_METADATA = load_checkpoint_metadata()
EVALUATION_MANIFEST_PATH = write_evaluation_manifest(
    args=args,
    output_dir=OUTPUT_DIR,
    checkpoint_metadata=CHECKPOINT_METADATA,
    evaluator_path=__file__,
    overwrite=True,
)
# Load model and processor
logger.info("Loading model and processor...")
model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
    MODEL_PATH,
    torch_dtype="auto",
    device_map=DEVICE_MAP,
    attn_implementation="flash_attention_2",
)
model.disable_talker()

if LOAD_LORA_SEPARATELY:
    adapter_model = PeftModel.from_pretrained(
        model.thinker,
        ADAPTER_PATH,
        is_trainable=False,
        autocast_adapter_dtype=False,
    )
    model.thinker = adapter_model.get_base_model()

if COMPRESSION_METHOD == 'uniform':
    model.thinker.compression = UniformCompressionSpec(retained_ratio=RETAINED_RATIO)
elif COMPRESSION_METHOD == 'divprune':
    model.thinker.compression = DivPruneCompressionSpec(
        retained_ratio=RETAINED_RATIO,
        window_mode=args.divprune_window_mode,
        av_group_mode=args.divprune_av_group_mode,
        base_audio_retained_ratio=args.divprune_base_audio_retained_ratio,
        base_video_retained_ratio=args.divprune_base_video_retained_ratio,
    )
elif COMPRESSION_METHOD == 'divprune_merge_weighted':
    model.thinker.compression = DivPruneMergeWeightedCompressionSpec(
        retained_ratio=RETAINED_RATIO,
        window_mode=args.divprune_window_mode,
        av_group_mode=args.divprune_av_group_mode,
        base_audio_retained_ratio=args.divprune_base_audio_retained_ratio,
        base_video_retained_ratio=args.divprune_base_video_retained_ratio,
        merge_anchor_weight=args.merge_anchor_weight,
    )
elif COMPRESSION_METHOD == 'omnizip':
    model.thinker.compression = OmniZipCompressionSpec(
        retained_ratio=RETAINED_RATIO,
        audio_favored_multiplier=args.omnizip_audio_favored_multiplier,
        contextual_to_video_ratio=args.omnizip_contextual_to_video_ratio,
        g=args.omnizip_g,
    )
else:
    model.thinker.compression = None


processor = Qwen2_5OmniProcessor.from_pretrained(MODEL_PATH)
logger.info("Model and processor loaded successfully")

# Load benchmark data
logger.info(f"Loading benchmark data from {DATA_PATH}")
benchmark_data = load_benchmark(BENCHMARK, DATA_PATH, VIDEO_DIR)

logger.info(f"Loaded {len(benchmark_data)} samples")

if SAMPLE_INDICES_FILE is not None:
    benchmark_data = load_indexed_subset(benchmark_data, SAMPLE_INDICES_FILE)
    logger.info(f"Indexed subset is ON: evaluating {len(benchmark_data)} selected samples")

if MINI_TEST_NUM is not None:
    logger.info(f"Mini test is ON: will only evaluate {MINI_TEST_NUM} samples")
    benchmark_data = benchmark_data[:MINI_TEST_NUM]

def _get_duration_and_fps_and_check_if_video_has_audio(video_path):
    clip = None
    try:
        clip = VideoFileClip(video_path)
        return clip.duration, clip.fps, clip.audio is not None
    except Exception as e:
        raise RuntimeError(f"Failed to inspect video/audio {video_path}: {e}") from e
    finally:
        if clip is not None:
            clip.close()


def compression_result_fields(token_stats):
    fields = {
        "compression_method": COMPRESSION_METHOD,
        "requested_retained_ratio": token_stats.get("requested_retained_ratio", RETAINED_RATIO),
        "num_audio_before": token_stats.get("num_audio_before"),
        "num_video_before": token_stats.get("num_video_before"),
        "num_av_before": token_stats.get("num_av_before"),
        "target_av_keep": token_stats.get("target_av_keep"),
        "num_audio_after": token_stats.get("num_audio_after"),
        "num_video_after": token_stats.get("num_video_after"),
        "num_av_after": token_stats.get("num_av_after"),
        "actual_retained_ratio": token_stats.get("actual_retained_ratio"),
        "pre_llm_compression_time_ms": token_stats.get("pre_llm_compression_time_ms"),
    }
    if COMPRESSION_METHOD in {"divprune", "divprune_merge_weighted"}:
        fields.update(
            {
                "window_mode": token_stats.get("window_mode", args.divprune_window_mode),
                "av_group_mode": token_stats.get("av_group_mode", args.divprune_av_group_mode),
                "base_audio_retained_ratio": token_stats.get(
                    "base_audio_retained_ratio", args.divprune_base_audio_retained_ratio
                ),
                "base_video_retained_ratio": token_stats.get(
                    "base_video_retained_ratio", args.divprune_base_video_retained_ratio
                ),
                "effective_audio_retained_ratio": token_stats.get(
                    "effective_audio_retained_ratio"
                ),
                "effective_video_retained_ratio": token_stats.get(
                    "effective_video_retained_ratio"
                ),
                "audio_budget": token_stats.get("audio_budget"),
                "video_budget": token_stats.get("video_budget"),
            }
        )
    if COMPRESSION_METHOD == "divprune_merge_weighted":
        fields["merge_anchor_weight"] = token_stats.get(
            "merge_anchor_weight", args.merge_anchor_weight
        )
    if COMPRESSION_METHOD == "omnizip":
        fields.update(
            {
                "planned_audio_keep": token_stats.get("planned_audio_keep"),
                "planned_video_keep": token_stats.get("planned_video_keep"),
                "audio_favored_multiplier": token_stats.get(
                    "audio_favored_multiplier",
                    args.omnizip_audio_favored_multiplier,
                ),
                "contextual_to_video_ratio": token_stats.get(
                    "contextual_to_video_ratio",
                    args.omnizip_contextual_to_video_ratio,
                ),
                "omnizip_g": token_stats.get("omnizip_g", args.omnizip_g),
            }
        )
    if CHECKPOINT_METADATA and CHECKPOINT_METADATA.get("compression_method", COMPRESSION_METHOD) != COMPRESSION_METHOD:
        fields.update(
            {
                "cross_selector_evaluation": True,
                "training_compression_method": CHECKPOINT_METADATA[
                    "compression_method"
                ],
                "training_retained_ratio": CHECKPOINT_METADATA.get(
                    "retained_ratio"
                ),
                "evaluation_compression_method": COMPRESSION_METHOD,
            }
        )
    return fields

def evaluate_sample(sample: Dict) -> Dict:
    """Evaluate a single sample and return the result."""

    question = sample.get("question", "")
    candidates = sample.get("candidates", [])
    correct_answer = sample.get("answer")
    video_total_seconds = None
    video_fps = None
    audio_seconds = None
    audio_seconds_before_limit = None
    video_sample_fps = None
    preprocess_latency_s = None
    model_generate_latency_s = None
    decode_parse_latency_s = None
    inference_e2e_latency_s = None
    e2e_latency_s = None

    num_actual_input_frames = None
    prefill_time_ms_wall = None
    time_to_first_token_s = None
    peak_mem_allocated_gb = None
    peak_mem_reserved_gb = None
    num_text_model_forward_calls = None
    debug_forward_shapes = None
    token_stats = {}
    prefill_flops_stats = {}
    model.thinker._token_stats = {}

    device = next(model.parameters()).device
    torch.cuda.synchronize(device)
    e2e_latency_t0 = time.perf_counter()

    try:
        # ------------------------------------------------------------
        # Step 1: data path / prompt / conversation construction
        # This step is included in e2e_latency_s, but not separately recorded.
        # ------------------------------------------------------------
        video_path = sample["video_path"]
        question = sample["question"]
        candidates = sample["candidates"]
        correct_answer = sample["answer"]

        candidates_text = "\n".join(candidates)
        prompt = (
            f"{question}\nOptions:\n{candidates_text}\n"
            f"Answer with the option's letter from the given choices directly."
        )
        print(prompt)

        conversation = [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, "
                            "capable of perceiving auditory and visual inputs, as well as generating text "
                            "and speech. Please analyze the video carefully and select the most appropriate "
                            "answer from the given options."
                        ),
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "video",
                        "video": video_path,
                        "fps": TARGET_FPS,
                        "max_frames": MAX_NUM_FRAMES,
                        "min_pixels": VIDEO_MIN_PIXELS,
                        "max_pixels": VIDEO_MAX_PIXELS
                    },
                    {"type": "text", "text": prompt},
                ],
            },
        ]

        # inference_e2e_latency_s starts after prompt/conversation construction
        # and ends after output decode/parse.
        torch.cuda.synchronize(device)
        inference_t0 = time.perf_counter()

        # ------------------------------------------------------------
        # Step 2: multimodal preprocessing
        # raw video/audio/text -> model inputs
        # ------------------------------------------------------------
        preprocess_t0 = time.perf_counter()

        video_total_seconds, video_fps, detected_audio = _get_duration_and_fps_and_check_if_video_has_audio(video_path)
        if USE_AUDIO_IN_VIDEO_POLICY == 'auto':
            USE_AUDIO_IN_VIDEO = detected_audio
        else:
            USE_AUDIO_IN_VIDEO = USE_AUDIO_IN_VIDEO_POLICY == 'true'

        text = processor.apply_chat_template(
            conversation,
            add_generation_prompt=True,
            tokenize=False,
        )

        audios, images, videos, video_kwargs = process_mm_info(
            conversation,
            use_audio_in_video=USE_AUDIO_IN_VIDEO,
            return_video_kwargs=True
        )
        video_sample_fps = video_kwargs['fps'][0]

        audio_seconds_before_limit = get_audio_duration_seconds(
            audios, processor.feature_extractor.sampling_rate
        )
        audios = truncate_audios(
            audios,
            AUDIO_MAX_SECONDS,
            processor.feature_extractor.sampling_rate,
        )
        audio_seconds = get_audio_duration_seconds(audios, processor.feature_extractor.sampling_rate)
        audio_cfg = set_audio_max_seconds(processor, audio_seconds)
        logger.info(
            f"[AUDIO_POLICY] audio_seconds_before_limit={audio_seconds_before_limit:.3f}, "
            f"audio_max_seconds={AUDIO_MAX_SECONDS}, audio_seconds={audio_seconds:.3f}, "
            f"audio_cfg={audio_cfg}"
        )

        num_actual_input_frames = videos[0].shape[0]
        model.thinker.nframes = num_actual_input_frames

        logger.info(
            f"Video {video_path}"
            f"video_total_seconds={video_total_seconds}, video_fps={video_fps}"
            f"max_frames={MAX_NUM_FRAMES}, target_fps={TARGET_FPS}"
            f"actual input nframes={num_actual_input_frames}, video_sample_fps={video_sample_fps}"
        )

        inputs = processor(
            text=text,
            audio=audios,
            images=images,
            videos=videos,
            return_tensors="pt",
            padding=True,
            use_audio_in_video=USE_AUDIO_IN_VIDEO,
            fps=video_sample_fps
        )

        inputs = inputs.to(model.device).to(model.dtype)

        device = inputs.input_ids.device
        torch.cuda.synchronize(device)

        preprocess_latency_s = time.perf_counter() - preprocess_t0

        # ------------------------------------------------------------
        # Step 3: model generation
        # model.generate includes encode + rope + prefill + decoding forward calls.
        # It does NOT include tokenizer batch_decode.
        # ------------------------------------------------------------
        generate_kwargs = dict(
            return_audio=False,
            do_sample=False,
            num_beams=1,
            thinker_max_new_tokens=2,
            use_cache=True,
            use_audio_in_video=USE_AUDIO_IN_VIDEO,
            thinker_do_sample=False,
        )
        if QUALITY_METRICS == 'option_logits':
            generate_kwargs.update(
                return_dict_in_generate=True,
                output_logits=True,
            )

        timing_outputs = generate_with_prefill_timer(
            model=model,
            inputs=inputs,
            generate_kwargs=generate_kwargs,
            device=device,
            debug_prefill=False,
        )

        token_stats = getattr(model.thinker, "_token_stats", {})

        generation_output = timing_outputs["cont"]
        option_metrics = {}
        if QUALITY_METRICS == 'option_logits':
            cont = generation_output.sequences
            first_token_logits = (
                generation_output.logits[0]
                if getattr(generation_output, "logits", None) is not None
                and len(generation_output.logits) > 0
                else None
            )
            option_metrics = calculate_option_metrics(
                first_token_logits,
                processor.tokenizer,
                len(candidates),
                correct_answer,
            )
        else:
            cont = generation_output

        prefill_time_ms_wall = timing_outputs["prefill_time_ms_wall"]
        time_to_first_token_s = timing_outputs["time_to_first_token_s"]

        model_generate_latency_s = timing_outputs["model_generate_latency_s"]
        peak_mem_allocated_gb = timing_outputs["peak_mem_allocated_gb"]
        peak_mem_reserved_gb = timing_outputs["peak_mem_reserved_gb"]
        num_text_model_forward_calls = timing_outputs["num_text_model_forward_calls"]
        debug_forward_shapes = timing_outputs["debug_forward_shapes"]
        prefill_flops_stats = timing_outputs["prefill_flops_stats"]

        logger.info(f"debug_forward_shapes={debug_forward_shapes}")

        # ------------------------------------------------------------
        # Step 4: output decode and answer parsing
        # output_ids -> text -> predicted option
        # ------------------------------------------------------------
        decode_parse_t0 = time.perf_counter()

        generated_ids_trimmed = [
            out_ids[len(in_ids):]
            for in_ids, out_ids in zip(inputs.input_ids, cont)
        ]

        answers = processor.batch_decode(
            generated_ids_trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )

        resp_text = answers[0].strip() if answers and answers[0] else ""

        predicted_answer = None
        for opt in ["A", "B", "C", "D", "E", "F"]:
            if resp_text.upper().strip().startswith(opt):
                predicted_answer = opt
                break

        if predicted_answer is None and len(resp_text) > 0:
            predicted_answer = resp_text[0].upper()

        torch.cuda.synchronize(device)
        decode_parse_latency_s = time.perf_counter() - decode_parse_t0

        inference_e2e_latency_s = time.perf_counter() - inference_t0

        # ------------------------------------------------------------
        # Step 5: evaluation bookkeeping
        # This step is included in e2e_latency_s, but not separately recorded.
        # It is NOT part of inference_e2e_latency_s.
        # ------------------------------------------------------------
        is_correct = (predicted_answer == correct_answer)

        result = {
            "video": sample["video"],
            "benchmark": BENCHMARK,
            "sample_id": sample.get("sample_id", ""),
            "video_id": sample.get("video_id", ""),
            "question": question,
            "candidates": candidates,
            "video_caption": sample.get("video_caption", ""),
            "correct_answer": correct_answer,
            "predicted_answer": predicted_answer,
            "is_correct": is_correct,
            "problem_type": sample["problem_type"],
            "data_type": sample["data_type"],
            "domain": sample["domain"],
            "breakdowns": sample.get("breakdowns", {}),
            "benchmark_metadata": sample.get("benchmark_metadata", {}),
            "model_response": resp_text,
            **option_metrics,

            "video_total_seconds": video_total_seconds,
            "video_fps": video_fps,
            "audio_seconds": audio_seconds,
            "audio_seconds_before_limit": audio_seconds_before_limit,
            "audio_max_seconds": AUDIO_MAX_SECONDS,
            "target_fps": TARGET_FPS,
            "max_num_frames": MAX_NUM_FRAMES,
            "video_sample_fps": video_sample_fps,
            "num_actual_input_frames": num_actual_input_frames,

            "audio_tokens_before_pruning": token_stats.get("audio_tokens_before_pruning"),
            "video_tokens_before_pruning": token_stats.get("video_tokens_before_pruning"),
            "audio_tokens_after_pruning": token_stats.get("audio_tokens_after_pruning"),
            "video_tokens_after_pruning": token_stats.get("video_tokens_after_pruning"),
            "multimodal_tokens_before_pruning": token_stats.get("multimodal_tokens_before_pruning"),
            "multimodal_tokens_after_pruning": token_stats.get("multimodal_tokens_after_pruning"),
            "audio_token_retention_ratio": token_stats.get("audio_token_retention_ratio"),
            "video_token_retention_ratio": token_stats.get("video_token_retention_ratio"),
            "multimodal_token_retention_ratio": token_stats.get("multimodal_token_retention_ratio"),
            "FLOPs": prefill_flops_stats.get("prefill_total_flops"),

            "prefill_llm_layers_flops": prefill_flops_stats.get("prefill_llm_layers_flops"),
            "prefill_llm_layers_tflops": prefill_flops_stats.get("prefill_llm_layers_tflops"),
            "prefill_lm_head_N": prefill_flops_stats.get("prefill_lm_head_N"),
            "prefill_lm_head_D": prefill_flops_stats.get("prefill_lm_head_D"),
            "prefill_lm_head_V": prefill_flops_stats.get("prefill_lm_head_V"),
            "prefill_lm_head_flops": prefill_flops_stats.get("prefill_lm_head_flops"),
            "prefill_lm_head_tflops": prefill_flops_stats.get("prefill_lm_head_tflops"),
            "prefill_total_flops": prefill_flops_stats.get("prefill_total_flops"),
            "prefill_total_tflops": prefill_flops_stats.get("prefill_total_tflops"),

            # Stage-level latency breakdown.
            "preprocess_latency_s": preprocess_latency_s,
            "model_generate_latency_s": model_generate_latency_s,
            "decode_parse_latency_s": decode_parse_latency_s,
            "inference_e2e_latency_s": inference_e2e_latency_s,

            # Prefill timing.
            "prefill_time_ms_wall": prefill_time_ms_wall,
            "time_to_first_token_s": time_to_first_token_s,

            # Memory and debug metrics.
            "peak_mem_allocated_gb": peak_mem_allocated_gb,
            "peak_mem_reserved_gb": peak_mem_reserved_gb,
            "num_text_model_forward_calls": num_text_model_forward_calls,
            "debug_forward_shapes": debug_forward_shapes,
        }

        logger.info(
            f"Processed {sample['video']}: {correct_answer} -> {predicted_answer} "
            f"({'✓' if is_correct else '✗'})"
        )

        torch.cuda.synchronize(device)
        e2e_latency_s = time.perf_counter() - e2e_latency_t0
        result["e2e_latency_s"] = e2e_latency_s
        result.update(compression_result_fields(token_stats))

        return result

    except StrictVideoDecodeError:
        raise
    except Exception:
        # Do not turn an evaluation failure into an incorrect prediction. The
        # journal already preserves every preceding sample, so a rerun resumes
        # at this exact sample after the underlying problem is fixed.
        raise


logger.info("Starting evaluation...")
test_loop_range = benchmark_data if MINI_TEST_NUM is None else benchmark_data[:MINI_TEST_NUM]
partial_results_file = os.path.join(OUTPUT_DIR, "evaluation_results.partial.jsonl")
result_journal = ResultJournal(partial_results_file)
results = result_journal.results
start_index = len(results)
if start_index:
    logger.info(f"Resuming evaluation from sample {start_index + 1}/{len(test_loop_range)}")
try:
    progress = tqdm.tqdm(
        test_loop_range[start_index:],
        desc="Evaluating samples",
        initial=start_index,
        total=len(test_loop_range),
    )
    for i, sample in enumerate(progress, start=start_index):
        logger.info(f"Processing sample {i+1}/{len(test_loop_range)}: {sample['video']}")
        result = evaluate_sample(sample)
        results.append(result)
        result_journal.append(i, sample, result)

        if MINI_TEST_NUM is not None and (i + 1) >= MINI_TEST_NUM:
            logger.info(f"Mini test: evaluated {MINI_TEST_NUM} samples, now stopping.")
            break
finally:
    result_journal.close()

results_file = os.path.join(OUTPUT_DIR, "evaluation_results.json")
with open(results_file, 'w', encoding='utf-8') as f:
    json.dump(results, f, indent=2, ensure_ascii=False)
logger.info(f"Saved final results to {results_file}")

# Calculate and save accuracy metrics
accuracy_metrics = calculate_accuracy(results, BENCHMARK, QUALITY_METRICS)
metrics_file = os.path.join(OUTPUT_DIR, "accuracy_metrics.json")
with open(metrics_file, 'w', encoding='utf-8') as f:
    json.dump(accuracy_metrics, f, indent=2, ensure_ascii=False)


logger.info("=" * 50)
logger.info("EVALUATION COMPLETED")
logger.info("=" * 50)
logger.info(f"Overall Accuracy: {accuracy_metrics['overall_accuracy']:.4f} ({accuracy_metrics['total_correct']}/{accuracy_metrics['total_samples']})")
logger.info("\nAccuracy by Domain:")
for domain, stats in accuracy_metrics['domain_accuracy'].items():
    logger.info(f"  {domain}: {stats['accuracy']:.4f} ({stats['correct']}/{stats['total']})")
logger.info("\nAccuracy by Problem Type:")
for problem_type, stats in accuracy_metrics['problem_type_accuracy'].items():
    logger.info(f"  {problem_type}: {stats['accuracy']:.4f} ({stats['correct']}/{stats['total']})")

logger.info("\nBenchmark-specific breakdowns:")
for dimension, values in accuracy_metrics['benchmark_breakdown_accuracy'].items():
    logger.info(f"  [{dimension}]")
    for value, stats in values.items():
        logger.info(
            f"    {value}: {stats['accuracy']:.4f} "
            f"({stats['correct']}/{stats['total']})"
        )

logger.info(f"\nDetailed results saved to: {results_file}")
logger.info(f"Accuracy metrics saved to: {metrics_file}")
finalize_evaluation_manifest(EVALUATION_MANIFEST_PATH)
os.remove(partial_results_file)
