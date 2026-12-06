"""Accuracy and efficiency summaries for CAFD evaluations."""

from collections import defaultdict

from cafd.evaluation.benchmark_adapters import benchmark_metric_fields
from cafd.evaluation.option_metrics import aggregate_option_metrics


def calculate_accuracy(results, benchmark, quality_metrics, *, seats_ratios=None):
    """Summarize the per-sample accuracy, efficiency and quality metrics."""
    total_samples = len(results)
    correct_predictions = sum(1 for r in results if r.get("is_correct", False))
    overall_accuracy = correct_predictions / total_samples if total_samples > 0 else 0

    # ------------------------------------------------------------
    # Accuracy by domain
    # ------------------------------------------------------------
    domain_stats = defaultdict(lambda: {"correct": 0, "total": 0})
    for result in results:
        domain = result.get("domain", "")
        domain_stats[domain]["total"] += 1
        if result.get("is_correct", False):
            domain_stats[domain]["correct"] += 1

    domain_accuracy = {}
    for domain, stats in domain_stats.items():
        accuracy = stats["correct"] / stats["total"] if stats["total"] > 0 else 0
        domain_accuracy[domain] = {
            "accuracy": accuracy,
            "correct": stats["correct"],
            "total": stats["total"],
        }

    # ------------------------------------------------------------
    # Accuracy by problem type
    # ------------------------------------------------------------
    problem_type_stats = defaultdict(lambda: {"correct": 0, "total": 0})
    for result in results:
        problem_type = result.get("problem_type", "")
        problem_type_stats[problem_type]["total"] += 1
        if result.get("is_correct", False):
            problem_type_stats[problem_type]["correct"] += 1

    problem_type_accuracy = {}
    for problem_type, stats in problem_type_stats.items():
        accuracy = stats["correct"] / stats["total"] if stats["total"] > 0 else 0
        problem_type_accuracy[problem_type] = {
            "accuracy": accuracy,
            "correct": stats["correct"],
            "total": stats["total"],
        }

    # ------------------------------------------------------------
    # Helper functions for numeric aggregation
    # ------------------------------------------------------------
    def valid_number(x):
        return isinstance(x, (int, float)) and x is not None

    def mean_of_field(field_name: str):
        values = [
            r.get(field_name)
            for r in results
            if valid_number(r.get(field_name))
        ]
        return sum(values) / len(values) if len(values) > 0 else None

    def sum_of_field(field_name: str):
        values = [
            r.get(field_name)
            for r in results
            if valid_number(r.get(field_name))
        ]
        return int(sum(values)) if len(values) > 0 else 0

    def sum_float_of_field(field_name: str):
        values = [
            r.get(field_name)
            for r in results
            if valid_number(r.get(field_name))
        ]
        return sum(values) if len(values) > 0 else None

    def max_of_field(field_name: str):
        values = [
            r.get(field_name)
            for r in results
            if valid_number(r.get(field_name))
        ]
        return max(values) if len(values) > 0 else None

    def topk_mean_of_field(field_name: str, k: int = 10):
        values = [
            r.get(field_name)
            for r in results
            if valid_number(r.get(field_name))
        ]
        if len(values) == 0:
            return None

        topk_values = sorted(values, reverse=True)[:k]
        return sum(topk_values) / len(topk_values)

    # ------------------------------------------------------------
    # Average timing metrics over all valid samples
    # ------------------------------------------------------------
    average_timing_metrics = {
        "avg_preprocess_latency_s": mean_of_field("preprocess_latency_s"),
        "avg_model_generate_latency_s": mean_of_field("model_generate_latency_s"),
        "avg_decode_parse_latency_s": mean_of_field("decode_parse_latency_s"),
        "avg_inference_e2e_latency_s": mean_of_field("inference_e2e_latency_s"),
        "avg_e2e_latency_s": mean_of_field("e2e_latency_s"),
        "avg_prefill_time_ms_wall": mean_of_field("prefill_time_ms_wall"),
        "avg_time_to_first_token_s": mean_of_field("time_to_first_token_s"),
        "avg_pre_llm_compression_time_ms": mean_of_field("pre_llm_compression_time_ms"),
    }

    # ------------------------------------------------------------
    # Token count totals before / after pruning
    # ------------------------------------------------------------
    total_audio_tokens_before_pruning = sum_of_field("audio_tokens_before_pruning")
    total_video_tokens_before_pruning = sum_of_field("video_tokens_before_pruning")
    total_audio_tokens_after_pruning = sum_of_field("audio_tokens_after_pruning")
    total_video_tokens_after_pruning = sum_of_field("video_tokens_after_pruning")

    total_multimodal_tokens_before_pruning = (
        total_audio_tokens_before_pruning + total_video_tokens_before_pruning
    )
    total_multimodal_tokens_after_pruning = (
        total_audio_tokens_after_pruning + total_video_tokens_after_pruning
    )

    token_count_metrics = {
        "total_audio_tokens_before_pruning": total_audio_tokens_before_pruning,
        "total_video_tokens_before_pruning": total_video_tokens_before_pruning,
        "total_audio_tokens_after_pruning": total_audio_tokens_after_pruning,
        "total_video_tokens_after_pruning": total_video_tokens_after_pruning,
        "total_multimodal_tokens_before_pruning": total_multimodal_tokens_before_pruning,
        "total_multimodal_tokens_after_pruning": total_multimodal_tokens_after_pruning,
        "overall_audio_token_retention_ratio": (
            total_audio_tokens_after_pruning / total_audio_tokens_before_pruning
            if total_audio_tokens_before_pruning > 0
            else None
        ),
        "overall_video_token_retention_ratio": (
            total_video_tokens_after_pruning / total_video_tokens_before_pruning
            if total_video_tokens_before_pruning > 0
            else None
        ),
        "overall_multimodal_token_retention_ratio": (
            total_multimodal_tokens_after_pruning / total_multimodal_tokens_before_pruning
            if total_multimodal_tokens_before_pruning > 0
            else None
        ),

        "avg_sample_audio_token_retention_ratio": mean_of_field("audio_token_retention_ratio"),
        "avg_sample_video_token_retention_ratio": mean_of_field("video_token_retention_ratio"),
        "avg_sample_multimodal_token_retention_ratio": mean_of_field("multimodal_token_retention_ratio"),

        "total_FLOPs_T": round(sum_of_field("FLOPs") / 1e12, 1),
        "avg_FLOPs_T": round(mean_of_field("FLOPs") / 1e12, 1) if mean_of_field("FLOPs") is not None else None,
    }

    if seats_ratios is not None:
        audio_ratio, video_ratio = seats_ratios
        average_timing_metrics["avg_inner_llm_compression_time_ms"] = mean_of_field(
            "inner_llm_compression_time_ms"
        )
        token_count_metrics.update(
            retention_ratio_semantics="configured_layer_average_estimate",
            configured_layer_average_audio_token_retention_ratio=audio_ratio,
            configured_layer_average_video_token_retention_ratio=video_ratio,
            estimated_layer_average_multimodal_token_retention_ratio=(
                (total_audio_tokens_before_pruning * audio_ratio
                 + total_video_tokens_before_pruning * video_ratio)
                / total_multimodal_tokens_before_pruning
                if total_multimodal_tokens_before_pruning > 0 else None
            ),
            avg_sample_estimated_layer_average_multimodal_token_retention_ratio=mean_of_field(
                "estimated_layer_average_multimodal_token_retention_ratio"
            ),
            final_layer_multimodal_token_retention_ratio=token_count_metrics[
                "overall_multimodal_token_retention_ratio"
            ],
        )

    average_flops_metrics = {
        "avg_prefill_llm_layers_flops": mean_of_field("prefill_llm_layers_flops"),
        "avg_prefill_llm_layers_tflops": mean_of_field("prefill_llm_layers_tflops"),
        "avg_prefill_lm_head_flops": mean_of_field("prefill_lm_head_flops"),
        "avg_prefill_lm_head_tflops": mean_of_field("prefill_lm_head_tflops"),
        "avg_prefill_total_flops": mean_of_field("prefill_total_flops"),
        "avg_prefill_total_tflops": mean_of_field("prefill_total_tflops"),
        "sum_prefill_total_tflops": sum_float_of_field("prefill_total_tflops"),
    }

    # ------------------------------------------------------------
    # Peak memory metrics over all samples
    # ------------------------------------------------------------
    peak_memory_metrics = {
        "max_peak_mem_allocated_gb": max_of_field("peak_mem_allocated_gb"),
        "max_peak_mem_reserved_gb": max_of_field("peak_mem_reserved_gb"),

        "avg_peak_mem_allocated_gb": mean_of_field("peak_mem_allocated_gb"),
        "avg_peak_mem_reserved_gb": mean_of_field("peak_mem_reserved_gb"),

        "top10_avg_peak_mem_allocated_gb": topk_mean_of_field("peak_mem_allocated_gb", k=10),
        "top10_avg_peak_mem_reserved_gb": topk_mean_of_field("peak_mem_reserved_gb", k=10),
    }

    metrics = {
        "benchmark": benchmark,
        "overall_accuracy": overall_accuracy,
        "total_correct": correct_predictions,
        "total_samples": total_samples,
        "domain_accuracy": domain_accuracy,
        "problem_type_accuracy": problem_type_accuracy,

        # New aggregate efficiency metrics.
        "average_timing_metrics": average_timing_metrics,
        "average_flops_metrics": average_flops_metrics,
        "token_count_metrics": token_count_metrics,
        "peak_memory_metrics": peak_memory_metrics,
        "quality_metrics_mode": quality_metrics,
    }
    metrics.update(benchmark_metric_fields(results))
    if quality_metrics == 'option_logits':
        metrics["average_model_quality_metrics"] = aggregate_option_metrics(results)
    return metrics
