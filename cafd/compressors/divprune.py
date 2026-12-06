import math
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from .budget import compute_target_av_keep


def _validate_count(name: str, value: int) -> int:
    value = int(value)
    if value < 0:
        raise ValueError(f"{name} must be non-negative")
    return value


def _validate_ratio(name: str, value: float) -> float:
    value = float(value)
    if not math.isfinite(value) or not 0.0 < value <= 1.0:
        raise ValueError(f"{name} must be in (0, 1]")
    return value


def allocate_integer_quotas(
    ideal_quotas: Sequence[float],
    capacities: Sequence[int],
    total_keep: int,
    ensure_nonempty: bool = False,
) -> List[int]:
    ideals = [float(value) for value in ideal_quotas]
    caps = [_validate_count("capacity", value) for value in capacities]
    total_keep = _validate_count("total_keep", total_keep)

    if len(ideals) != len(caps):
        raise ValueError("ideal_quotas and capacities must have the same length")
    if any(not math.isfinite(value) or value < 0.0 for value in ideals):
        raise ValueError("ideal_quotas must be finite and non-negative")
    if total_keep > sum(caps):
        raise ValueError("total_keep exceeds total capacity")

    nonempty_count = sum(capacity > 0 for capacity in caps)
    use_minimum = ensure_nonempty and total_keep >= nonempty_count
    lower_bounds = [1 if use_minimum and capacity > 0 else 0 for capacity in caps]
    allocation = [
        min(capacity, max(lower, int(math.floor(ideal))))
        for ideal, capacity, lower in zip(ideals, caps, lower_bounds)
    ]

    while sum(allocation) < total_keep:
        eligible = [index for index, capacity in enumerate(caps) if allocation[index] < capacity]
        index = max(eligible, key=lambda i: (ideals[i] - allocation[i], -i))
        allocation[index] += 1

    while sum(allocation) > total_keep:
        eligible = [
            index
            for index, lower in enumerate(lower_bounds)
            if allocation[index] > lower
        ]
        index = max(eligible, key=lambda i: (allocation[i] - ideals[i], -i))
        allocation[index] -= 1

    return allocation


def allocate_separate_quotas(
    num_audio_tokens: int,
    num_video_tokens: int,
    retained_ratio: float,
    base_audio_retained_ratio: float,
    base_video_retained_ratio: float,
) -> Dict[str, object]:
    num_audio_tokens = _validate_count("num_audio_tokens", num_audio_tokens)
    num_video_tokens = _validate_count("num_video_tokens", num_video_tokens)
    target_keep = compute_target_av_keep(
        num_audio_tokens, num_video_tokens, retained_ratio
    )
    base_audio_retained_ratio = _validate_ratio(
        "base_audio_retained_ratio", base_audio_retained_ratio
    )
    base_video_retained_ratio = _validate_ratio(
        "base_video_retained_ratio", base_video_retained_ratio
    )

    total = num_audio_tokens + num_video_tokens
    if total == 0:
        return {
            "target_keep": 0,
            "audio_budget": 0,
            "video_budget": 0,
            "scale": None,
            "effective_audio_retained_ratio": None,
            "effective_video_retained_ratio": None,
        }

    denominator = (
        base_audio_retained_ratio * num_audio_tokens
        + base_video_retained_ratio * num_video_tokens
    )
    scale = float(retained_ratio) * total / denominator
    effective_audio_ratio = scale * base_audio_retained_ratio
    effective_video_ratio = scale * base_video_retained_ratio
    if num_audio_tokens > 0 and effective_audio_ratio > 1.0 + 1e-12:
        raise ValueError("effective audio retained ratio exceeds 1")
    if num_video_tokens > 0 and effective_video_ratio > 1.0 + 1e-12:
        raise ValueError("effective video retained ratio exceeds 1")

    audio_budget, video_budget = allocate_integer_quotas(
        ideal_quotas=[
            effective_audio_ratio * num_audio_tokens,
            effective_video_ratio * num_video_tokens,
        ],
        capacities=[num_audio_tokens, num_video_tokens],
        total_keep=target_keep,
        ensure_nonempty=True,
    )
    return {
        "target_keep": target_keep,
        "audio_budget": audio_budget,
        "video_budget": video_budget,
        "scale": scale,
        "effective_audio_retained_ratio": effective_audio_ratio,
        "effective_video_retained_ratio": effective_video_ratio,
    }


@torch.no_grad()
def select_diverse_tokens(features: torch.Tensor, num_keep: int) -> torch.Tensor:
    if features.ndim != 2:
        raise ValueError("features must have shape (tokens, hidden)")
    num_tokens = features.shape[0]
    if not 0 <= num_keep <= num_tokens:
        raise ValueError("num_keep is outside the feature-pool capacity")
    if num_keep == 0:
        return torch.empty(0, dtype=torch.long, device=features.device)
    if num_keep == num_tokens:
        return torch.arange(num_tokens, dtype=torch.long, device=features.device)

    normalized = F.normalize(features.float(), p=2, dim=-1)
    cosine_distance = 1.0 - normalized @ normalized.transpose(0, 1)
    selected = torch.empty(num_keep, dtype=torch.long, device=features.device)
    second_nearest = torch.topk(
        cosine_distance, 2, dim=0, largest=False
    ).values[1]
    selected[0] = torch.argmax(second_nearest)

    min_distance = cosine_distance[selected[0]].clone()
    min_distance[selected[0]] = -torch.inf
    for index in range(1, num_keep):
        next_token = torch.argmax(min_distance)
        selected[index] = next_token
        min_distance = torch.minimum(min_distance, cosine_distance[next_token])
        min_distance[next_token] = -torch.inf
    return selected.sort().values


def _select_positions(
    inputs_embeds: torch.Tensor,
    positions: torch.Tensor,
    num_keep: int,
) -> torch.Tensor:
    local_indices = select_diverse_tokens(inputs_embeds[0, positions], num_keep)
    return positions[local_indices]


@torch.no_grad()
def build_divprune_keep_mask(
    input_ids: torch.Tensor,
    inputs_embeds: torch.Tensor,
    audio_token_id: int,
    video_token_id: int,
    retained_ratio: float,
    base_audio_retained_ratio: float = 0.65,
    base_video_retained_ratio: float = 0.30,
    attention_mask: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Dict[str, object]]:
    if input_ids.shape[0] != 1 or inputs_embeds.shape[0] != 1:
        raise ValueError("DivPrune E0 requires batch size 1")

    token_ids = input_ids[0].to(inputs_embeds.device)
    valid_mask = (
        attention_mask[0].bool().to(inputs_embeds.device)
        if attention_mask is not None
        else torch.ones_like(token_ids, dtype=torch.bool)
    )
    audio_positions = torch.where(valid_mask & (token_ids == audio_token_id))[0]
    video_positions = torch.where(valid_mask & (token_ids == video_token_id))[0]
    av_positions = torch.where(
        valid_mask
        & ((token_ids == audio_token_id) | (token_ids == video_token_id))
    )[0]

    num_audio = int(audio_positions.numel())
    num_video = int(video_positions.numel())
    quota = allocate_separate_quotas(
        num_audio,
        num_video,
        retained_ratio,
        base_audio_retained_ratio,
        base_video_retained_ratio,
    )
    selected_audio = _select_positions(
        inputs_embeds, audio_positions, int(quota["audio_budget"])
    )
    selected_video = _select_positions(
        inputs_embeds, video_positions, int(quota["video_budget"])
    )
    selected_positions = torch.cat([selected_audio, selected_video]).sort().values

    keep_mask = valid_mask.clone()
    keep_mask[av_positions] = False
    keep_mask[selected_positions] = True

    num_audio_after = int((token_ids[selected_positions] == audio_token_id).sum().item())
    num_video_after = int((token_ids[selected_positions] == video_token_id).sum().item())
    num_av_after = num_audio_after + num_video_after
    target_keep = int(quota["target_keep"])
    if num_av_after != target_keep:
        raise RuntimeError("DivPrune E0 retained an incorrect AV token count")
    if int(quota["audio_budget"]) + int(quota["video_budget"]) != target_keep:
        raise RuntimeError("DivPrune E0 modality budgets do not match the global budget")

    stats = {
        "compression_method": "divprune",
        "requested_retained_ratio": float(retained_ratio),
        "num_audio_before": num_audio,
        "num_video_before": num_video,
        "num_av_before": num_audio + num_video,
        "target_av_keep": target_keep,
        "num_audio_after": num_audio_after,
        "num_video_after": num_video_after,
        "num_av_after": num_av_after,
        "actual_retained_ratio": (
            num_av_after / (num_audio + num_video)
            if num_audio + num_video > 0
            else 0.0
        ),
        "window_mode": "global",
        "av_group_mode": "separate",
        "base_audio_retained_ratio": float(base_audio_retained_ratio),
        "base_video_retained_ratio": float(base_video_retained_ratio),
        "effective_audio_retained_ratio": quota[
            "effective_audio_retained_ratio"
        ],
        "effective_video_retained_ratio": quota[
            "effective_video_retained_ratio"
        ],
        "audio_budget": int(quota["audio_budget"]),
        "video_budget": int(quota["video_budget"]),
    }
    return keep_mask, stats

