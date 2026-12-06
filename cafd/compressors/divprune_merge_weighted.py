from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F

from .divprune import build_divprune_keep_mask


@torch.no_grad()
def _weighted_merge_dropped_tokens(
    source_embeds: torch.Tensor,
    merged_embeds: torch.Tensor,
    positions: torch.Tensor,
    keep_mask: torch.Tensor,
    merge_anchor_weight: float,
) -> None:
    selected_positions = positions[keep_mask[positions]]
    if selected_positions.numel() == 0 or selected_positions.numel() == positions.numel():
        return

    dropped_positions = positions[~keep_mask[positions]]
    selected_features = source_embeds[0, selected_positions]
    dropped_features = source_embeds[0, dropped_positions]

    selected_normalized = F.normalize(selected_features.float(), p=2, dim=-1)
    dropped_normalized = F.normalize(dropped_features.float(), p=2, dim=-1)
    nearest_selected = torch.argmax(
        dropped_normalized @ selected_normalized.transpose(0, 1), dim=-1
    )

    dropped_sums = torch.index_add(
        torch.zeros_like(selected_features, dtype=torch.float32),
        0,
        nearest_selected,
        dropped_features.float(),
    )
    dropped_counts = torch.bincount(
        nearest_selected, minlength=selected_positions.numel()
    )
    has_dropped = dropped_counts > 0
    dropped_means = dropped_sums[has_dropped] / dropped_counts[has_dropped].to(
        dropped_sums.dtype
    ).unsqueeze(-1)
    weighted_features = selected_features.float().clone()
    weighted_features[has_dropped] = (
        merge_anchor_weight * selected_features[has_dropped].float()
        + (1.0 - merge_anchor_weight) * dropped_means
    )
    merged_embeds[0, selected_positions] = weighted_features.to(merged_embeds.dtype)


@torch.no_grad()
def build_divprune_merge_weighted(
    input_ids: torch.Tensor,
    inputs_embeds: torch.Tensor,
    audio_token_id: int,
    video_token_id: int,
    retained_ratio: float,
    base_audio_retained_ratio: float = 0.65,
    base_video_retained_ratio: float = 0.30,
    merge_anchor_weight: float = 0.7,
    attention_mask: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, object]]:
    keep_mask, stats = build_divprune_keep_mask(
        input_ids=input_ids,
        inputs_embeds=inputs_embeds,
        audio_token_id=audio_token_id,
        video_token_id=video_token_id,
        retained_ratio=retained_ratio,
        base_audio_retained_ratio=base_audio_retained_ratio,
        base_video_retained_ratio=base_video_retained_ratio,
        attention_mask=attention_mask,
    )

    token_ids = input_ids[0].to(inputs_embeds.device)
    valid_mask = (
        attention_mask[0].bool().to(inputs_embeds.device)
        if attention_mask is not None
        else torch.ones_like(token_ids, dtype=torch.bool)
    )
    audio_positions = torch.where(valid_mask & (token_ids == audio_token_id))[0]
    video_positions = torch.where(valid_mask & (token_ids == video_token_id))[0]

    merged_embeds = inputs_embeds.clone()
    _weighted_merge_dropped_tokens(
        inputs_embeds,
        merged_embeds,
        audio_positions,
        keep_mask,
        merge_anchor_weight,
    )
    _weighted_merge_dropped_tokens(
        inputs_embeds,
        merged_embeds,
        video_positions,
        keep_mask,
        merge_anchor_weight,
    )

    stats = dict(stats)
    stats["compression_method"] = "divprune_merge_weighted"
    stats["merge_anchor_weight"] = merge_anchor_weight
    return keep_mask, merged_embeds, stats
