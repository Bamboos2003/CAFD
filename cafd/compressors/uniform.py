from typing import Dict, Optional, Tuple

import torch

from .budget import compute_target_av_keep


def _segment_midpoint_indices(num_tokens: int, num_keep: int, device) -> torch.Tensor:
    if num_keep == 0:
        return torch.empty(0, dtype=torch.long, device=device)
    if num_keep >= num_tokens:
        return torch.arange(num_tokens, dtype=torch.long, device=device)

    anchors = []
    for index in range(num_keep):
        start = index * num_tokens // num_keep
        end = (index + 1) * num_tokens // num_keep
        anchors.append(start + (end - start) // 2)
    return torch.tensor(anchors, dtype=torch.long, device=device)


@torch.no_grad()
def build_global_uniform_keep_mask(
    input_ids: torch.Tensor,
    audio_token_id: int,
    video_token_id: int,
    retained_ratio: float,
    attention_mask: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Dict[str, object]]:
    if input_ids.shape[0] != 1:
        raise ValueError("Global Uniform requires batch size 1")

    token_ids = input_ids[0]
    valid_mask = (
        attention_mask[0].bool()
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
    target_keep = compute_target_av_keep(num_audio, num_video, retained_ratio)
    anchor_indices = _segment_midpoint_indices(
        int(av_positions.numel()), target_keep, av_positions.device
    )
    selected_positions = av_positions[anchor_indices]

    keep_mask = valid_mask.clone()
    keep_mask[av_positions] = False
    keep_mask[selected_positions] = True

    selected_ids = token_ids[selected_positions]
    num_audio_after = int((selected_ids == audio_token_id).sum().item())
    num_video_after = int((selected_ids == video_token_id).sum().item())
    num_av_after = num_audio_after + num_video_after
    if num_av_after != target_keep:
        raise RuntimeError("Global Uniform retained an incorrect AV token count")

    stats = {
        "compression_method": "uniform",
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
    }
    return keep_mask, stats

