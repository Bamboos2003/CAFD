import math


def compute_target_av_keep(
    num_audio_tokens: int,
    num_video_tokens: int,
    retained_ratio: float,
) -> int:
    if isinstance(num_audio_tokens, bool) or not isinstance(num_audio_tokens, int):
        raise ValueError("num_audio_tokens must be an integer")
    if isinstance(num_video_tokens, bool) or not isinstance(num_video_tokens, int):
        raise ValueError("num_video_tokens must be an integer")
    if num_audio_tokens < 0 or num_video_tokens < 0:
        raise ValueError("audio and video token counts must be non-negative")
    if not math.isfinite(retained_ratio) or not 0.0 <= retained_ratio <= 1.0:
        raise ValueError("retained_ratio must be in [0, 1]")

    total = num_audio_tokens + num_video_tokens
    return max(0, min(int(round(retained_ratio * total)), total))

