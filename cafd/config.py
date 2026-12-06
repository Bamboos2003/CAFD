from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class UniformCompressionSpec:
    retained_ratio: float = 0.25
    scope: Literal["global_interleaved_av"] = "global_interleaved_av"
    selector: Literal["segment_midpoint"] = "segment_midpoint"


@dataclass(frozen=True)
class DivPruneCompressionSpec:
    retained_ratio: float = 0.25
    window_mode: Literal["global"] = "global"
    av_group_mode: Literal["separate"] = "separate"
    base_audio_retained_ratio: float = 0.65
    base_video_retained_ratio: float = 0.30


@dataclass(frozen=True)
class DivPruneMergeWeightedCompressionSpec:
    retained_ratio: float = 0.25
    window_mode: Literal["global"] = "global"
    av_group_mode: Literal["separate"] = "separate"
    base_audio_retained_ratio: float = 0.65
    base_video_retained_ratio: float = 0.30
    merge_anchor_weight: float = 0.7


@dataclass(frozen=True)
class OmniZipCompressionSpec:
    retained_ratio: float = 0.25
    audio_favored_multiplier: float = 3.0
    contextual_to_video_ratio: float = 0.2
    g: int = 3


@dataclass(frozen=True)
class MediaSpec:
    target_fps: float = 2.0
    max_num_frames: int = 128
    video_min_pixels: int = 100352
    video_max_pixels: int = 100352
    use_audio_in_video: Literal["auto", "true", "false"] = "auto"
