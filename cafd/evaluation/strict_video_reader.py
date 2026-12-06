import time

import torch
from torchvision.transforms import InterpolationMode

from qwen_omni_utils.v2_5 import vision_process


class StrictVideoDecodeError(RuntimeError):
    pass


_ORIGINAL_FETCH_VIDEO = vision_process.fetch_video
_ORIGINAL_READ_VIDEO_DECORD = vision_process._read_video_decord


def _read_video_decord2(ele):
    import decord

    video_path = ele["video"]
    start_time = time.time()
    reader = decord.VideoReader(video_path, num_threads=2)
    total_frames, video_fps = len(reader), reader.get_avg_fps()
    start_frame, end_frame, total_frames = vision_process.calculate_video_frame_range(
        ele,
        total_frames,
        video_fps,
    )
    nframes = vision_process.smart_nframes(
        ele,
        total_frames=total_frames,
        video_fps=video_fps,
    )
    indices = torch.linspace(start_frame, end_frame, nframes).round().long().tolist()
    video = torch.tensor(reader.get_batch(indices).asnumpy()).permute(0, 3, 1, 2)
    sample_fps = nframes / max(total_frames, 1e-6) * video_fps
    video_metadata = {
        "fps": video_fps,
        "frames_indices": indices,
        "total_num_frames": total_frames,
        "video_backend": "decord2",
    }
    vision_process.logger.info(
        f"decord2:  video_path={video_path}, total_frames={total_frames}, "
        f"video_fps={video_fps}, time={time.time() - start_time:.3f}s"
    )
    return video, video_metadata, sample_fps


def _resize_video(ele, video, image_patch_size):
    image_factor = image_patch_size * vision_process.SPATIAL_MERGE_SIZE
    frame_min_pixels = vision_process.VIDEO_MIN_TOKEN_NUM * image_factor * image_factor
    frame_max_pixels = vision_process.VIDEO_MAX_TOKEN_NUM * image_factor * image_factor

    nframes, _, height, width = video.shape
    min_pixels = ele.get("min_pixels", frame_min_pixels)
    total_pixels = ele.get(
        "total_pixels",
        vision_process.MODEL_SEQ_LEN * image_factor * image_factor * 0.9,
    )
    max_pixels = max(
        min(
            frame_max_pixels,
            total_pixels / nframes * vision_process.FRAME_FACTOR,
        ),
        int(min_pixels * 1.05),
    )
    max_pixels_supposed = ele.get("max_pixels", max_pixels)
    if max_pixels_supposed > max_pixels:
        vision_process.logger.warning(
            f"The given max_pixels[{max_pixels_supposed}] exceeds limit[{max_pixels}]."
        )
    max_pixels = min(max_pixels_supposed, max_pixels)
    if "resized_height" in ele and "resized_width" in ele:
        resized_height, resized_width = vision_process.smart_resize(
            ele["resized_height"],
            ele["resized_width"],
            factor=image_factor,
        )
    else:
        resized_height, resized_width = vision_process.smart_resize(
            height,
            width,
            factor=image_factor,
            min_pixels=min_pixels,
            max_pixels=max_pixels,
        )
    return vision_process.transforms.functional.resize(
        video,
        [resized_height, resized_width],
        interpolation=InterpolationMode.BICUBIC,
        antialias=True,
    ).float()


def strict_fetch_video(
    ele,
    image_patch_size=14,
    return_video_sample_fps=False,
    return_video_metadata=False,
):
    if not isinstance(ele["video"], str):
        return _ORIGINAL_FETCH_VIDEO(
            ele,
            image_patch_size=image_patch_size,
            return_video_sample_fps=return_video_sample_fps,
            return_video_metadata=return_video_metadata,
        )

    try:
        video, video_metadata, sample_fps = _ORIGINAL_READ_VIDEO_DECORD(ele)
    except Exception as decord0_error:
        vision_process.logger.warning(
            f"Decord num_threads=0 failed for {ele['video']}; retrying with "
            f"num_threads=2. Error: {decord0_error}"
        )
        try:
            video, video_metadata, sample_fps = _read_video_decord2(ele)
        except Exception as decord2_error:
            raise StrictVideoDecodeError(
                f"Decord failed with num_threads=0 and num_threads=2 for "
                f"{ele['video']}. num_threads=0 error: {decord0_error}; "
                f"num_threads=2 error: {decord2_error}"
            ) from decord2_error

    video = _resize_video(ele, video, image_patch_size)
    final_video = (video, video_metadata) if return_video_metadata else video
    if return_video_sample_fps:
        return final_video, sample_fps
    return final_video


def install_strict_decord_reader():
    vision_process.fetch_video = strict_fetch_video

