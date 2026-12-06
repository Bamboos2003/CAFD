from typing import Dict

from cafd.config import MediaSpec


PROMPT_VERSION = "p0f1_task_information_ladder_v1"

QUESTION_ONLY_SYSTEM_PROMPT = (
    "You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, "
    "capable of perceiving auditory and visual inputs, as well as generating text "
    "and speech. Please analyze the video carefully and answer the user's question "
    "using the relevant visual and audio evidence."
)

QUESTION_ONLY_OUTPUT_REQUIREMENT = """First provide a concise, evidence-based analysis using the relevant visual
and audio information. Then give a concise final answer to the question.

Use exactly the following output format:

<analysis>
Your concise reasoning here.
</analysis>
<answer>Your concise answer here.</answer>

Answer the question directly rather than with a letter label. Do not output
anything after </answer>."""

FIXED_GENERIC_SYSTEM_PROMPT = (
    "You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, "
    "capable of perceiving auditory and visual inputs, as well as generating text "
    "and speech. Please analyze the auditory and visual content of the video carefully."
)

FIXED_GENERIC_USER_TEXT = """Describe the important auditory and visual content of this video. Identify the
main entities, events, actions, sounds, speech, and their temporal relationships.

Use exactly the following output format:

<analysis>
Your concise evidence-based analysis here.
</analysis>
<answer>Your concise overall description here.</answer>

Do not output anything after </answer>."""


def _conversation(video_path: str, system_text: str, user_text: str, media: MediaSpec):
    return [
        {
            "role": "system",
            "content": [{"type": "text", "text": system_text}],
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "video",
                    "video": video_path,
                    "fps": media.target_fps,
                    "max_frames": media.max_num_frames,
                    "min_pixels": media.video_min_pixels,
                    "max_pixels": media.video_max_pixels,
                },
                {"type": "text", "text": user_text},
            ],
        },
    ]


def build_question_only_conversation(sample: Dict[str, object], media: MediaSpec):
    user_text = (
        f"Question:\n{sample['question']}\n\n"
        f"{QUESTION_ONLY_OUTPUT_REQUIREMENT}"
    )
    return _conversation(
        str(sample["video_path"]),
        QUESTION_ONLY_SYSTEM_PROMPT,
        user_text,
        media,
    )


def build_fixed_generic_conversation(sample: Dict[str, object], media: MediaSpec):
    return _conversation(
        str(sample["video_path"]),
        FIXED_GENERIC_SYSTEM_PROMPT,
        FIXED_GENERIC_USER_TEXT,
        media,
    )
