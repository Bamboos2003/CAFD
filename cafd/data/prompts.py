from typing import Dict, List

from ..config import MediaSpec


SYSTEM_PROMPT = (
    "You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, "
    "capable of perceiving auditory and visual inputs, as well as generating text "
    "and speech. Please analyze the video carefully and select the most appropriate "
    "answer from the given options."
)

OUTPUT_REQUIREMENT = """First provide a concise, evidence-based analysis using the relevant visual
and audio information. Then give exactly one final option label.

Use exactly the following output format:

<analysis>
Your concise reasoning here.
</analysis>
<answer>X</answer>

X must be exactly one of the valid option labels listed above. Do not include
the option text or any additional words inside <answer>...</answer>. Do not
output anything after </answer>."""


def render_output_instruction(options: List[Dict[str, str]]) -> str:
    valid_option_labels = ", ".join(option["label"] for option in options)
    return f"Valid option labels: {valid_option_labels}.\n\n{OUTPUT_REQUIREMENT}"


def _question_block(sample: Dict[str, object]) -> str:
    rendered_options = "\n".join(
        f"{option['label']}. {option['text']}" for option in sample["options"]
    )
    return f"Question:\n{sample['question']}\n\nOptions:\n{rendered_options}"


def build_student_user_text(sample: Dict[str, object]) -> str:
    return f"{_question_block(sample)}\n\n{render_output_instruction(sample['options'])}"


def build_teacher_user_text(sample: Dict[str, object]) -> str:
    reference = f"""The following is authoritative privileged reference information for this
training example. Use it silently to solve the original question. Do not
mention the existence of this reference and do not mechanically copy its
wording.

<reference_analysis>
{sample['analysis_connections']}
</reference_analysis>

<reference_answer>
{sample['answer_label']}. {sample['answer_text']}
</reference_answer>"""
    return (
        f"{_question_block(sample)}\n\n{reference}\n\n"
        f"{render_output_instruction(sample['options'])}"
    )


def _conversation(video_path: str, user_text: str, media: MediaSpec):
    return [
        {
            "role": "system",
            "content": [{"type": "text", "text": SYSTEM_PROMPT}],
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


def build_student_conversation(sample: Dict[str, object], media: MediaSpec):
    return _conversation(
        str(sample["video_path"]), build_student_user_text(sample), media
    )


def build_teacher_conversation(sample: Dict[str, object], media: MediaSpec):
    return _conversation(
        str(sample["video_path"]), build_teacher_user_text(sample), media
    )

