from typing import Dict

from ..config import MediaSpec
from .prompts import build_student_conversation


PROMPT_VERSION = "avqa_sft_v1"


def build_sft_assistant_text(sample: Dict[str, object]) -> str:
    return (
        "<analysis>\n"
        f"{str(sample['analysis_connections']).strip()}\n"
        "</analysis>\n"
        f"<answer>{str(sample['answer_label']).strip()}</answer>"
    )


def build_sft_conversation(sample: Dict[str, object], media: MediaSpec):
    conversation = build_student_conversation(sample, media)
    return conversation + [
        {
            "role": "assistant",
            "content": [
                {"type": "text", "text": build_sft_assistant_text(sample)}
            ],
        }
    ]
