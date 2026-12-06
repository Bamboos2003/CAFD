import math
from typing import Dict, Optional

import torch


def calculate_option_metrics(
    first_token_logits: Optional[torch.Tensor],
    tokenizer,
    num_options: int,
    correct_answer: str,
) -> Dict:
    if first_token_logits is None or not 1 <= num_options <= 6:
        return {}

    labels = [chr(ord("A") + index) for index in range(num_options)]
    token_ids = []
    for label in labels:
        encoded = tokenizer.encode(label, add_special_tokens=False)
        if len(encoded) != 1:
            return {}
        token_ids.append(encoded[0])

    answer = str(correct_answer).strip().upper()
    if answer not in labels:
        return {}

    logits = first_token_logits[0, token_ids].float()
    log_probabilities = torch.log_softmax(logits, dim=0)
    probabilities = log_probabilities.exp()
    correct_index = labels.index(answer)
    incorrect_mask = torch.ones(num_options, dtype=torch.bool, device=logits.device)
    incorrect_mask[correct_index] = False
    margin = logits[correct_index] - logits[incorrect_mask].max()
    predicted_index = int(torch.argmax(logits).item())

    return {
        "option_logits": {
            label: float(logits[index].item()) for index, label in enumerate(labels)
        },
        "option_probabilities": {
            label: float(probabilities[index].item())
            for index, label in enumerate(labels)
        },
        "correct_option_probability": float(probabilities[correct_index].item()),
        "correct_option_log_probability": float(log_probabilities[correct_index].item()),
        "correct_option_nll": float(-log_probabilities[correct_index].item()),
        "correct_option_logit_margin": float(margin.item()),
        "option_logits_predicted_answer": labels[predicted_index],
        "option_logits_is_correct": predicted_index == correct_index,
    }


def aggregate_option_metrics(results) -> Dict:
    fields = {
        "avg_correct_option_probability": "correct_option_probability",
        "avg_correct_option_log_probability": "correct_option_log_probability",
        "avg_correct_option_nll": "correct_option_nll",
        "avg_correct_option_logit_margin": "correct_option_logit_margin",
    }
    aggregated = {}
    for output_name, field_name in fields.items():
        values = [
            result[field_name]
            for result in results
            if isinstance(result.get(field_name), (int, float))
            and math.isfinite(result[field_name])
        ]
        aggregated[output_name] = sum(values) / len(values) if values else None

    valid = [
        result
        for result in results
        if isinstance(result.get("option_logits_is_correct"), bool)
    ]
    aggregated["option_logits_accuracy"] = (
        sum(result["option_logits_is_correct"] for result in valid) / len(valid)
        if valid
        else None
    )
    aggregated["num_option_metric_samples"] = len(valid)
    return aggregated
