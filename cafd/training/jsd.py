import math
from typing import Optional

import torch
import torch.nn.functional as F


def generalized_jsd_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    beta: float = 0.5,
    temperature: float = 1.0,
    pointwise_clip: Optional[float] = 0.05,
):
    if student_logits.shape != teacher_logits.shape:
        raise ValueError("Student and teacher completion logits must have identical shapes")
    if student_logits.ndim != 2:
        raise ValueError("Completion logits must have shape (tokens, vocabulary)")
    if not 0.0 <= beta <= 1.0:
        raise ValueError("beta must be in [0, 1]")
    if temperature <= 0.0 or not math.isfinite(temperature):
        raise ValueError("temperature must be positive")
    if pointwise_clip is not None and (
        pointwise_clip <= 0.0 or not math.isfinite(pointwise_clip)
    ):
        raise ValueError("pointwise_clip must be positive when clipping is enabled")

    teacher_logits = teacher_logits.detach()
    student_log_probs = F.log_softmax(student_logits / temperature, dim=-1)
    teacher_log_probs = F.log_softmax(teacher_logits / temperature, dim=-1)

    if beta == 0.0:
        pointwise = F.kl_div(
            student_log_probs,
            teacher_log_probs,
            reduction="none",
            log_target=True,
        )
    elif beta == 1.0:
        pointwise = F.kl_div(
            teacher_log_probs,
            student_log_probs,
            reduction="none",
            log_target=True,
        )
    else:
        beta_tensor = torch.as_tensor(
            beta, dtype=student_log_probs.dtype, device=student_log_probs.device
        )
        mixture_log_probs = torch.logsumexp(
            torch.stack(
                [
                    student_log_probs + torch.log1p(-beta_tensor),
                    teacher_log_probs + torch.log(beta_tensor),
                ]
            ),
            dim=0,
        )
        teacher_probability = teacher_log_probs.exp()
        student_probability = student_log_probs.exp()
        pointwise = (
            beta_tensor
            * teacher_probability
            * (teacher_log_probs - mixture_log_probs)
            + (1.0 - beta_tensor)
            * student_probability
            * (student_log_probs - mixture_log_probs)
        )

    clipped = (
        pointwise
        if pointwise_clip is None
        else torch.clamp(pointwise, max=pointwise_clip)
    )
    unclipped_per_token = pointwise.sum(dim=-1)
    clipped_per_token = clipped.sum(dim=-1)
    loss = clipped_per_token.mean()
    metrics = {
        "unclipped_divergence_mean": unclipped_per_token.detach().mean(),
        "clipped_divergence_mean": clipped_per_token.detach().mean(),
    }
    return loss, metrics
