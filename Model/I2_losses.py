"""Segmentation and counterfactual evidence-transfer objectives."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def segmentation_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    probabilities = torch.softmax(logits.float(), dim=1)
    dice_losses = []
    for label in (1, 2, 3):
        truth = (target == label).float()
        prediction = probabilities[:, label]
        dice_losses.append(
            1.0 - (2.0 * (prediction * truth).sum() + 1e-5)
            / (prediction.sum() + truth.sum() + 1e-5)
        )
    return F.cross_entropy(logits.float(), target.long()) + torch.stack(dice_losses).mean()


def region_target(
    target: torch.Tensor, regions: tuple[tuple[int, ...], ...],
) -> torch.Tensor:
    channels = []
    for labels in regions:
        region = torch.zeros_like(target, dtype=torch.bool)
        for label in labels:
            region |= target == label
        channels.append(region.float())
    return torch.stack(channels, dim=1)


def region_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    probabilities = torch.sigmoid(logits.float())
    bce = F.binary_cross_entropy_with_logits(logits.float(), target.float())
    numerator = 2.0 * (probabilities * target).sum(dim=(0, 2, 3, 4)) + 1e-5
    denominator = (
        probabilities.sum(dim=(0, 2, 3, 4))
        + target.sum(dim=(0, 2, 3, 4)) + 1e-5
    )
    return bce + (1.0 - numerator / denominator).mean()


def nested_region_probabilities(
    logits: torch.Tensor, regions: tuple[tuple[int, ...], ...],
) -> torch.Tensor:
    probabilities = torch.softmax(logits.float(), dim=1)
    return torch.stack(
        [probabilities[:, list(labels)].sum(dim=1) for labels in regions], dim=1
    )


def _weighted_mean(values: torch.Tensor, weights: torch.Tensor) -> torch.Tensor | None:
    denominator = weights.sum()
    if not bool(denominator.detach() > 1e-7):
        return None
    return (values * weights).sum() / denominator.clamp_min(1e-7)


def counterfactual_evidence_transfer_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    target: torch.Tensor,
    regions: tuple[tuple[int, ...], ...],
    enabled: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Transfer only region evidence with lower frozen-teacher Brier error.

    Foreground and background are reduced separately before averaging. This
    prevents the large background from overwhelming small ET evidence.
    """
    student = nested_region_probabilities(student_logits, regions).clamp(1e-5, 1.0 - 1e-5)
    teacher = nested_region_probabilities(teacher_logits, regions).detach().clamp(1e-5, 1.0 - 1e-5)
    truth = region_target(target, regions)
    active = enabled[:, None, None, None, None].to(student.dtype)

    student_error = (student.detach() - truth).square()
    teacher_error = (teacher - truth).square()
    advantage = (student_error - teacher_error).clamp_min(0.0) * active
    bernoulli_kl = (
        teacher * (teacher.log() - student.log())
        + (1.0 - teacher) * ((1.0 - teacher).log() - (1.0 - student).log())
    )

    terms = []
    foreground_terms = []
    background_terms = []
    for region_index in range(len(regions)):
        region_advantage = advantage[:, region_index]
        region_kl = bernoulli_kl[:, region_index]
        foreground = _weighted_mean(
            region_kl, region_advantage * truth[:, region_index]
        )
        background = _weighted_mean(
            region_kl, region_advantage * (1.0 - truth[:, region_index])
        )
        if foreground is not None:
            terms.append(foreground)
            foreground_terms.append(foreground)
        if background is not None:
            terms.append(background)
            background_terms.append(background)

    loss = torch.stack(terms).mean() if terms else student_logits.sum() * 0.0
    active_voxels = active.expand_as(advantage).sum().clamp_min(1.0)
    diagnostics = {
        "transfer_loss": loss.detach(),
        "advantage_mean": advantage.sum().detach() / active_voxels,
        "advantage_fraction": ((advantage > 0).to(student.dtype) * active).sum().detach()
        / active_voxels,
        "foreground_transfer": (
            torch.stack(foreground_terms).mean().detach()
            if foreground_terms else loss.detach() * 0.0
        ),
        "background_transfer": (
            torch.stack(background_terms).mean().detach()
            if background_terms else loss.detach() * 0.0
        ),
    }
    return loss, diagnostics
