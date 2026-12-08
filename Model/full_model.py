"""Composable I1 + I2 + I3 model used by the locked ablation executor.

I2 is a training-only objective and therefore does not add inference modules.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import torch
from torch import nn


HERE = Path(__file__).resolve().parent
INNOVATION_ROOT = HERE.parents[1]


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


I1 = _load("locked_innovation1_model", INNOVATION_ROOT / "_01" / "src" / "model.py")
I3 = _load("locked_innovation3_sfbdc", INNOVATION_ROOT / "_03" / "src" / "sfbdc_v2_logits.py")


class FullInnovationModel(nn.Module):
    """I1 backbone followed by the optional S-FBDC-v2 logits adapter."""

    def __init__(self, enable_sfbdc: bool = True):
        super().__init__()
        self.enable_sfbdc = bool(enable_sfbdc)
        self.base = I1.Ablation01Model()
        self.sfbdc = I3.SFBDCLogitsAdapter() if self.enable_sfbdc else None

    @property
    def region_logits(self):
        return self.base.region_logits

    @property
    def path_weights(self):
        return self.base.path_weights

    def forward(self, image: torch.Tensor, modality_mask: torch.Tensor) -> torch.Tensor:
        logits = self.base(image, modality_mask)
        if self.sfbdc is not None:
            logits = self.sfbdc(logits, modality_mask)
        return logits

    def logits_before_sfbdc(self, image: torch.Tensor, modality_mask: torch.Tensor) -> torch.Tensor:
        return self.base(image, modality_mask)


def load_i1_parent(model: FullInnovationModel, checkpoint: Path, device) -> dict:
    """Load the exact I1 parent into the base only; I3 remains zero-equivalent."""
    state = torch.load(checkpoint, map_location=device, weights_only=False)
    incompatible = model.base.load_state_dict(state["model"], strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(str(incompatible))
    return state


def load_full_checkpoint(model: FullInnovationModel, checkpoint: Path, device) -> dict:
    state = torch.load(checkpoint, map_location=device, weights_only=False)
    expected = bool(state.get("enable_sfbdc", True))
    if expected != model.enable_sfbdc:
        raise RuntimeError(
            f"Checkpoint enable_sfbdc={expected} but model enable_sfbdc={model.enable_sfbdc}"
        )
    model.load_state_dict(state["model"], strict=True)
    return state


def active_parameter_count(model: FullInnovationModel) -> int:
    return sum(parameter.numel() for parameter in model.parameters())
