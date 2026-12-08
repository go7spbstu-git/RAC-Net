"""Mask-conditioned region-aware calibration at MedNeXt-S's shallow fusion."""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import torch
import torch.nn as nn

VARIANT = Path(__file__).resolve().parents[1]
ABLATION = VARIANT.parents[3]
MODEL_SOURCE = ABLATION / "baseline" / "model_source"
sys.path.insert(0, str(MODEL_SOURCE))
from nnunet_mednext import create_mednext_v1


class MaskRegionDualPathCalibration(nn.Module):
    """Calibrate skip/main paths with explicit mask and nested region context."""

    def __init__(self, channels=32, mask_hidden=16, regions=3):
        super().__init__()
        self.channels = channels
        self.regions = regions
        self.mask_mlp = nn.Sequential(
            nn.Linear(4, mask_hidden),
            nn.GELU(),
            nn.Linear(mask_hidden, regions * 2),
        )
        self.region_head = nn.Conv3d(channels, regions, kernel_size=1)
        nn.init.zeros_(self.mask_mlp[-1].weight)
        nn.init.zeros_(self.mask_mlp[-1].bias)

    def forward(self, skip, main, modality_mask):
        if skip.shape != main.shape or skip.shape[1] != self.channels:
            raise ValueError(f"Expected matching Bx{self.channels}xDxHxW paths")
        if modality_mask.ndim == 1:
            modality_mask = modality_mask.unsqueeze(0)
        if modality_mask.shape != (skip.shape[0], 4):
            raise ValueError(f"Expected modality mask Bx4, got {tuple(modality_mask.shape)}")

        region_logits = self.region_head(skip + main)
        region_probability = torch.sigmoid(region_logits)
        path_logits = self.mask_mlp(modality_mask.float()).view(-1, self.regions, 2)
        path_weights = torch.softmax(path_logits, dim=-1)

        # Nested ET/WT/TC probabilities provide spatial context. Background uses
        # an equal path prior. The factor two preserves skip + main at init.
        background = 1.0 - region_probability.amax(dim=1, keepdim=True)
        denominator = (background + region_probability.sum(dim=1, keepdim=True)).clamp_min(1e-6)
        path_delta = path_weights[:, :, 0, None, None, None] - 0.5
        spatial_delta = (region_probability * path_delta).sum(dim=1, keepdim=True) / denominator
        # This residual form is bitwise identical to skip + main when the final
        # mask-MLP layer is zero, avoiding roundoff from reconstructing 0.5 gates.
        fused = skip + main + 2.0 * spatial_delta * (skip - main)
        return fused, region_logits, path_weights


class Ablation01Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = create_mednext_v1(4, 4, "S", kernel_size=3, deep_supervision=False)
        self.calibrator = MaskRegionDualPathCalibration(channels=32)
        self.region_logits = None
        self.path_weights = None
        self._modality_mask = None
        self._skip = None
        self._handles = [
            self.backbone.enc_block_0.register_forward_hook(self._capture_skip),
            self.backbone.up_0.register_forward_hook(self._capture_main),
            self.backbone.dec_block_0.register_forward_pre_hook(self._calibrate_fusion),
        ]

    def _capture_skip(self, _module, _inputs, output):
        self._skip = output

    def _capture_main(self, _module, _inputs, output):
        self._main = output

    def _calibrate_fusion(self, _module, inputs):
        if self._modality_mask is None or self._skip is None or self._main is None:
            raise RuntimeError("Calibration hooks were called outside Ablation01Model.forward")
        fused, self.region_logits, self.path_weights = self.calibrator(
            self._skip, self._main, self._modality_mask
        )
        return (fused,)

    def forward(self, image, modality_mask):
        if not torch.is_tensor(modality_mask):
            modality_mask = torch.as_tensor(modality_mask, device=image.device, dtype=image.dtype)
        modality_mask = modality_mask.to(device=image.device, dtype=image.dtype)
        if modality_mask.ndim == 1:
            modality_mask = modality_mask.unsqueeze(0).expand(image.shape[0], -1)
        self._modality_mask = modality_mask
        self._skip = None
        self._main = None
        try:
            return self.backbone(image)
        finally:
            self._modality_mask = None
            self._skip = None
            self._main = None


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def load_baseline_backbone(model, checkpoint):
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    weights = {
        key.removeprefix("model."): value
        for key, value in state["model"].items()
        if key.startswith("model.")
    }
    incompatible = model.backbone.load_state_dict(weights, strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(str(incompatible))
    return state


def load_variant_checkpoint(model, checkpoint, device):
    state = torch.load(checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(state["model"], strict=True)
    return state
