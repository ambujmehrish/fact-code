from __future__ import annotations

import torch

from .model import FaCT
from .modules.fsq import FSQ


def _prosody_fsq(model: FaCT) -> FSQ:
    fsq = model.bottleneck.prosody_fsq
    if fsq is None:
        raise RuntimeError(
            f"variant {model.bottleneck.variant!r} has no prosody stream to edit"
        )
    return fsq


def swap(content_indices: torch.Tensor, donor_prosody_indices: torch.Tensor,
         ) -> tuple[torch.Tensor, torch.Tensor]:
    t = min(content_indices.shape[1], donor_prosody_indices.shape[1])
    return content_indices[:, :t], donor_prosody_indices[:, :t]


@torch.no_grad()
def interpolate(model: FaCT, prosody_a: torch.Tensor, prosody_b: torch.Tensor,
                alpha: float) -> torch.Tensor:
    fsq = _prosody_fsq(model)
    t = min(prosody_a.shape[1], prosody_b.shape[1])
    ca = fsq.indices_to_codes(prosody_a[:, :t])
    cb = fsq.indices_to_codes(prosody_b[:, :t])
    return fsq.codes_to_indices((1 - alpha) * ca + alpha * cb)


@torch.no_grad()
def neutralize(model: FaCT, prosody_indices: torch.Tensor) -> torch.Tensor:
    return scale(model, prosody_indices, 0.0)


@torch.no_grad()
def scale(model: FaCT, prosody_indices: torch.Tensor, factor: float) -> torch.Tensor:
    fsq = _prosody_fsq(model)
    codes = fsq.indices_to_codes(prosody_indices)
    mean = codes.mean(dim=1, keepdim=True)
    return fsq.codes_to_indices(mean + factor * (codes - mean))
