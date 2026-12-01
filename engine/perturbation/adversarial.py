"""Bounded adversarial image perturbations against face-identity encoders."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np


class ProtectionModels(Protocol):
    identity_model: object
    transfer_model: object

    def prepare_image(self, rgb: np.ndarray): ...


@dataclass(frozen=True)
class ProtectionResult:
    image: np.ndarray
    max_channel_delta: int
    objective_before: float
    objective_after: float


def _require_torch():
    try:
        import torch
        import torch.nn.functional as F
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            "AI protection requires PyTorch. Install backend/requirements-protection.txt."
        ) from exc
    return torch, F


def _view(image, scale: float, brightness: float, contrast: float, F):
    _, _, height, width = image.shape
    new_h = max(32, round(height * scale))
    new_w = max(32, round(width * scale))
    resized = F.interpolate(image, size=(new_h, new_w), mode="bilinear", align_corners=False)
    resized = F.interpolate(resized, size=(height, width), mode="bilinear", align_corners=False)
    mean = resized.mean(dim=(2, 3), keepdim=True)
    return ((resized - mean) * contrast + mean).mul(brightness).clamp(0, 1)


def _embedding(model, image, torch, F):
    output = model(image)
    if not isinstance(output, torch.Tensor) or output.ndim < 2 or output.shape[0] != image.shape[0]:
        raise ValueError("Face encoders must return a batch-first torch.Tensor.")
    return F.normalize(output.flatten(start_dim=1), dim=1)


def _objective(models, source, candidate, torch, F):
    similarities = []
    for model in (models.identity_model, models.transfer_model):
        source_embedding = _embedding(model, source, torch, F)
        candidate_embedding = _embedding(model, candidate, torch, F)
        similarities.append((source_embedding * candidate_embedding).sum(dim=1).mean())
    return torch.stack(similarities).mean()


def optimize_protection(
    rgb: np.ndarray,
    models: ProtectionModels,
    *,
    budget: float = 4.0,
    iterations: int = 40,
    seed: int = 42,
    eot_samples: int = 4,
) -> ProtectionResult:
    """Perturb the largest detected face within a strict per-channel RGB budget.

    This attacks two FaceNet identity embeddings. It is not evidence of
    resistance to every face-swap or morphing generator; evaluate held-out
    manipulation systems separately.
    """
    if not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8:
        raise ValueError("rgb must be a uint8 NumPy array.")
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.size == 0:
        raise ValueError("rgb must be a non-empty H×W×3 image.")
    if not np.isfinite(budget) or budget < 0 or budget > 16:
        raise ValueError("budget must be between 0 and 16.")
    if iterations < 1 or iterations > 200:
        raise ValueError("iterations must be between 1 and 200.")
    if eot_samples < 1 or eot_samples > 16:
        raise ValueError("eot_samples must be between 1 and 16.")
    if budget == 0:
        return ProtectionResult(rgb.copy(), 0, 1.0, 1.0)

    torch, F = _require_torch()
    face_rgb, restore = models.prepare_image(rgb)
    device = next(models.identity_model.parameters()).device
    models.identity_model.eval()
    models.transfer_model.eval()
    for model in (models.identity_model, models.transfer_model):
        for parameter in model.parameters():
            parameter.requires_grad_(False)

    source = torch.from_numpy(face_rgb.copy()).to(device=device, dtype=torch.float32)
    source = source.permute(2, 0, 1).unsqueeze(0) / 255.0
    epsilon = float(budget) / 255.0
    delta = torch.zeros_like(source, requires_grad=True)
    generator = torch.Generator(device=device).manual_seed(int(seed))

    with torch.no_grad():
        before = float(_objective(models, source, source, torch, F).item())

    step_size = max(epsilon / max(1, iterations // 2), 0.25 / 255.0)
    for _ in range(iterations):
        candidate = (source + delta).clamp(0, 1)
        losses = []
        for _sample in range(eot_samples):
            scale = float(torch.empty((), device=device).uniform_(0.92, 1.08, generator=generator))
            brightness = float(torch.empty((), device=device).uniform_(0.98, 1.02, generator=generator))
            contrast = float(torch.empty((), device=device).uniform_(0.98, 1.02, generator=generator))
            view_source = _view(source, scale, brightness, contrast, F)
            view_candidate = _view(candidate, scale, brightness, contrast, F)
            losses.append(_objective(models, view_source, view_candidate, torch, F))
        objective = torch.stack(losses).mean()
        tv = (delta[:, :, 1:, :] - delta[:, :, :-1, :]).abs().mean()
        tv = tv + (delta[:, :, :, 1:] - delta[:, :, :, :-1]).abs().mean()
        (objective + 0.01 * tv).backward()
        with torch.no_grad():
            delta -= step_size * delta.grad.sign()
            delta.clamp_(-epsilon, epsilon)
            delta.copy_((source + delta).clamp(0, 1) - source)
        delta.grad = None

    with torch.no_grad():
        protected_face = (source + delta).clamp(0, 1)
        after = float(_objective(models, source, protected_face, torch, F).item())
        face_output = protected_face.squeeze(0).permute(1, 2, 0).mul(255).round().byte().cpu().numpy()

    output = restore(face_output)
    max_delta = int(np.abs(output.astype(np.int16) - rgb.astype(np.int16)).max())
    return ProtectionResult(output, max_delta, before, after)
