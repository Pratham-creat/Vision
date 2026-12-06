"""PhotoGuard-style immunization against latent-diffusion image editing.

Implements the two attacks described in "Raising the Cost of Malicious
AI-Powered Image Editing" (Salman et al., 2023):

* **Encoder attack** - PGD that pulls the image's latent (from the editing
  model's VAE encoder) toward the latent of a target image, so the model
  "sees" something other than the real photo.
* **Diffusion attack** - PGD through a short, differentiable run of the full
  inpainting chain, so the *edited output* is pushed toward the target image.

The functions here are model-agnostic: they take callables rather than a
specific Stable Diffusion object, so the optimisation logic can be tested
without model weights. ``backend/app/services/photoguard_models.py`` builds
those callables from a Stable Diffusion inpainting checkpoint.

This is an independent implementation of the published method, not a copy of
MIT's code. It does not guarantee protection against any particular editor.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

# encode: image batch in [-1, 1], shape N,3,H,W  -> latent tensor
# edit:   (image batch in [-1, 1], mask N,1,H,W with 1 = region to edit) -> edited image in [-1, 1]
EncodeFn = Callable[["object"], "object"]
EditFn = Callable[["object", "object"], "object"]

_MAX_BUDGET = 32.0


@dataclass(frozen=True)
class PhotoGuardResult:
    image: np.ndarray
    max_channel_delta: int
    loss_before: float
    loss_after: float
    mode: str
    working_size: tuple[int, int]  # (height, width) the attack ran at


def _require_torch():
    try:
        import torch
        import torch.nn.functional as F
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            "PhotoGuard modes require PyTorch. Install backend/requirements-photoguard.txt."
        ) from exc
    return torch, F


def _validate(rgb: np.ndarray, budget: float, iterations: int, max_side: int) -> None:
    if not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8:
        raise ValueError("rgb must be a uint8 NumPy array.")
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.size == 0:
        raise ValueError("rgb must be a non-empty H×W×3 image.")
    if not np.isfinite(budget) or budget < 0 or budget > _MAX_BUDGET:
        raise ValueError(f"budget must be between 0 and {_MAX_BUDGET:g}.")
    if iterations < 1 or iterations > 1000:
        raise ValueError("iterations must be between 1 and 1000.")
    if max_side < 64 or max_side > 2048:
        raise ValueError("max_side must be between 64 and 2048.")


def working_size(height: int, width: int, max_side: int) -> tuple[int, int]:
    """Scale so the long side is at most ``max_side``; snap to multiples of 8
    (the VAE downsampling factor) with a floor of 64."""
    scale = min(1.0, max_side / max(height, width))
    new_h = max(64, int(round(height * scale / 8)) * 8)
    new_w = max(64, int(round(width * scale / 8)) * 8)
    return new_h, new_w


def _pgd(loss_fn, source, epsilon: float, step: float, iterations: int, generator, torch):
    """Minimise ``loss_fn`` over an l_inf ball of radius ``epsilon`` around ``source``.

    ``source`` is in [-1, 1]; ``epsilon`` and ``step`` are in the same units.
    Returns the perturbation (same shape as ``source``).
    """
    delta = (torch.rand(source.shape, generator=generator, device=source.device) * 2 - 1) * epsilon * 0.1
    delta = ((source + delta).clamp(-1, 1) - source).detach()
    for _ in range(iterations):
        delta.requires_grad_(True)
        loss = loss_fn((source + delta).clamp(-1, 1))
        (grad,) = torch.autograd.grad(loss, delta)
        with torch.no_grad():
            delta = delta - step * grad.sign()
            delta = delta.clamp(-epsilon, epsilon)
            delta = (source + delta).clamp(-1, 1) - source
        delta = delta.detach()
    return delta


def _apply_delta(rgb: np.ndarray, delta_work, work_hw: tuple[int, int], budget: float, torch, F) -> np.ndarray:
    """Resize the working-resolution perturbation to the original size and add it.

    The delta lives in [-1, 1] units, so one 8-bit level is 2/255.
    """
    height, width = rgb.shape[:2]
    delta = delta_work
    if (height, width) != tuple(work_hw):
        delta = F.interpolate(delta, size=(height, width), mode="bilinear", align_corners=False)
    delta_levels = delta.squeeze(0).permute(1, 2, 0).mul(255.0 / 2.0).cpu().numpy()
    delta_levels = np.clip(delta_levels, -budget, budget)
    out = np.clip(np.round(rgb.astype(np.float32) + delta_levels), 0, 255).astype(np.uint8)
    return out


def _to_tensor(rgb: np.ndarray, work_hw: tuple[int, int], device, torch, F):
    x = torch.from_numpy(rgb.copy()).to(device=device, dtype=torch.float32)
    x = x.permute(2, 0, 1).unsqueeze(0) / 255.0
    if x.shape[-2:] != tuple(work_hw):
        x = F.interpolate(x, size=tuple(work_hw), mode="bicubic", align_corners=False).clamp(0, 1)
    return x * 2.0 - 1.0


def _target_image(like, kind: str, torch):
    """Target the attack steers toward. Mid-gray is a neutral, low-detail target."""
    if kind == "gray":
        return torch.zeros_like(like)
    if kind == "black":
        return -torch.ones_like(like)
    raise ValueError("target must be 'gray' or 'black'.")


def _schedule(budget: float, iterations: int) -> tuple[float, float]:
    epsilon = float(budget) * 2.0 / 255.0  # [-1,1] units
    step = max(2.5 * epsilon / iterations, 0.25 * 2.0 / 255.0)
    return epsilon, step


def encoder_attack(
    rgb: np.ndarray,
    encode: EncodeFn,
    *,
    device=None,
    budget: float = 12.0,
    iterations: int = 200,
    max_side: int = 512,
    target: str = "gray",
    seed: int = 42,
) -> PhotoGuardResult:
    """PhotoGuard encoder attack: make the VAE latent of the image look like the target's."""
    _validate(rgb, budget, iterations, max_side)
    if budget == 0:
        return PhotoGuardResult(rgb.copy(), 0, 0.0, 0.0, "encoder", working_size(*rgb.shape[:2], max_side))
    torch, F = _require_torch()
    device = device or torch.device("cpu")
    work_hw = working_size(*rgb.shape[:2], max_side)
    source = _to_tensor(rgb, work_hw, device, torch, F)
    generator = torch.Generator(device=device).manual_seed(int(seed))

    with torch.no_grad():
        target_latent = encode(_target_image(source, target, torch)).detach()

    def loss_fn(x):
        return F.mse_loss(encode(x), target_latent)

    epsilon, step = _schedule(budget, iterations)
    with torch.no_grad():
        before = float(loss_fn(source).item())
    delta = _pgd(loss_fn, source, epsilon, step, iterations, generator, torch)
    out = _apply_delta(rgb, delta, work_hw, budget, torch, F)
    with torch.no_grad():
        after_x = _to_tensor(out, work_hw, device, torch, F)
        after = float(loss_fn(after_x).item())
    max_delta = int(np.abs(out.astype(np.int16) - rgb.astype(np.int16)).max())
    return PhotoGuardResult(out, max_delta, before, after, "encoder", work_hw)


def _random_box_mask(shape, generator, device, torch):
    """Random rectangle covering ~25-70% of the image; stands in for the editor's unknown mask."""
    n, _, h, w = shape
    mask = torch.zeros((n, 1, h, w), device=device)
    area = float(torch.empty((), device=device).uniform_(0.25, 0.7, generator=generator))
    aspect = float(torch.empty((), device=device).uniform_(0.6, 1.6, generator=generator))
    bh = min(h, max(8, int(round((area * h * w / aspect) ** 0.5))))
    bw = min(w, max(8, int(round(area * h * w / bh))))
    top = int(torch.randint(0, h - bh + 1, (), generator=generator, device=device))
    left = int(torch.randint(0, w - bw + 1, (), generator=generator, device=device))
    mask[:, :, top : top + bh, left : left + bw] = 1.0
    return mask


def _center_mask(shape, device, torch):
    n, _, h, w = shape
    mask = torch.zeros((n, 1, h, w), device=device)
    mask[:, :, h // 4 : 3 * h // 4, w // 4 : 3 * w // 4] = 1.0
    return mask


def diffusion_attack(
    rgb: np.ndarray,
    edit: EditFn,
    *,
    device=None,
    budget: float = 12.0,
    iterations: int = 100,
    max_side: int = 512,
    target: str = "gray",
    seed: int = 42,
) -> PhotoGuardResult:
    """PhotoGuard diffusion attack: push the *edited output* toward the target.

    ``edit(x, mask)`` must be differentiable end to end (a short denoising
    chain, ideally with gradient checkpointing). A random box mask is drawn
    each step because the attacker's mask is unknown at protection time;
    before/after losses are reported on a fixed centre mask.
    """
    _validate(rgb, budget, iterations, max_side)
    if budget == 0:
        return PhotoGuardResult(rgb.copy(), 0, 0.0, 0.0, "diffusion", working_size(*rgb.shape[:2], max_side))
    torch, F = _require_torch()
    device = device or torch.device("cpu")
    work_hw = working_size(*rgb.shape[:2], max_side)
    source = _to_tensor(rgb, work_hw, device, torch, F)
    generator = torch.Generator(device=device).manual_seed(int(seed))
    target_img = _target_image(source, target, torch)
    eval_mask = _center_mask(source.shape, device, torch)

    def eval_loss(x):
        return F.mse_loss(edit(x, eval_mask), target_img)

    def loss_fn(x):
        mask = _random_box_mask(x.shape, generator, device, torch)
        return F.mse_loss(edit(x, mask), target_img)

    epsilon, step = _schedule(budget, iterations)
    with torch.no_grad():
        before = float(eval_loss(source).item())
    delta = _pgd(loss_fn, source, epsilon, step, iterations, generator, torch)
    out = _apply_delta(rgb, delta, work_hw, budget, torch, F)
    with torch.no_grad():
        after = float(eval_loss(_to_tensor(out, work_hw, device, torch, F)).item())
    max_delta = int(np.abs(out.astype(np.int16) - rgb.astype(np.int16)).max())
    return PhotoGuardResult(out, max_delta, before, after, "diffusion", work_hw)
