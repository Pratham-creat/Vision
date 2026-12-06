"""Stable Diffusion inpainting components for the PhotoGuard-style attacks.

Builds the two callables ``engine.perturbation.photoguard`` needs:

* ``encode(x)``  - VAE encoder latent (the encoder attack's target space)
* ``edit(x, mask)`` - a short, differentiable inpainting run (the diffusion
  attack's objective); uses DDIM with a handful of steps and gradient
  checkpointing on the UNet to keep memory manageable.

Weights are downloaded from the Hugging Face Hub on first use. The default
checkpoint id is configurable (``VISION_PHOTOGUARD_MODEL_ID``) because Hub
repositories get renamed or removed; verify it before relying on it.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Callable

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PhotoGuardModels:
    encode: Callable[[Any], Any]
    edit: Callable[[Any, Any], Any]
    device: Any
    model_id: str


@dataclass(frozen=True)
class PhotoGuardEncoder:
    """VAE-only bundle for the encoder attack (about 0.3 GB, laptop-friendly)."""
    encode: Callable[[Any], Any]
    device: Any
    model_id: str


def has_cuda() -> bool:
    """True when a CUDA GPU is usable. Cheap: does not load any model."""
    try:
        import torch
    except ImportError:
        return False
    return bool(torch.cuda.is_available())


@lru_cache(maxsize=1)
def load_photoguard_encoder(model_id: str, prefer_gpu: bool = True) -> PhotoGuardEncoder:
    """Load only the Stable Diffusion VAE, not the UNet or text encoder."""
    try:
        import torch
        from diffusers import AutoencoderKL
    except ImportError as exc:
        raise RuntimeError(
            "PhotoGuard modes need torch and diffusers. Install backend/requirements-photoguard.txt, then restart Vision."
        ) from exc
    try:
        device = torch.device("cuda" if prefer_gpu and torch.cuda.is_available() else "cpu")
        vae = AutoencoderKL.from_pretrained(model_id, subfolder="vae", torch_dtype=torch.float32).to(device).eval()
    except Exception as exc:
        logger.exception("Failed to load the PhotoGuard VAE")
        raise RuntimeError(
            f"Could not load the VAE from '{model_id}' ({type(exc).__name__}: {exc}). "
            "Check the model id and your internet connection (first run downloads about 0.3 GB)."
        ) from exc
    for parameter in vae.parameters():
        parameter.requires_grad_(False)
    scale = float(vae.config.scaling_factor)

    def encode(x):
        return vae.encode(x).latent_dist.mean * scale

    return PhotoGuardEncoder(encode=encode, device=device, model_id=model_id)


@lru_cache(maxsize=1)
def load_photoguard_models(model_id: str, denoise_steps: int = 4, prefer_gpu: bool = True) -> PhotoGuardModels:
    try:
        import torch
        import torch.nn.functional as F
        from torch.utils.checkpoint import checkpoint
        from diffusers import DDIMScheduler, StableDiffusionInpaintPipeline
    except ImportError as exc:
        raise RuntimeError(
            "PhotoGuard modes need torch and diffusers. Install backend/requirements-photoguard.txt, then restart Vision."
        ) from exc

    if denoise_steps < 1 or denoise_steps > 10:
        raise ValueError("denoise_steps must be between 1 and 10.")

    try:
        device = torch.device("cuda" if prefer_gpu and torch.cuda.is_available() else "cpu")
        pipe = StableDiffusionInpaintPipeline.from_pretrained(
            model_id, torch_dtype=torch.float32, safety_checker=None, requires_safety_checker=False
        )
        vae = pipe.vae.to(device).eval()
        unet = pipe.unet.to(device).eval()
        text_encoder = pipe.text_encoder.to(device).eval()
        tokenizer = pipe.tokenizer
        scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    except Exception as exc:
        logger.exception("Failed to load the PhotoGuard inpainting model")
        raise RuntimeError(
            f"Could not load '{model_id}' ({type(exc).__name__}: {exc}). Check the model id, "
            "your Hugging Face access, and that you have enough memory."
        ) from exc

    for module in (vae, unet, text_encoder):
        for parameter in module.parameters():
            parameter.requires_grad_(False)

    scale = float(vae.config.scaling_factor)
    scheduler.set_timesteps(denoise_steps, device=device)

    with torch.no_grad():
        tokens = tokenizer(
            "", padding="max_length", max_length=tokenizer.model_max_length, truncation=True, return_tensors="pt"
        )
        text_embeddings = text_encoder(tokens.input_ids.to(device))[0]

    def encode(x):
        return vae.encode(x).latent_dist.mean * scale

    def _unet(inputs, t):
        return unet(inputs, t, encoder_hidden_states=text_embeddings.expand(inputs.shape[0], -1, -1)).sample

    def edit(x, mask):
        _, _, h, w = x.shape
        masked = x * (mask < 0.5).to(x.dtype)
        mask_latent = F.interpolate(mask, size=(h // 8, w // 8), mode="nearest")
        masked_latent = vae.encode(masked).latent_dist.mean * scale
        generator = torch.Generator(device=device).manual_seed(0)
        latents = torch.randn((x.shape[0], 4, h // 8, w // 8), generator=generator, device=device)
        latents = latents * scheduler.init_noise_sigma
        for t in scheduler.timesteps:
            model_input = scheduler.scale_model_input(latents, t)
            model_input = torch.cat([model_input, mask_latent, masked_latent], dim=1)
            noise_pred = checkpoint(_unet, model_input, t, use_reentrant=False)
            latents = scheduler.step(noise_pred, t, latents).prev_sample
        return vae.decode(latents / scale).sample

    return PhotoGuardModels(encode=encode, edit=edit, device=device, model_id=model_id)
