from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from skimage.color import deltaE_ciede2000, rgb2lab

from engine.color_space.conversions import lab_to_rgb, rgb_to_lab, rgb_to_ycrcb, ycrcb_to_rgb


@dataclass(frozen=True)
class PerturbationConfig:
    method: str = "perceptual"
    budget: float = 4.0
    iterations: int = 1
    seed: int = 42


def _validate_input(rgb: np.ndarray, config: PerturbationConfig) -> None:
    if not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8:
        raise ValueError("rgb must be a uint8 NumPy array.")
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.size == 0:
        raise ValueError("rgb must be a non-empty H×W×3 image.")
    if not np.isfinite(config.budget) or config.budget < 0 or config.budget > 32:
        raise ValueError("budget must be between 0 and 32.")
    if not isinstance(config.iterations, int) or not 1 <= config.iterations <= 200:
        raise ValueError("iterations must be between 1 and 200.")
    if not isinstance(config.seed, int) or config.seed < 0:
        raise ValueError("seed must be a non-negative integer.")


def _bounded_rgb(original: np.ndarray, candidate: np.ndarray, budget: float) -> np.ndarray:
    """Apply a strict per-channel RGB displacement bound."""
    delta = candidate.astype(np.float32) - original.astype(np.float32)
    bounded = np.clip(delta, -budget, budget)
    return np.clip(np.rint(original.astype(np.float32) + bounded), 0, 255).astype(np.uint8)


def controlled_rgb(rgb: np.ndarray, config: PerturbationConfig) -> np.ndarray:
    if config.budget <= 0:
        return rgb.copy()
    rng = np.random.default_rng(config.seed)
    amplitude = min(config.budget, 32.0)
    # Average independent proposals instead of accumulating a random walk.
    noise = np.zeros(rgb.shape, dtype=np.float32)
    for _ in range(config.iterations):
        noise += rng.uniform(-amplitude, amplitude, rgb.shape).astype(np.float32)
    noise /= config.iterations
    return _bounded_rgb(rgb, rgb.astype(np.float32) + noise, amplitude)


def chrominance(rgb: np.ndarray, config: PerturbationConfig) -> np.ndarray:
    if config.budget <= 0:
        return rgb.copy()
    rng = np.random.default_rng(config.seed)
    ycrcb = rgb_to_ycrcb(rgb)
    amplitude = min(config.budget * 0.8, 24.0)
    noise = np.zeros(ycrcb[:, :, 1:].shape, dtype=np.float32)
    for _ in range(config.iterations):
        noise += rng.uniform(-amplitude, amplitude, noise.shape).astype(np.float32)
    noise /= config.iterations
    candidate = ycrcb.copy()
    candidate[:, :, 1:] = np.clip(candidate[:, :, 1:] + noise, 0, 255)
    converted = ycrcb_to_rgb(candidate)
    # Colour-space conversion can amplify channel displacement; enforce the
    # advertised RGB budget after conversion, not only in YCrCb space.
    return _bounded_rgb(rgb, converted, config.budget)


def perceptually_constrained(rgb: np.ndarray, config: PerturbationConfig) -> np.ndarray:
    if config.budget <= 0:
        return rgb.copy()
    rng = np.random.default_rng(config.seed)
    lab = rgb_to_lab(rgb)
    amplitude = min(config.budget, 20.0)
    noise = np.zeros(lab[:, :, 1:].shape, dtype=np.float32)
    for _ in range(config.iterations):
        noise += rng.uniform(-amplitude, amplitude, noise.shape).astype(np.float32)
    noise /= config.iterations

    candidate_lab = lab.copy()
    candidate_lab[:, :, 1:] += noise
    original_metric = rgb2lab(rgb.astype(np.float32) / 255.0)
    factor = np.ones(rgb.shape[:2], dtype=np.float32)
    output = rgb.copy()

    # Recheck after RGB conversion and 8-bit quantisation. Pixels that still
    # exceed the Delta-E budget are restored exactly to preserve the bound.
    for _ in range(12):
        scaled_lab = lab + (candidate_lab - lab) * factor[:, :, None]
        output = lab_to_rgb(scaled_lab)
        actual = deltaE_ciede2000(
            original_metric, rgb2lab(output.astype(np.float32) / 255.0)
        )
        over = actual > amplitude
        if not np.any(over):
            break
        factor[over] *= np.maximum(0.0, amplitude / np.maximum(actual[over], 1e-6)) * 0.98

    final_delta = deltaE_ciede2000(
        original_metric, rgb2lab(output.astype(np.float32) / 255.0)
    )
    output[final_delta > amplitude] = rgb[final_delta > amplitude]
    return output.astype(np.uint8, copy=False)


def combined(rgb: np.ndarray, config: PerturbationConfig) -> np.ndarray:
    """Fuse independently seeded RGB, chrominance and perceptual proposals.

    The final output obeys a per-channel RGB displacement budget. This is a
    deterministic fusion baseline, not a learned or adversarial optimiser.
    """
    if config.budget <= 0:
        return rgb.copy()
    proposals = []
    for offset, method in enumerate(("rgb", "chrominance", "perceptual"), start=1):
        proposal = apply_perturbation(
            rgb,
            PerturbationConfig(
                method=method,
                budget=config.budget,
                iterations=config.iterations,
                seed=config.seed + offset * 104729,
            ),
        )
        proposals.append(proposal.astype(np.float32) - rgb.astype(np.float32))
    fused_delta = np.mean(np.stack(proposals, axis=0), axis=0)
    return _bounded_rgb(rgb, rgb.astype(np.float32) + fused_delta, config.budget)


def apply_perturbation(rgb: np.ndarray, config: PerturbationConfig) -> np.ndarray:
    _validate_input(rgb, config)
    methods = {
        "rgb": controlled_rgb,
        "chrominance": chrominance,
        "perceptual": perceptually_constrained,
        "combined": combined,
    }
    try:
        return methods[config.method](rgb, config)
    except KeyError as exc:
        raise ValueError(f"Unknown perturbation method: {config.method}") from exc
